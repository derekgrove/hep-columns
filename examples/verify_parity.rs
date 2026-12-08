#![forbid(unsafe_code)]
//! End-to-end pure-Rust parity runner for `hep-columns` (`hep-root` -> `hep-columns` -> `hep-hist`).
//!
//! Reads any CMS NanoAOD-shaped `.root` file (either a `TTree` or a Format 1.0 `ROOT::RNTuple`
//! named `Events`), runs columnar operations across every module (`angles`, `vectors`, `lists`,
//! `reduce`, `tables`, `bits`, `analysis`, `hist`), and writes exact little-endian IEEE-754 binary
//! buffers (`arrays.bin` + `manifest.json`) together with UHI histograms (`histograms.json`,
//! `histograms_sparse.json`, `histograms.zip`) so `tests/oracle/verify_parity.py` can compare
//! every single offset, mask, element, cutflow step, weight, and histogram cell against
//! `uproot` + `awkward` + `numpy` + `vector` + `coffea` + `boost-histogram`.
//!
//! Usage:
//! ```text
//! cargo run --release --all-features --example verify_parity -- \
//!     run <input.root> <out_dir> [--max-events N]
//! ```

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Write};
use std::path::Path;
use std::process;

use hep_columns::analysis::{CutflowStep, LumiMask, PackedSelection, Weights};
use hep_columns::angles;
use hep_columns::bits;
use hep_columns::hist;
use hep_columns::lists;
use hep_columns::reduce;
use hep_columns::root as root_col;
use hep_columns::tables::{Directions, Match};
use hep_columns::vectors::{self, Momentum, Particles};
use hep_columns::{counts, Jagged, JaggedSlice};
use hep_hist::{json as hist_json, zip as hist_zip, Axis, Histogram, Storage, StorageType};
use hep_root::columns::Kind;
use hep_root::{LocalFile, RNTuple, RootFile, Tree, Values};

const M_Z: f64 = 91.1876;

enum EventSource {
    Tree(Tree),
    RNTuple(RNTuple),
}

struct RootDataset {
    rf: RootFile<LocalFile>,
    source: EventSource,
    entries: u64,
}

impl RootDataset {
    fn open(path: &Path, max_events: Option<u64>) -> Result<Self, String> {
        let rf = RootFile::open(LocalFile::open(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let (source, total) = if let Ok(nt) = rf.rntuple_at("Events") {
            let n = nt.entries;
            (EventSource::RNTuple(nt), n)
        } else if let Ok(tree) = rf.tree("Events") {
            let n = u64::try_from(tree.entries).unwrap_or(0);
            (EventSource::Tree(tree), n)
        } else {
            return Err(
                "file does not contain an `Events` TTree or Format 1.0 ROOT::RNTuple".into(),
            );
        };
        let entries = max_events.map_or(total, |m| total.min(m));
        Ok(Self {
            rf,
            source,
            entries,
        })
    }

    fn format_name(&self) -> &'static str {
        match self.source {
            EventSource::Tree(_) => "ttree",
            EventSource::RNTuple(_) => "rntuple",
        }
    }

    fn has_column(&self, name: &str) -> bool {
        match &self.source {
            EventSource::Tree(tree) => tree.branch(name).is_some(),
            EventSource::RNTuple(nt) => nt.field(name).is_some(),
        }
    }

    fn read_values(&self, name: &str) -> Result<Values, String> {
        match &self.source {
            EventSource::Tree(tree) => {
                let branch = tree
                    .branch(name)
                    .ok_or_else(|| format!("missing TTree branch {name:?}"))?;
                self.rf
                    .read_range(branch, 0, self.entries as i64)
                    .map_err(|e| format!("reading branch {name:?}: {e}"))
            }
            EventSource::RNTuple(nt) => {
                let data = self
                    .rf
                    .read_field(nt, name, 0, self.entries)
                    .map_err(|e| format!("reading RNTuple field {name:?}: {e}"))?;
                data.into_values().ok_or_else(|| {
                    format!("RNTuple field {name:?} is not numeric scalar/1D collection")
                })
            }
        }
    }

    fn read_flat_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let v = self.read_values(name)?;
        match v.kind {
            Kind::F32 => root_col::flat_f32(&v).map_err(|e| format!("{name}: {e}")),
            Kind::F64 => Ok(root_col::flat_f64(&v)
                .map_err(|e| format!("{name}: {e}"))?
                .into_iter()
                .map(|x| x as f32)
                .collect()),
            other => Err(format!("{name}: expected F32/F64, got {other:?}")),
        }
    }

    fn read_flat_f64(&self, name: &str) -> Result<Vec<f64>, String> {
        let v = self.read_values(name)?;
        match v.kind {
            Kind::F64 => root_col::flat_f64(&v).map_err(|e| format!("{name}: {e}")),
            Kind::F32 => Ok(root_col::flat_f32(&v)
                .map_err(|e| format!("{name}: {e}"))?
                .into_iter()
                .map(f64::from)
                .collect()),
            other => Err(format!("{name}: expected F32/F64, got {other:?}")),
        }
    }

    fn read_flat_u32(&self, name: &str) -> Result<Vec<u32>, String> {
        let v = self.read_values(name)?;
        match v.kind {
            Kind::U32 => root_col::flat_u32(&v).map_err(|e| format!("{name}: {e}")),
            Kind::I32 => Ok(root_col::flat_i32(&v)
                .map_err(|e| format!("{name}: {e}"))?
                .into_iter()
                .map(|x| x as u32)
                .collect()),
            Kind::U64 => Ok(root_col::flat_u64(&v)
                .map_err(|e| format!("{name}: {e}"))?
                .into_iter()
                .map(|x| x as u32)
                .collect()),
            other => Err(format!("{name}: expected U32/I32/U64, got {other:?}")),
        }
    }

    fn read_flat_bool(&self, name: &str) -> Result<Vec<bool>, String> {
        let v = self.read_values(name)?;
        root_col::flat_bool(&v).map_err(|e| format!("{name}: {e}"))
    }

    fn read_jagged_f32(&self, name: &str) -> Result<Jagged<f32>, String> {
        let v = self.read_values(name)?;
        match v.kind {
            Kind::F32 => root_col::jagged_f32(&v).map_err(|e| format!("{name}: {e}")),
            Kind::F64 => {
                let j = root_col::jagged_f64(&v).map_err(|e| format!("{name}: {e}"))?;
                Ok(Jagged {
                    offsets: j.offsets,
                    values: j.values.into_iter().map(|x| x as f32).collect(),
                })
            }
            other => Err(format!("{name}: expected jagged F32/F64, got {other:?}")),
        }
    }

    fn read_jagged_i64(&self, name: &str) -> Result<Jagged<i64>, String> {
        let v = self.read_values(name)?;
        macro_rules! widen {
            ($f:ident) => {{
                let j = root_col::$f(&v).map_err(|e| format!("{name}: {e}"))?;
                Ok(Jagged {
                    offsets: j.offsets,
                    values: j.values.into_iter().map(i64::from).collect(),
                })
            }};
        }
        match v.kind {
            Kind::I8 => widen!(jagged_i8),
            Kind::U8 => widen!(jagged_u8),
            Kind::I16 => widen!(jagged_i16),
            Kind::U16 => widen!(jagged_u16),
            Kind::I32 => widen!(jagged_i32),
            Kind::U32 => widen!(jagged_u32),
            Kind::I64 => root_col::jagged_i64(&v).map_err(|e| format!("{name}: {e}")),
            other => Err(format!("{name}: expected jagged integer, got {other:?}")),
        }
    }
}

/// Binary + JSON manifest writer for exact zero-loss IEEE-754 array serialization.
struct DumpWriter {
    bin: BufWriter<File>,
    pos: u64,
    entries: Vec<(String, String)>,
}

impl DumpWriter {
    fn new(out_dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
        let bin_file = File::create(out_dir.join("arrays.bin")).map_err(|e| e.to_string())?;
        Ok(Self {
            bin: BufWriter::new(bin_file),
            pos: 0,
            entries: Vec::new(),
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let start = self.pos;
        self.bin.write_all(bytes).map_err(|e| e.to_string())?;
        self.pos += bytes.len() as u64;
        Ok(start)
    }

    fn write_f64s(&mut self, vals: &[f64]) -> Result<u64, String> {
        let mut buf = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn write_i64s(&mut self, vals: &[i64]) -> Result<u64, String> {
        let mut buf = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn write_u64s(&mut self, vals: &[u64]) -> Result<u64, String> {
        let mut buf = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn write_usizes(&mut self, vals: &[usize]) -> Result<u64, String> {
        let mut buf = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            buf.extend_from_slice(&(v as u64).to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn write_bools(&mut self, vals: &[bool]) -> Result<u64, String> {
        let buf: Vec<u8> = vals.iter().map(|&b| u8::from(b)).collect();
        self.write_bytes(&buf)
    }

    fn add_flat_f64(&mut self, name: &str, vals: &[f64]) -> Result<(), String> {
        let off = self.write_f64s(vals)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"flat","dtype":"f64","offset":{off},"len":{}}}"#,
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_flat_u64(&mut self, name: &str, vals: &[usize]) -> Result<(), String> {
        let off = self.write_usizes(vals)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"flat","dtype":"u64","offset":{off},"len":{}}}"#,
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_flat_bool(&mut self, name: &str, vals: &[bool]) -> Result<(), String> {
        let off = self.write_bools(vals)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"flat","dtype":"bool","offset":{off},"len":{}}}"#,
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_flat_opt_f64(&mut self, name: &str, vals: &[Option<f64>]) -> Result<(), String> {
        let raw: Vec<f64> = vals.iter().map(|o| o.unwrap_or(0.0)).collect();
        let valid: Vec<bool> = vals.iter().map(Option::is_some).collect();
        let v_off = self.write_f64s(&raw)?;
        let m_off = self.write_bools(&valid)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"flat_option","dtype":"f64","values_offset":{v_off},"valid_offset":{m_off},"len":{}}}"#,
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_flat_opt_u64(&mut self, name: &str, vals: &[Option<usize>]) -> Result<(), String> {
        let raw: Vec<u64> = vals.iter().map(|o| o.unwrap_or(0) as u64).collect();
        let valid: Vec<bool> = vals.iter().map(Option::is_some).collect();
        let v_off = self.write_u64s(&raw)?;
        let m_off = self.write_bools(&valid)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"flat_option","dtype":"u64","values_offset":{v_off},"valid_offset":{m_off},"len":{}}}"#,
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_jagged_f64(
        &mut self,
        name: &str,
        offsets: &[usize],
        vals: &[f64],
    ) -> Result<(), String> {
        let o_off = self.write_usizes(offsets)?;
        let v_off = self.write_f64s(vals)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"jagged","dtype":"f64","offsets_offset":{o_off},"offsets_len":{},"values_offset":{v_off},"values_len":{}}}"#,
                offsets.len(),
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_jagged_u64(
        &mut self,
        name: &str,
        offsets: &[usize],
        vals: &[usize],
    ) -> Result<(), String> {
        let o_off = self.write_usizes(offsets)?;
        let v_off = self.write_usizes(vals)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"jagged","dtype":"u64","offsets_offset":{o_off},"offsets_len":{},"values_offset":{v_off},"values_len":{}}}"#,
                offsets.len(),
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_jagged_bool(
        &mut self,
        name: &str,
        offsets: &[usize],
        vals: &[bool],
    ) -> Result<(), String> {
        let o_off = self.write_usizes(offsets)?;
        let v_off = self.write_bools(vals)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"jagged","dtype":"bool","offsets_offset":{o_off},"offsets_len":{},"values_offset":{v_off},"values_len":{}}}"#,
                offsets.len(),
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_jagged_opt_f64(
        &mut self,
        name: &str,
        offsets: &[usize],
        vals: &[Option<f64>],
    ) -> Result<(), String> {
        let raw: Vec<f64> = vals.iter().map(|o| o.unwrap_or(0.0)).collect();
        let valid: Vec<bool> = vals.iter().map(Option::is_some).collect();
        let o_off = self.write_usizes(offsets)?;
        let v_off = self.write_f64s(&raw)?;
        let m_off = self.write_bools(&valid)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"jagged_option","dtype":"f64","offsets_offset":{o_off},"offsets_len":{},"values_offset":{v_off},"valid_offset":{m_off},"values_len":{}}}"#,
                offsets.len(),
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_jagged_opt_i64(
        &mut self,
        name: &str,
        offsets: &[usize],
        vals: &[Option<usize>],
    ) -> Result<(), String> {
        let raw: Vec<i64> = vals.iter().map(|o| o.map_or(-1, |x| x as i64)).collect();
        let valid: Vec<bool> = vals.iter().map(Option::is_some).collect();
        let o_off = self.write_usizes(offsets)?;
        let v_off = self.write_i64s(&raw)?;
        let m_off = self.write_bools(&valid)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"jagged_option","dtype":"i64","offsets_offset":{o_off},"offsets_len":{},"values_offset":{v_off},"valid_offset":{m_off},"values_len":{}}}"#,
                offsets.len(),
                vals.len()
            ),
        ));
        Ok(())
    }

    fn add_jagged_match(&mut self, name: &str, m: &Jagged<Option<Match>>) -> Result<(), String> {
        let idx: Vec<i64> = m
            .values
            .iter()
            .map(|o| o.map_or(-1, |x| x.index as i64))
            .collect();
        let dr: Vec<f64> = m
            .values
            .iter()
            .map(|o| o.map_or(f64::NAN, |x| x.delta_r))
            .collect();
        let valid: Vec<bool> = m.values.iter().map(Option::is_some).collect();
        let o_off = self.write_usizes(&m.offsets)?;
        let i_off = self.write_i64s(&idx)?;
        let d_off = self.write_f64s(&dr)?;
        let m_off = self.write_bools(&valid)?;
        self.entries.push((
            name.into(),
            format!(
                r#"{{"kind":"jagged_match","offsets_offset":{o_off},"offsets_len":{},"index_offset":{i_off},"delta_r_offset":{d_off},"valid_offset":{m_off},"values_len":{}}}"#,
                m.offsets.len(),
                m.values.len()
            ),
        ));
        Ok(())
    }

    fn add_cutflow(&mut self, name: &str, steps: &[CutflowStep]) {
        let items: Vec<String> = steps
            .iter()
            .map(|s| {
                format!(
                    r#"{{"name":{:?},"count":{},"sum_weights":{:.17e},"sum_weights_sq":{:.17e}}}"#,
                    s.name, s.count, s.sum_weights, s.sum_weights_sq
                )
            })
            .collect();
        self.entries.push((
            name.into(),
            format!(r#"{{"kind":"cutflow","steps":[{}]}}"#, items.join(",")),
        ));
    }

    fn finish(mut self, out_dir: &Path, format: &str, entries: u64) -> Result<(), String> {
        self.bin.flush().map_err(|e| e.to_string())?;
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"format\": \"{format}\",\n"));
        out.push_str(&format!("  \"entries\": {entries},\n"));
        out.push_str("  \"items\": {\n");
        for (i, (k, v)) in self.entries.iter().enumerate() {
            let comma = if i + 1 < self.entries.len() { "," } else { "" };
            out.push_str(&format!("    {k:?}: {v}{comma}\n"));
        }
        out.push_str("  }\n}\n");
        fs::write(out_dir.join("manifest.json"), out).map_err(|e| e.to_string())
    }
}

fn run_parity(input_path: &Path, out_dir: &Path, max_events: Option<u64>) -> Result<(), String> {
    let ds = RootDataset::open(input_path, max_events)?;
    let n_ev = ds.entries as usize;
    let mut dump = DumpWriter::new(out_dir)?;

    // --- Decode core NanoAOD columns ---
    let run = ds.read_flat_u32("run")?;
    let lumi = ds.read_flat_u32("luminosityBlock")?;
    let met_pt = ds.read_flat_f32("MET_pt")?;
    let met_phi = ds.read_flat_f32("MET_phi")?;
    let gen_w = if ds.has_column("genWeight") {
        ds.read_flat_f64("genWeight")?
    } else {
        vec![1.0; n_ev]
    };

    let jet_pt = ds.read_jagged_f32("Jet_pt")?;
    let jet_eta = ds.read_jagged_f32("Jet_eta")?;
    let jet_phi = ds.read_jagged_f32("Jet_phi")?;
    let jet_mass = ds.read_jagged_f32("Jet_mass")?;

    let mu_pt = ds.read_jagged_f32("Muon_pt")?;
    let mu_eta = ds.read_jagged_f32("Muon_eta")?;
    let mu_phi = ds.read_jagged_f32("Muon_phi")?;
    let mu_mass = ds.read_jagged_f32("Muon_mass")?;
    let mu_charge = ds.read_jagged_i64("Muon_charge")?;

    // --- 1. Layout & ROOT decode ---
    let jet_pt_f64: Vec<f64> = jet_pt.values.iter().map(|&v| f64::from(v)).collect();
    dump.add_jagged_f64("jet_pt_raw", &jet_pt.offsets, &jet_pt_f64)?;
    dump.add_flat_u64("jet_counts", &counts(&jet_pt.offsets))?;
    dump.add_flat_u64("muon_counts", &counts(&mu_pt.offsets))?;

    let tail_slice = JaggedSlice::new(&jet_pt.offsets, &jet_pt.values).slice_events(n_ev / 2..n_ev);
    let tail_owned = tail_slice.map(f64::from);
    dump.add_jagged_f64("jet_pt_tail_slice", &tail_owned.offsets, &tail_owned.values)?;

    // --- 2. Angles ---
    let jet_dphi_met = angles::delta_phi_to_event(&jet_phi.offsets, &jet_phi.values, &met_phi);
    dump.add_jagged_f64("jet_dphi_met", &jet_dphi_met.offsets, &jet_dphi_met.values)?;

    let zero_eta = vec![0.0_f32; n_ev];
    let jet_dr_met = angles::delta_r_to_event(
        &jet_eta.offsets,
        &jet_eta.values,
        &jet_phi.values,
        &zero_eta,
        &met_phi,
    );
    dump.add_jagged_f64("jet_dr_met", &jet_dr_met.offsets, &jet_dr_met.values)?;

    let jets = Particles::new(
        &jet_pt.offsets,
        &jet_pt.values,
        &jet_eta.values,
        &jet_phi.values,
        Some(&jet_mass.values),
    );
    let muons = Particles::new(
        &mu_pt.offsets,
        &mu_pt.values,
        &mu_eta.values,
        &mu_phi.values,
        Some(&mu_mass.values),
    );

    let jet_pairs = jets.pairs();
    let jet_pair_dphi: Vec<f64> = jet_pairs
        .first
        .iter()
        .zip(&jet_pairs.second)
        .map(|(&a, &b)| {
            angles::delta_phi(f64::from(jet_phi.values[a]), f64::from(jet_phi.values[b]))
        })
        .collect();
    let jet_pair_dr: Vec<f64> = jet_pairs
        .first
        .iter()
        .zip(&jet_pairs.second)
        .map(|(&a, &b)| {
            angles::delta_r(
                f64::from(jet_eta.values[a]),
                f64::from(jet_phi.values[a]),
                f64::from(jet_eta.values[b]),
                f64::from(jet_phi.values[b]),
            )
        })
        .collect();
    let jet_pair_dr2: Vec<f64> = jet_pairs
        .first
        .iter()
        .zip(&jet_pairs.second)
        .map(|(&a, &b)| {
            angles::delta_r2(
                f64::from(jet_eta.values[a]),
                f64::from(jet_phi.values[a]),
                f64::from(jet_eta.values[b]),
                f64::from(jet_phi.values[b]),
            )
        })
        .collect();
    let jet_rapidities: Vec<f64> = (0..jet_pt.values.len())
        .map(|i| {
            Momentum::from_detector(
                f64::from(jet_pt.values[i]),
                f64::from(jet_eta.values[i]),
                f64::from(jet_phi.values[i]),
                f64::from(jet_mass.values[i]),
            )
            .rapidity()
        })
        .collect();
    let jet_pair_dy_phi: Vec<f64> = jet_pairs
        .first
        .iter()
        .zip(&jet_pairs.second)
        .map(|(&a, &b)| {
            angles::delta_rapidity_phi(
                jet_rapidities[a],
                f64::from(jet_phi.values[a]),
                jet_rapidities[b],
                f64::from(jet_phi.values[b]),
            )
        })
        .collect();
    dump.add_jagged_f64("jet_pair_dphi", &jet_pairs.offsets, &jet_pair_dphi)?;
    dump.add_jagged_f64("jet_pair_dr", &jet_pairs.offsets, &jet_pair_dr)?;
    dump.add_jagged_f64("jet_pair_dr2", &jet_pairs.offsets, &jet_pair_dr2)?;
    dump.add_jagged_f64("jet_pair_dy_phi", &jet_pairs.offsets, &jet_pair_dy_phi)?;

    // --- 3. Four-momenta & kinematics ---
    let jet_sums: Vec<Momentum> = jets.sum_per_event().collect();
    dump.add_flat_f64(
        "jet_sum_px",
        &jet_sums.iter().map(|m| m.px).collect::<Vec<_>>(),
    )?;
    dump.add_flat_f64(
        "jet_sum_py",
        &jet_sums.iter().map(|m| m.py).collect::<Vec<_>>(),
    )?;
    dump.add_flat_f64(
        "jet_sum_pz",
        &jet_sums.iter().map(|m| m.pz).collect::<Vec<_>>(),
    )?;
    dump.add_flat_f64(
        "jet_sum_e",
        &jet_sums.iter().map(|m| m.e).collect::<Vec<_>>(),
    )?;
    dump.add_flat_f64(
        "jet_sum_pt",
        &jet_sums
            .iter()
            .copied()
            .map(Momentum::pt)
            .collect::<Vec<_>>(),
    )?;
    dump.add_flat_f64(
        "jet_sum_mass",
        &jet_sums
            .iter()
            .copied()
            .map(Momentum::mass)
            .collect::<Vec<_>>(),
    )?;

    let ht = jets.ht();
    let mht = jets.mht();
    dump.add_flat_f64("event_ht", &ht)?;
    dump.add_flat_f64(
        "event_mht_pt",
        &mht.iter().map(|t| t.pt()).collect::<Vec<_>>(),
    )?;
    dump.add_flat_f64(
        "event_mht_phi",
        &mht.iter().map(|t| t.phi()).collect::<Vec<_>>(),
    )?;

    let pair_m = jets.pair_masses();
    dump.add_jagged_f64("jet_pair_masses", &pair_m.offsets, &pair_m.values)?;

    let jets_top6 = jets.slice_prefix(6);
    let jets_top6_view = jets_top6.as_view();
    let trip_m = jets_top6_view.triplet_masses_of(&jets_top6_view.triplets());
    dump.add_jagged_f64("jet_triplet_masses", &trip_m.offsets, &trip_m.values)?;

    let cross_jm = jets.cross_pair_masses(muons);
    dump.add_jagged_f64("jet_muon_cross_masses", &cross_jm.offsets, &cross_jm.values)?;

    // Leading muon transverse mass with MET.
    let lead_mu_pt = lists::firsts(&mu_pt.offsets, &mu_pt.values);
    let lead_mu_phi = lists::firsts(&mu_phi.offsets, &mu_phi.values);
    let mut lead_mu_mt_w = Vec::with_capacity(n_ev);
    for ev in 0..n_ev {
        match (lead_mu_pt[ev], lead_mu_phi[ev]) {
            (Some(pt), Some(phi)) => lead_mu_mt_w.push(Some(vectors::transverse_mass(
                f64::from(pt),
                f64::from(phi),
                f64::from(met_pt[ev]),
                f64::from(met_phi[ev]),
            ))),
            _ => lead_mu_mt_w.push(None),
        }
    }
    dump.add_flat_opt_f64("leading_muon_mt_w", &lead_mu_mt_w)?;

    // Boost leading jet to the CM rest frame of (jet0 + jet1) for events with >= 2 jets.
    let j0 = jets.nth_momentum(0);
    let j1 = jets.nth_momentum(1);
    let mut cm_pt = Vec::with_capacity(n_ev);
    let mut cm_eta = Vec::with_capacity(n_ev);
    let mut cm_phi = Vec::with_capacity(n_ev);
    let mut cm_mass = Vec::with_capacity(n_ev);
    let mut cm_e = Vec::with_capacity(n_ev);
    for ev in 0..n_ev {
        match (j0[ev], j1[ev]) {
            (Some(a), Some(b)) => {
                let boosted = a.boost_to_rest_of(a.plus(b));
                cm_pt.push(Some(boosted.pt()));
                cm_eta.push(Some(boosted.eta()));
                cm_phi.push(Some(boosted.phi()));
                cm_mass.push(Some(boosted.mass()));
                cm_e.push(Some(boosted.e));
            }
            _ => {
                cm_pt.push(None);
                cm_eta.push(None);
                cm_phi.push(None);
                cm_mass.push(None);
                cm_e.push(None);
            }
        }
    }
    dump.add_flat_opt_f64("lead_jet_boost_cm_pt", &cm_pt)?;
    dump.add_flat_opt_f64("lead_jet_boost_cm_eta", &cm_eta)?;
    dump.add_flat_opt_f64("lead_jet_boost_cm_phi", &cm_phi)?;
    dump.add_flat_opt_f64("lead_jet_boost_cm_mass", &cm_mass)?;
    dump.add_flat_opt_f64("lead_jet_boost_cm_e", &cm_e)?;

    // --- 4. Lists, filtering, sorting, gathering, combinatorics & GenPart ---
    let jet_ord_desc = lists::argsort_desc(&jet_pt.offsets, &jet_pt.values);
    let jet_sorted_desc = lists::sort_desc(&jet_pt.offsets, &jet_pt.values);
    dump.add_jagged_u64(
        "jet_argsort_desc",
        &jet_ord_desc.offsets,
        &jet_ord_desc.local_indices,
    )?;
    dump.add_jagged_f64(
        "jet_pt_sorted_desc",
        &jet_sorted_desc.offsets,
        &jet_sorted_desc
            .values
            .iter()
            .map(|&v| f64::from(v))
            .collect::<Vec<_>>(),
    )?;

    let first_jet: Vec<Option<f64>> = lists::firsts(&jet_pt.offsets, &jet_pt.values)
        .into_iter()
        .map(|o| o.map(f64::from))
        .collect();
    let second_jet: Vec<Option<f64>> = lists::nth(&jet_pt.offsets, &jet_pt.values, 1)
        .into_iter()
        .map(|o| o.map(f64::from))
        .collect();
    let pad3 = lists::pad_none(&jet_pt.offsets, &jet_pt.values, 3, false);
    let pad3_f64: Vec<Option<f64>> = pad3.values.into_iter().map(|o| o.map(f64::from)).collect();
    let clipped = lists::clip_slice(&jet_pt.values, 25.0, 150.0);
    dump.add_flat_opt_f64("jet_first_pt", &first_jet)?;
    dump.add_flat_opt_f64("jet_second_pt", &second_jet)?;
    dump.add_jagged_opt_f64("jet_pad3_pt", &pad3.offsets, &pad3_f64)?;
    dump.add_jagged_f64("jet_clip_pt", &jet_pt.offsets, &clipped)?;

    // Good jets mask (using Jet_jetId bit 1 when available).
    let jet_tight_id = if ds.has_column("Jet_jetId") {
        let jid = ds.read_jagged_i64("Jet_jetId")?;
        let tight = bits::has_bit_slice(&jid.values, 1);
        dump.add_jagged_bool("jet_tight_id", &jid.offsets, &tight)?;
        tight
    } else {
        vec![true; jet_pt.values.len()]
    };
    let good_jet_mask: Vec<bool> = (0..jet_pt.values.len())
        .map(|i| jet_pt.values[i] > 30.0 && jet_eta.values[i].abs() < 2.4 && jet_tight_id[i])
        .collect();
    let good_jet_sel = lists::select_mask(&jet_pt.offsets, &good_jet_mask);
    let good_jets = jets.apply(&good_jet_sel);
    dump.add_jagged_f64(
        "good_jet_pt",
        &good_jets.offsets,
        &good_jets
            .pt
            .iter()
            .map(|&v| f64::from(v))
            .collect::<Vec<_>>(),
    )?;

    // Cross-reference gather: Muon_jetIdx -> Jet_btagDeepFlavB (with -1 sentinel -> -1.0).
    if ds.has_column("Muon_jetIdx") && ds.has_column("Jet_btagDeepFlavB") {
        let mu_jidx = ds.read_jagged_i64("Muon_jetIdx")?;
        let jet_btag = ds.read_jagged_f32("Jet_btagDeepFlavB")?;
        let matched_btag = lists::take_values_or(
            &jet_btag.offsets,
            &jet_btag.values,
            &mu_jidx.offsets,
            &mu_jidx.values,
            -1.0_f32,
        );
        dump.add_jagged_f64(
            "muon_matched_jet_btag",
            &matched_btag.offsets,
            &matched_btag
                .values
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>(),
        )?;
    }

    // Optional electrons: join(Muon_pt, Electron_pt) + VID bitmap bitfield extraction.
    let el_pt_opt = if ds.has_column("Electron_pt") {
        let el_pt = ds.read_jagged_f32("Electron_pt")?;
        let joined = lists::join(&[
            (&mu_pt.offsets, &mu_pt.values),
            (&el_pt.offsets, &el_pt.values),
        ])
        .ok_or_else(|| "join(Muon_pt, Electron_pt) event count mismatch".to_string())?;
        dump.add_jagged_f64(
            "lep_joined_pt",
            &joined.offsets,
            &joined
                .values
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>(),
        )?;
        Some(el_pt)
    } else {
        None
    };

    if ds.has_column("Electron_vidNestedWPBitmap") {
        let el_vid = ds.read_jagged_i64("Electron_vidNestedWPBitmap")?;
        let mut cut_vals = Vec::with_capacity(10);
        for cut in 0..10u32 {
            cut_vals.push(bits::extract_bits_slice(&el_vid.values, cut * 3, 3));
        }
        let med_noiso: Vec<bool> = (0..el_vid.values.len())
            .map(|i| (0..10usize).all(|cut| cut == 7 || cut_vals[cut][i] >= 3))
            .collect();
        dump.add_jagged_bool("ele_vid_med_noiso", &el_vid.offsets, &med_noiso)?;
    }

    // OSSF dimuon pairs and candidate closest to m_Z.
    let ossf = muons
        .pairs()
        .filter(|a, b| mu_charge.values[a] * mu_charge.values[b] < 0);
    let ossf_m = muons.pair_masses_of(&ossf);
    dump.add_jagged_f64("ossf_dimuon_masses", &ossf_m.offsets, &ossf_m.values)?;
    let z_dist = ossf_m.map(|m| (m - M_Z).abs());
    let z_idx = z_dist.as_slice().argmin();
    let best_z = ossf_m.as_slice().take_one(&z_idx);
    dump.add_flat_opt_f64("best_z_dimuon_mass", &best_z)?;

    // Disjoint 4-jet pairings count per event on top-6 jets.
    let quad_counts: Vec<usize> =
        counts(&lists::disjoint_pair_of_pairs(&jets_top6.offsets).offsets);
    dump.add_flat_u64("disjoint_4jet_count", &quad_counts)?;

    // Optional GenPart genealogy + statusFlags bits/popcount.
    if ds.has_column("GenPart_genPartIdxMother") && ds.has_column("GenPart_pdgId") {
        let gp_mom = ds.read_jagged_i64("GenPart_genPartIdxMother")?;
        let gp_pdg_i64 = ds.read_jagged_i64("GenPart_pdgId")?;
        let gp_pdg: Vec<i32> = gp_pdg_i64.values.iter().map(|&p| p as i32).collect();
        let dparent = lists::distinct_parent(&gp_mom.offsets, &gp_mom.values, &gp_pdg);
        let has_top = lists::has_ancestor(&gp_mom.offsets, &gp_mom.values, &gp_pdg, 6, true);
        let ch = lists::children(&gp_mom.offsets, &gp_mom.values);
        let n_children: Vec<usize> = ch.values.iter().map(Vec::len).collect();
        dump.add_jagged_opt_i64("genpart_distinct_parent", &dparent.offsets, &dparent.values)?;
        dump.add_jagged_bool(
            "genpart_has_top_ancestor",
            &has_top.offsets,
            &has_top.values,
        )?;
        dump.add_jagged_u64("genpart_n_children", &ch.offsets, &n_children)?;
    }

    if ds.has_column("GenPart_statusFlags") {
        let gp_sf = ds.read_jagged_i64("GenPart_statusFlags")?;
        let hp_last = bits::has_all_bits_slice(&gp_sf.values, (1 << 8) | (1 << 13));
        let pops: Vec<usize> = gp_sf
            .values
            .iter()
            .map(|&v| bits::popcount((v as u32) as u64) as usize)
            .collect();
        dump.add_jagged_bool("gen_hp_last", &gp_sf.offsets, &hp_last)?;
        dump.add_jagged_u64("gen_status_popcount", &gp_sf.offsets, &pops)?;
    }

    // --- 5. Per-event reductions & scans ---
    let jet_view = JaggedSlice::new(&jet_pt.offsets, &jet_pt.values);
    dump.add_flat_f64("red_sum_pt", &jet_view.sum())?;
    dump.add_flat_opt_f64("red_mean_pt", &jet_view.mean())?;
    dump.add_flat_opt_f64("red_var_ddof0_pt", &jet_view.var(0))?;
    dump.add_flat_opt_f64("red_std_ddof1_pt", &jet_view.std(1))?;
    let red_min: Vec<Option<f64>> = jet_view
        .min()
        .into_iter()
        .map(|o| o.map(f64::from))
        .collect();
    let red_max: Vec<Option<f64>> = jet_view
        .max()
        .into_iter()
        .map(|o| o.map(f64::from))
        .collect();
    dump.add_flat_opt_f64("red_min_pt", &red_min)?;
    dump.add_flat_opt_f64("red_max_pt", &red_max)?;
    dump.add_flat_opt_f64("red_ptp_pt", &jet_view.ptp())?;
    dump.add_flat_opt_u64("red_argmin_pt", &jet_view.argmin())?;
    dump.add_flat_opt_u64("red_argmax_pt", &jet_view.argmax())?;

    let pt_gt_50: Vec<bool> = jet_pt.values.iter().map(|&v| v > 50.0).collect();
    let pt_gt_20: Vec<bool> = jet_pt.values.iter().map(|&v| v > 20.0).collect();
    let pt_gt_30: Vec<bool> = jet_pt.values.iter().map(|&v| v > 30.0).collect();
    dump.add_flat_bool("red_any_pt50", &reduce::any(&jet_pt.offsets, &pt_gt_50))?;
    dump.add_flat_bool("red_all_pt20", &reduce::all(&jet_pt.offsets, &pt_gt_20))?;
    dump.add_flat_u64(
        "red_count_pt30",
        &reduce::count_true(&jet_pt.offsets, &pt_gt_30),
    )?;
    dump.add_flat_f64("scan_ht_cumsum", &reduce::cumsum(&ht))?;
    dump.add_flat_f64("scan_ht_diff", &reduce::diff(&ht))?;

    // --- 6. Delta-R matching & overlap removal ---
    let jet_dir = Directions::new(&jet_eta.offsets, &jet_eta.values, &jet_phi.values);
    let mu_dir = Directions::new(&mu_eta.offsets, &mu_eta.values, &mu_phi.values);
    let clean = jet_dir.none_within_dr(mu_dir, 0.4);
    let any_near = jet_dir.any_within_dr(mu_dir, 0.4);
    let cnt_near = jet_dir.count_within_dr(mu_dir, 0.4);
    let min_dr = jet_dir.min_dr(mu_dir);
    let nearest = jet_dir.nearest(mu_dir);
    let nearest_04 = jet_dir.nearest_within(mu_dir, 0.4);
    let second_nearest = jet_dir.ranked_nearest(mu_dir, 1);
    let farthest = jet_dir.farthest(mu_dir);
    let nearest_self = jet_dir.nearest_self();
    let match_uniq = jet_dir.match_unique(mu_dir, 0.4);

    dump.add_jagged_bool("jet_clean_from_muon", &clean.offsets, &clean.values)?;
    dump.add_jagged_bool("jet_any_near_muon", &any_near.offsets, &any_near.values)?;
    dump.add_jagged_u64("jet_count_near_muon", &cnt_near.offsets, &cnt_near.values)?;
    dump.add_jagged_opt_f64("jet_min_dr_muon", &min_dr.offsets, &min_dr.values)?;
    dump.add_jagged_match("jet_nearest_muon", &nearest)?;
    dump.add_jagged_match("jet_nearest_muon_04", &nearest_04)?;
    dump.add_jagged_match("jet_second_nearest_muon", &second_nearest)?;
    dump.add_jagged_match("jet_farthest_muon", &farthest)?;
    dump.add_jagged_match("jet_nearest_self", &nearest_self)?;
    dump.add_jagged_match("jet_match_unique_muon_04", &match_uniq)?;

    // --- 8. Analysis bookkeeping (LumiMask, PackedSelection, Weights) ---
    // Build a deterministic Golden-JSON-like LumiMask from the sorted unique runs in the file:
    // accept luminosity blocks in [1, median_lumi] for each run so both pass & fail are exercised.
    let mut run_lumis: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&r, &l) in run.iter().zip(&lumi) {
        run_lumis.entry(r).or_default().push(l);
    }
    let mut ranges: Vec<(u32, u32, u32)> = Vec::new();
    for (r, mut ls) in run_lumis {
        ls.sort_unstable();
        let cutoff = ls[ls.len() / 2];
        let lo = ls[0];
        ranges.push((r, lo, cutoff));
    }
    let lumi_mask_obj = LumiMask::from_ranges(&ranges);
    let pass_lumi = lumi_mask_obj.mask(&run, &lumi);
    dump.add_flat_bool("lumi_mask", &pass_lumi)?;

    let hlt = if ds.has_column("HLT_IsoMu24") {
        ds.read_flat_bool("HLT_IsoMu24")?
    } else {
        vec![true; n_ev]
    };
    let n_mu = counts(&mu_pt.offsets);
    let n_good_jet = counts(&good_jets.offsets);
    let ge1_mu: Vec<bool> = n_mu.iter().map(|&c| c >= 1).collect();
    let ge2_jet: Vec<bool> = n_good_jet.iter().map(|&c| c >= 2).collect();
    let ht_gt_100: Vec<bool> = ht.iter().map(|&h| h > 100.0).collect();

    let mut sel = PackedSelection::new(n_ev);
    sel.add("lumi", &pass_lumi);
    sel.add("hlt", &hlt);
    sel.add("ge1_mu", &ge1_mu);
    sel.add("ge2_good_jet", &ge2_jet);
    sel.add("ht_gt_100", &ht_gt_100);
    let cut_names = ["lumi", "hlt", "ge1_mu", "ge2_good_jet", "ht_gt_100"];
    dump.add_cutflow("cutflow_unweighted", &sel.cutflow(&cut_names, None));
    dump.add_cutflow("cutflow_weighted", &sel.cutflow(&cut_names, Some(&gen_w)));
    dump.add_cutflow(
        "n_minus_one_weighted",
        &sel.n_minus_one(&cut_names, Some(&gen_w)),
    );

    // Deterministic event weights (nominal + explicit PU variation + relative JES shift).
    let pu_nom: Vec<f64> = (0..n_ev)
        .map(|i| {
            if i % 11 == 0 {
                0.0
            } else {
                0.85 + 0.03 * (i % 10) as f64
            }
        })
        .collect();
    let pu_up: Vec<f64> = (0..n_ev).map(|i| 0.95 + 0.03 * (i % 10) as f64).collect();
    let pu_down: Vec<f64> = (0..n_ev).map(|i| 0.75 + 0.02 * (i % 10) as f64).collect();
    let jes_up: Vec<f64> = (0..n_ev)
        .map(|i| 1.0 + 0.01 * ((i % 5) as f64 + 1.0))
        .collect();
    let jes_down: Vec<f64> = (0..n_ev)
        .map(|i| 1.0 - 0.01 * ((i % 5) as f64 + 1.0))
        .collect();

    let mut weights = Weights::new(n_ev);
    weights.add_nominal("gen", &gen_w);
    weights.add("pu", &pu_nom, &pu_up, &pu_down);
    let ones = vec![1.0_f64; n_ev];
    weights.add_shift("jes", &ones, &jes_up, &jes_down);
    dump.add_flat_f64("weights_nominal", &weights.weight(None))?;
    dump.add_flat_f64("weights_pu_up", &weights.weight(Some("puUp")))?;
    dump.add_flat_f64("weights_pu_down", &weights.weight(Some("puDown")))?;
    dump.add_flat_f64("weights_jes_up", &weights.weight(Some("jesUp")))?;
    dump.add_flat_f64("weights_jes_down", &weights.weight(Some("jesDown")))?;
    dump.add_flat_f64(
        "weights_partial_no_pu",
        &weights.partial_weight(&[], &["pu"]),
    )?;

    // --- 9. Binning & hep-hist 0.2 UHI histograms, profiles & parallel fills ---
    let ss_edges = [0.0, 20.0, 40.0, 80.0, 150.0, 300.0];
    dump.add_flat_u64(
        "jet_pt_searchsorted_left",
        &hist::searchsorted_left(&ss_edges, &jet_pt.values),
    )?;
    dump.add_flat_u64(
        "jet_pt_searchsorted_right",
        &hist::searchsorted_right(&ss_edges, &jet_pt.values),
    )?;

    let mut h_ht = Histogram::new(
        vec![Axis::regular(20, 0.0, 1000.0).with_metadata("name", "ht")],
        Storage::Empty(StorageType::Weighted),
    )
    .map_err(|e| e.to_string())?
    .with_metadata("label", "Event HT [GeV]");
    hist::fill_histogram_1d(&mut h_ht, &ht, Some(&gen_w)).map_err(|e| e.to_string())?;

    let mut h_ht_par = Histogram::new(
        vec![Axis::regular(20, 0.0, 1000.0).with_metadata("name", "ht")],
        Storage::Empty(StorageType::Weighted),
    )
    .map_err(|e| e.to_string())?
    .with_metadata("label", "Event HT [GeV]");
    hist::fill_histogram_1d_par(&mut h_ht_par, &ht, Some(&gen_w)).map_err(|e| e.to_string())?;

    let jet_abs_eta: Vec<f64> = jet_eta.values.iter().map(|&e| f64::from(e).abs()).collect();
    let jet_w = lists::broadcast_event(&jet_pt.offsets, &gen_w);
    let make_2d_axes = || {
        vec![
            Axis::regular(10, 0.0, 250.0).with_metadata("name", "jet_pt"),
            Axis::variable([0.0, 0.8, 1.6, 2.4])
                .with_underflow(false)
                .with_metadata("name", "abs_eta"),
        ]
    };
    let mut h_jet_2d =
        Histogram::zeros(make_2d_axes(), StorageType::Weighted).map_err(|e| e.to_string())?;
    hist::fill_histogram_2d(
        &mut h_jet_2d,
        &jet_pt_f64,
        &jet_abs_eta,
        Some(&jet_w.values),
    )
    .map_err(|e| e.to_string())?;

    let mut h_jet_2d_par =
        Histogram::zeros(make_2d_axes(), StorageType::Weighted).map_err(|e| e.to_string())?;
    hist::fill_histogram_2d_par(
        &mut h_jet_2d_par,
        &jet_pt_f64,
        &jet_abs_eta,
        Some(&jet_w.values),
    )
    .map_err(|e| e.to_string())?;

    let mu_w = lists::broadcast_event(&mu_pt.offsets, &gen_w);
    let mut h_mu_q = Histogram::zeros(
        vec![Axis::category_int([-1, 1]).with_metadata("name", "charge")],
        StorageType::Weighted,
    )
    .map_err(|e| e.to_string())?;
    hist::fill_histogram_category_int(&mut h_mu_q, &mu_charge.values, Some(&mu_w.values))
        .map_err(|e| e.to_string())?;

    let n_el = el_pt_opt
        .as_ref()
        .map_or_else(|| vec![0usize; n_ev], |e| counts(&e.offsets));
    let channels: Vec<&str> = (0..n_ev)
        .map(
            |ev| match (n_mu[ev] >= 2, n_el[ev] >= 2, n_mu[ev] >= 1 && n_el[ev] >= 1) {
                (true, _, _) => "mumu",
                (false, true, _) => "ee",
                (false, false, true) => "emu",
                _ => "other",
            },
        )
        .collect();
    let mut h_chan = Histogram::zeros(
        vec![Axis::category_str(["ee", "mumu", "emu"]).with_metadata("name", "channel")],
        StorageType::Weighted,
    )
    .map_err(|e| e.to_string())?;
    hist::fill_histogram_category_str(&mut h_chan, &channels, Some(&gen_w))
        .map_err(|e| e.to_string())?;

    let mut h_lumi = Histogram::zeros(
        vec![Axis::boolean().with_metadata("name", "pass_lumi")],
        StorageType::Weighted,
    )
    .map_err(|e| e.to_string())?;
    hist::fill_histogram_bool(&mut h_lumi, &pass_lumi, Some(&gen_w)).map_err(|e| e.to_string())?;

    let mut p_mass_mean = Histogram::new(
        vec![Axis::regular(10, 0.0, 250.0).with_metadata("name", "jet_pt")],
        Storage::Empty(StorageType::Mean),
    )
    .map_err(|e| e.to_string())?;
    hist::fill_profile_1d(&mut p_mass_mean, &jet_pt.values, &jet_mass.values, None)
        .map_err(|e| e.to_string())?;

    let mut p_mass_wmean = Histogram::new(
        vec![Axis::regular(10, 0.0, 250.0).with_metadata("name", "jet_pt")],
        Storage::Empty(StorageType::WeightedMean),
    )
    .map_err(|e| e.to_string())?;
    hist::fill_profile_1d(
        &mut p_mass_wmean,
        &jet_pt.values,
        &jet_mass.values,
        Some(&jet_w.values),
    )
    .map_err(|e| e.to_string())?;

    let mut p_mass_2d_wmean = Histogram::zeros(
        vec![
            Axis::regular(5, 0.0, 250.0).with_metadata("name", "jet_pt"),
            Axis::variable([0.0, 1.2, 2.4])
                .with_underflow(false)
                .with_metadata("name", "abs_eta"),
        ],
        StorageType::WeightedMean,
    )
    .map_err(|e| e.to_string())?;
    hist::fill_profile_2d(
        &mut p_mass_2d_wmean,
        &jet_pt_f64,
        &jet_abs_eta,
        &jet_mass.values,
        Some(&jet_w.values),
    )
    .map_err(|e| e.to_string())?;

    let named: [(&str, &Histogram); 10] = [
        ("ht_1d", &h_ht),
        ("ht_1d_par", &h_ht_par),
        ("jet_pt_eta_2d", &h_jet_2d),
        ("jet_pt_eta_2d_par", &h_jet_2d_par),
        ("muon_charge_cat_int", &h_mu_q),
        ("channel_cat_str", &h_chan),
        ("lumi_pass_bool", &h_lumi),
        ("jet_mass_vs_pt_mean", &p_mass_mean),
        ("jet_mass_vs_pt_wmean", &p_mass_wmean),
        ("jet_mass_vs_pt_eta_wmean_2d", &p_mass_2d_wmean),
    ];
    let dense_json = hist_json::to_string_named(named).map_err(|e| e.to_string())?;
    let sparse_json = hist_json::to_string_named_sparse(named).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("histograms.json"), &dense_json).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("histograms_sparse.json"), &sparse_json).map_err(|e| e.to_string())?;

    let zip_opts = hist_zip::WriteOptions::new()
        .with_compression(hist_zip::Compression::Deflated)
        .with_sparse(true);
    let zip_bytes = hist_zip::write_with(Cursor::new(Vec::new()), named, &zip_opts)
        .map_err(|e| e.to_string())?
        .into_inner();
    fs::write(out_dir.join("histograms.zip"), &zip_bytes).map_err(|e| e.to_string())?;

    // Self-check that sparse JSON & Deflated sparse ZIP round-trip bit-identically in hep-hist!
    let back_sparse = hist_json::from_str_named(&sparse_json).map_err(|e| e.to_string())?;
    let back_zip = hist_zip::read(Cursor::new(&zip_bytes)).map_err(|e| e.to_string())?;
    for (name, h) in named {
        if !back_sparse[name].eq_bits(h) {
            return Err(format!("sparse JSON round-trip mismatch on {name}"));
        }
        if !back_zip[name].eq_bits(h) {
            return Err(format!("deflated sparse ZIP round-trip mismatch on {name}"));
        }
    }

    dump.finish(out_dir, ds.format_name(), ds.entries)?;
    println!(
        "verify_parity (Rust): processed {} events ({}) from {} -> {}",
        ds.entries,
        ds.format_name(),
        input_path.display(),
        out_dir.display()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 || args[1] != "run" {
        eprintln!(
            "Usage: {} run <input.root> <out_dir> [--max-events N]",
            args.first().map_or("verify_parity", String::as_str)
        );
        process::exit(2);
    }
    let input = Path::new(&args[2]);
    let out_dir = Path::new(&args[3]);
    let mut max_events: Option<u64> = None;
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--max-events" => {
                i += 1;
                let Some(raw) = args.get(i) else {
                    eprintln!("--max-events requires a number");
                    process::exit(2);
                };
                max_events = Some(raw.parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("invalid --max-events value: {raw}");
                    process::exit(2);
                }));
            }
            other => {
                eprintln!("unknown argument: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    if let Err(err) = run_parity(input, out_dir, max_events) {
        eprintln!("ERROR: {err}");
        process::exit(1);
    }
}
