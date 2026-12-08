//! Optional `hep-root` integration for decoding flat and jagged columns directly from ROOT files.
//!
//! All decoders operate on [`hep_root::Values`] returned by `RootFile::read_range` (for `TTree`s)
//! or [`hep_root::FieldData::into_values`] (for Format 1.0 `ROOT::RNTuple`s), validating the
//! element [`Kind`], flat-vs-jagged layout, byte alignment, and per-event count sums with zero
//! `unsafe` code.

use std::fmt;

use hep_root::columns::Kind;
use hep_root::Values;

use crate::Jagged;

/// Error returned when decoding a [`hep_root::Values`] buffer into typed flat or jagged columns.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RootColumnError {
    /// Column element [`Kind`] did not match the requested Rust scalar type.
    KindMismatch {
        /// Expected ROOT column element kind.
        expected: Kind,
        /// Actual ROOT column element kind.
        actual: Kind,
    },
    /// Expected a jagged column (`counts.is_some()`), but received a flat scalar column.
    ExpectedJagged,
    /// Expected a flat scalar column (`counts.is_none()`), but received a jagged column.
    ExpectedFlat,
    /// Byte buffer length is not a whole multiple of the element width.
    CorruptByteLength {
        /// Actual length of `values.bytes` in bytes.
        bytes: usize,
        /// Byte width of one element (`kind.size()`).
        width: usize,
    },
    /// Sum of per-event `counts` overflowed `usize` or did not match the number of elements in
    /// `bytes`.
    CountSumMismatch {
        /// Total elements implied by `counts` (`usize::MAX` if summation overflowed).
        expected_elements: usize,
        /// Actual number of elements present in `bytes` (`bytes.len() / kind.size()`).
        actual_elements: usize,
    },
}

impl fmt::Display for RootColumnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::KindMismatch { expected, actual } => write!(
                f,
                "ROOT column kind mismatch: expected {} ({expected:?}), got {} ({actual:?})",
                expected.name(),
                actual.name()
            ),
            Self::ExpectedJagged => {
                write!(f, "expected a jagged ROOT column (counts present), got a flat scalar column")
            }
            Self::ExpectedFlat => {
                write!(f, "expected a flat scalar ROOT column (no counts), got a jagged column")
            }
            Self::CorruptByteLength { bytes, width } => write!(
                f,
                "corrupt ROOT column byte length: {bytes} bytes is not a multiple of {width}-byte elements"
            ),
            Self::CountSumMismatch {
                expected_elements,
                actual_elements,
            } => write!(
                f,
                "ROOT column count sum mismatch: counts sum to {expected_elements} elements, but byte buffer holds {actual_elements}"
            ),
        }
    }
}

impl std::error::Error for RootColumnError {}

/// Validates a jagged [`hep_root::Values`] column and builds normalized event `offsets`
/// (length `events + 1`, starting at `0`).
///
/// Checks that `values.counts` is `Some`, `values.bytes.len()` is a multiple of
/// `values.kind.size()`, and the sum of `counts` equals `values.bytes.len() / values.kind.size()`.
pub fn offsets(values: &Values) -> Result<Vec<usize>, RootColumnError> {
    let Some(counts) = values.counts.as_deref() else {
        return Err(RootColumnError::ExpectedJagged);
    };
    let width = values.kind.size();
    if !values.bytes.len().is_multiple_of(width) {
        return Err(RootColumnError::CorruptByteLength {
            bytes: values.bytes.len(),
            width,
        });
    }
    let actual_elements = values.bytes.len() / width;
    let mut out = Vec::with_capacity(counts.len() + 1);
    let mut total = 0usize;
    out.push(0);
    for &count in counts {
        total = total
            .checked_add(count)
            .ok_or(RootColumnError::CountSumMismatch {
                expected_elements: usize::MAX,
                actual_elements,
            })?;
        out.push(total);
    }
    if total != actual_elements {
        return Err(RootColumnError::CountSumMismatch {
            expected_elements: total,
            actual_elements,
        });
    }
    Ok(out)
}

fn decode_jagged<T>(
    values: &Values,
    expected: Kind,
    decode: impl FnOnce(&[u8]) -> Vec<T>,
) -> Result<Jagged<T>, RootColumnError> {
    if values.kind != expected {
        return Err(RootColumnError::KindMismatch {
            expected,
            actual: values.kind,
        });
    }
    let offsets = offsets(values)?;
    Ok(Jagged {
        offsets,
        values: decode(&values.bytes),
    })
}

fn decode_flat<T>(
    values: &Values,
    expected: Kind,
    decode: impl FnOnce(&[u8]) -> Vec<T>,
) -> Result<Vec<T>, RootColumnError> {
    if values.kind != expected {
        return Err(RootColumnError::KindMismatch {
            expected,
            actual: values.kind,
        });
    }
    if values.counts.is_some() {
        return Err(RootColumnError::ExpectedFlat);
    }
    let width = expected.size();
    if !values.bytes.len().is_multiple_of(width) {
        return Err(RootColumnError::CorruptByteLength {
            bytes: values.bytes.len(),
            width,
        });
    }
    Ok(decode(&values.bytes))
}

#[inline]
fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[inline]
fn bytes_to_f64(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

#[inline]
fn bytes_to_i8(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

#[inline]
fn bytes_to_u8(bytes: &[u8]) -> Vec<u8> {
    bytes.to_vec()
}

#[inline]
fn bytes_to_i16(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[inline]
fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[inline]
fn bytes_to_i32(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[inline]
fn bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[inline]
fn bytes_to_i64(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

#[inline]
fn bytes_to_u64(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

#[inline]
fn bytes_to_bool(bytes: &[u8]) -> Vec<bool> {
    bytes.iter().map(|&b| b != 0).collect()
}

/// Decodes a jagged `Float_t` (`Kind::F32`) column into [`Jagged<f32>`].
pub fn jagged_f32(values: &Values) -> Result<Jagged<f32>, RootColumnError> {
    decode_jagged(values, Kind::F32, bytes_to_f32)
}

/// Decodes a jagged `Double_t` (`Kind::F64`) column into [`Jagged<f64>`].
pub fn jagged_f64(values: &Values) -> Result<Jagged<f64>, RootColumnError> {
    decode_jagged(values, Kind::F64, bytes_to_f64)
}

/// Decodes a jagged `Char_t` (`Kind::I8`) column into [`Jagged<i8>`].
pub fn jagged_i8(values: &Values) -> Result<Jagged<i8>, RootColumnError> {
    decode_jagged(values, Kind::I8, bytes_to_i8)
}

/// Decodes a jagged `UChar_t` (`Kind::U8`) column into [`Jagged<u8>`].
pub fn jagged_u8(values: &Values) -> Result<Jagged<u8>, RootColumnError> {
    decode_jagged(values, Kind::U8, bytes_to_u8)
}

/// Decodes a jagged `Short_t` (`Kind::I16`) column into [`Jagged<i16>`].
pub fn jagged_i16(values: &Values) -> Result<Jagged<i16>, RootColumnError> {
    decode_jagged(values, Kind::I16, bytes_to_i16)
}

/// Decodes a jagged `UShort_t` (`Kind::U16`) column into [`Jagged<u16>`].
pub fn jagged_u16(values: &Values) -> Result<Jagged<u16>, RootColumnError> {
    decode_jagged(values, Kind::U16, bytes_to_u16)
}

/// Decodes a jagged `Int_t` (`Kind::I32`) column into [`Jagged<i32>`].
pub fn jagged_i32(values: &Values) -> Result<Jagged<i32>, RootColumnError> {
    decode_jagged(values, Kind::I32, bytes_to_i32)
}

/// Decodes a jagged `UInt_t` (`Kind::U32`) column into [`Jagged<u32>`].
pub fn jagged_u32(values: &Values) -> Result<Jagged<u32>, RootColumnError> {
    decode_jagged(values, Kind::U32, bytes_to_u32)
}

/// Decodes a jagged `Long64_t` (`Kind::I64`) column into [`Jagged<i64>`].
pub fn jagged_i64(values: &Values) -> Result<Jagged<i64>, RootColumnError> {
    decode_jagged(values, Kind::I64, bytes_to_i64)
}

/// Decodes a jagged `ULong64_t` (`Kind::U64`) column into [`Jagged<u64>`].
pub fn jagged_u64(values: &Values) -> Result<Jagged<u64>, RootColumnError> {
    decode_jagged(values, Kind::U64, bytes_to_u64)
}

/// Decodes a jagged `Bool_t` (`Kind::Bool`) column into [`Jagged<bool>`].
pub fn jagged_bool(values: &Values) -> Result<Jagged<bool>, RootColumnError> {
    decode_jagged(values, Kind::Bool, bytes_to_bool)
}

/// Decodes a flat `Float_t` (`Kind::F32`) column into `Vec<f32>`.
pub fn flat_f32(values: &Values) -> Result<Vec<f32>, RootColumnError> {
    decode_flat(values, Kind::F32, bytes_to_f32)
}

/// Decodes a flat `Double_t` (`Kind::F64`) column into `Vec<f64>`.
pub fn flat_f64(values: &Values) -> Result<Vec<f64>, RootColumnError> {
    decode_flat(values, Kind::F64, bytes_to_f64)
}

/// Decodes a flat `Char_t` (`Kind::I8`) column into `Vec<i8>`.
pub fn flat_i8(values: &Values) -> Result<Vec<i8>, RootColumnError> {
    decode_flat(values, Kind::I8, bytes_to_i8)
}

/// Decodes a flat `UChar_t` (`Kind::U8`) column into `Vec<u8>`.
pub fn flat_u8(values: &Values) -> Result<Vec<u8>, RootColumnError> {
    decode_flat(values, Kind::U8, bytes_to_u8)
}

/// Decodes a flat `Short_t` (`Kind::I16`) column into `Vec<i16>`.
pub fn flat_i16(values: &Values) -> Result<Vec<i16>, RootColumnError> {
    decode_flat(values, Kind::I16, bytes_to_i16)
}

/// Decodes a flat `UShort_t` (`Kind::U16`) column into `Vec<u16>`.
pub fn flat_u16(values: &Values) -> Result<Vec<u16>, RootColumnError> {
    decode_flat(values, Kind::U16, bytes_to_u16)
}

/// Decodes a flat `Int_t` (`Kind::I32`) column into `Vec<i32>`.
pub fn flat_i32(values: &Values) -> Result<Vec<i32>, RootColumnError> {
    decode_flat(values, Kind::I32, bytes_to_i32)
}

/// Decodes a flat `UInt_t` (`Kind::U32`) column into `Vec<u32>`.
pub fn flat_u32(values: &Values) -> Result<Vec<u32>, RootColumnError> {
    decode_flat(values, Kind::U32, bytes_to_u32)
}

/// Decodes a flat `Long64_t` (`Kind::I64`) column into `Vec<i64>`.
pub fn flat_i64(values: &Values) -> Result<Vec<i64>, RootColumnError> {
    decode_flat(values, Kind::I64, bytes_to_i64)
}

/// Decodes a flat `ULong64_t` (`Kind::U64`) column into `Vec<u64>`.
pub fn flat_u64(values: &Values) -> Result<Vec<u64>, RootColumnError> {
    decode_flat(values, Kind::U64, bytes_to_u64)
}

/// Decodes a flat `Bool_t` (`Kind::Bool`) column into `Vec<bool>`.
pub fn flat_bool(values: &Values) -> Result<Vec<bool>, RootColumnError> {
    decode_flat(values, Kind::Bool, bytes_to_bool)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hep_root::source::{LocalFile, MemorySource};
    use hep_root::write::{Column, Directory, Options, Tree};
    use hep_root::RootFile;
    use std::path::Path;

    fn le_bytes<T: Copy, const N: usize>(items: &[T], to_le: impl Fn(T) -> [u8; N]) -> Vec<u8> {
        let mut out = Vec::with_capacity(items.len() * N);
        for &item in items {
            out.extend_from_slice(&to_le(item));
        }
        out
    }

    #[test]
    fn decodes_all_eleven_synthetic_jagged_types() {
        let counts = Some(vec![2, 0, 1]);

        let v_f32 = Values {
            kind: Kind::F32,
            bytes: le_bytes(&[1.5_f32, -2.25, 30.0], f32::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(offsets(&v_f32).unwrap(), vec![0, 2, 2, 3]);
        assert_eq!(
            jagged_f32(&v_f32).unwrap(),
            Jagged {
                offsets: vec![0, 2, 2, 3],
                values: vec![1.5, -2.25, 30.0]
            }
        );

        let v_f64 = Values {
            kind: Kind::F64,
            bytes: le_bytes(&[1.25_f64, -4.5, 91.1876], f64::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(
            jagged_f64(&v_f64).unwrap().values,
            vec![1.25, -4.5, 91.1876]
        );

        let v_i8 = Values {
            kind: Kind::I8,
            bytes: le_bytes(&[-128_i8, 0, 127], i8::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(jagged_i8(&v_i8).unwrap().values, vec![-128, 0, 127]);

        let v_u8 = Values {
            kind: Kind::U8,
            bytes: vec![0, 42, 255],
            counts: counts.clone(),
        };
        assert_eq!(jagged_u8(&v_u8).unwrap().values, vec![0, 42, 255]);

        let v_i16 = Values {
            kind: Kind::I16,
            bytes: le_bytes(&[-300_i16, 11, 32000], i16::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(jagged_i16(&v_i16).unwrap().values, vec![-300, 11, 32000]);

        let v_u16 = Values {
            kind: Kind::U16,
            bytes: le_bytes(&[0_u16, 1024, 65535], u16::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(jagged_u16(&v_u16).unwrap().values, vec![0, 1024, 65535]);

        let v_i32 = Values {
            kind: Kind::I32,
            bytes: le_bytes(&[-13_i32, 13, 211], i32::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(jagged_i32(&v_i32).unwrap().values, vec![-13, 13, 211]);

        let v_u32 = Values {
            kind: Kind::U32,
            bytes: le_bytes(&[1_u32, 2, 4_000_000_000], u32::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(
            jagged_u32(&v_u32).unwrap().values,
            vec![1, 2, 4_000_000_000]
        );

        let v_i64 = Values {
            kind: Kind::I64,
            bytes: le_bytes(&[-5_000_000_000_i64, 0, 9_000_000_000], i64::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(
            jagged_i64(&v_i64).unwrap().values,
            vec![-5_000_000_000, 0, 9_000_000_000]
        );

        let v_u64 = Values {
            kind: Kind::U64,
            bytes: le_bytes(&[0_u64, 1 << 40, u64::MAX], u64::to_le_bytes),
            counts: counts.clone(),
        };
        assert_eq!(
            jagged_u64(&v_u64).unwrap().values,
            vec![0, 1 << 40, u64::MAX]
        );

        let v_bool = Values {
            kind: Kind::Bool,
            bytes: vec![0, 1, 7], // any non-zero byte decodes to true
            counts,
        };
        assert_eq!(
            jagged_bool(&v_bool).unwrap().values,
            vec![false, true, true]
        );
    }

    #[test]
    fn round_trips_all_eleven_flat_types_through_hep_root_writer() {
        let mut dir = Directory::new();
        let tree = Tree::new(
            "Events",
            vec![
                ("c_bool".into(), Column::Bool(vec![true, false, true])),
                ("c_i8".into(), Column::I8(vec![-5, 0, 120])),
                ("c_u8".into(), Column::U8(vec![1, 42, 250])),
                ("c_i16".into(), Column::I16(vec![-1000, 0, 1000])),
                ("c_u16".into(), Column::U16(vec![0, 500, 65000])),
                ("c_i32".into(), Column::I32(vec![-13, 11, 211])),
                ("c_u32".into(), Column::U32(vec![273158, 273158, 273302])),
                ("c_i64".into(), Column::I64(vec![-1_000_000_000_000, 0, 42])),
                ("c_u64".into(), Column::U64(vec![1, 2, 10_000_000_000])),
                ("c_f32".into(), Column::F32(vec![12.5, -0.25, 91.0])),
                ("c_f64".into(), Column::F64(vec![125.125, -3.5, 0.0])),
            ],
        );
        dir.add_tree(tree).unwrap();
        let bytes = dir.to_bytes("test.root", &Options::default()).unwrap();

        let rf = RootFile::open(MemorySource(bytes)).unwrap();
        let t = rf.tree("Events").unwrap();
        assert_eq!(t.entries, 3);

        let read = |name: &str| rf.read_range(t.branch(name).unwrap(), 0, 3).unwrap();
        assert_eq!(flat_bool(&read("c_bool")).unwrap(), vec![true, false, true]);
        assert_eq!(flat_i8(&read("c_i8")).unwrap(), vec![-5, 0, 120]);
        assert_eq!(flat_u8(&read("c_u8")).unwrap(), vec![1, 42, 250]);
        assert_eq!(flat_i16(&read("c_i16")).unwrap(), vec![-1000, 0, 1000]);
        assert_eq!(flat_u16(&read("c_u16")).unwrap(), vec![0, 500, 65000]);
        assert_eq!(flat_i32(&read("c_i32")).unwrap(), vec![-13, 11, 211]);
        assert_eq!(
            flat_u32(&read("c_u32")).unwrap(),
            vec![273158, 273158, 273302]
        );
        assert_eq!(
            flat_i64(&read("c_i64")).unwrap(),
            vec![-1_000_000_000_000, 0, 42]
        );
        assert_eq!(
            flat_u64(&read("c_u64")).unwrap(),
            vec![1, 2, 10_000_000_000]
        );
        assert_eq!(flat_f32(&read("c_f32")).unwrap(), vec![12.5, -0.25, 91.0]);
        assert_eq!(flat_f64(&read("c_f64")).unwrap(), vec![125.125, -3.5, 0.0]);
    }

    #[test]
    fn reports_all_root_column_error_variants() {
        let flat_f32_val = Values {
            kind: Kind::F32,
            bytes: le_bytes(&[1.0_f32, 2.0], f32::to_le_bytes),
            counts: None,
        };
        assert_eq!(
            flat_f64(&flat_f32_val),
            Err(RootColumnError::KindMismatch {
                expected: Kind::F64,
                actual: Kind::F32
            })
        );
        assert_eq!(offsets(&flat_f32_val), Err(RootColumnError::ExpectedJagged));
        assert_eq!(
            jagged_f32(&flat_f32_val),
            Err(RootColumnError::ExpectedJagged)
        );

        let jagged_f32_val = Values {
            kind: Kind::F32,
            bytes: le_bytes(&[1.0_f32, 2.0], f32::to_le_bytes),
            counts: Some(vec![1, 1]),
        };
        assert_eq!(
            flat_f32(&jagged_f32_val),
            Err(RootColumnError::ExpectedFlat)
        );
        assert_eq!(
            jagged_i32(&jagged_f32_val),
            Err(RootColumnError::KindMismatch {
                expected: Kind::I32,
                actual: Kind::F32
            })
        );

        let corrupt_flat = Values {
            kind: Kind::F32,
            bytes: vec![0, 1, 2],
            counts: None,
        };
        assert_eq!(
            flat_f32(&corrupt_flat),
            Err(RootColumnError::CorruptByteLength { bytes: 3, width: 4 })
        );

        let corrupt_jagged = Values {
            kind: Kind::F64,
            bytes: vec![0; 10],
            counts: Some(vec![1]),
        };
        assert_eq!(
            jagged_f64(&corrupt_jagged),
            Err(RootColumnError::CorruptByteLength {
                bytes: 10,
                width: 8
            })
        );

        let count_mismatch = Values {
            kind: Kind::I32,
            bytes: vec![0; 8],        // 2 elements
            counts: Some(vec![2, 1]), // sums to 3
        };
        assert_eq!(
            jagged_i32(&count_mismatch),
            Err(RootColumnError::CountSumMismatch {
                expected_elements: 3,
                actual_elements: 2
            })
        );

        let count_overflow = Values {
            kind: Kind::U8,
            bytes: vec![1, 2],
            counts: Some(vec![usize::MAX, 1]),
        };
        assert_eq!(
            offsets(&count_overflow),
            Err(RootColumnError::CountSumMismatch {
                expected_elements: usize::MAX,
                actual_elements: 2
            })
        );
    }

    fn testdata_file(filename: &str) -> Option<std::path::PathBuf> {
        if let Ok(dir) = std::env::var("HEP_COLUMNS_TESTDATA_DIR") {
            let p = Path::new(&dir).join(filename);
            if p.exists() {
                return Some(p);
            }
        }
        let home = std::env::var_os("HOME")?;
        let p = Path::new(&home).join(".local/skhepdata").join(filename);
        p.exists().then_some(p)
    }

    #[test]
    fn reads_real_cms_open_data_nanoaod_when_available() {
        let Some(path) = testdata_file("nanoAOD_2015_CMS_Open_Data_ttbar.root") else {
            return;
        };
        let rf = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
        let tree = rf.tree("Events").unwrap();
        let n = tree.entries.min(200);
        assert!(n > 0);

        let run = flat_u32(&rf.read_range(tree.branch("run").unwrap(), 0, n).unwrap()).unwrap();
        let lumi = flat_u32(
            &rf.read_range(tree.branch("luminosityBlock").unwrap(), 0, n)
                .unwrap(),
        )
        .unwrap();
        let met_pt =
            flat_f32(&rf.read_range(tree.branch("MET_pt").unwrap(), 0, n).unwrap()).unwrap();
        assert_eq!(run.len(), n as usize);
        assert_eq!(lumi.len(), n as usize);
        assert_eq!(met_pt.len(), n as usize);
        assert!(met_pt.iter().all(|&v| v.is_finite() && v >= 0.0));

        let jet_pt =
            jagged_f32(&rf.read_range(tree.branch("Jet_pt").unwrap(), 0, n).unwrap()).unwrap();
        assert_eq!(jet_pt.events(), n as usize);
        assert!(!jet_pt.is_empty());
        assert!(jet_pt.values.iter().all(|&v| v.is_finite() && v > 0.0));

        let muon_pt = jagged_f32(
            &rf.read_range(tree.branch("Muon_pt").unwrap(), 0, n)
                .unwrap(),
        )
        .unwrap();
        let muon_charge = jagged_i32(
            &rf.read_range(tree.branch("Muon_charge").unwrap(), 0, n)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(muon_pt.offsets, muon_charge.offsets);
        assert!(muon_charge.values.iter().all(|&q| q == 1 || q == -1));

        // Verify nJet flat counter matches Jet_pt jagged counts.
        let n_jet = flat_u32(&rf.read_range(tree.branch("nJet").unwrap(), 0, n).unwrap()).unwrap();
        let expected_offsets = crate::counts_to_offsets(&n_jet);
        assert_eq!(jet_pt.offsets, expected_offsets);
    }

    #[test]
    fn decodes_rntuple_flat_and_jagged_columns_via_into_values() {
        use hep_root::rntuple::{
            EntryValue, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
        };
        use std::io::Cursor;

        let schema = RNTupleSchema::new()
            .field("pass", FieldSpec::Bool)
            .field("run", FieldSpec::U32)
            .field("genWeight", FieldSpec::F64)
            .field("Jet_pt", FieldSpec::rvec(FieldSpec::F32))
            .field("Jet_partonFlavour", FieldSpec::vector(FieldSpec::I32));

        let mut writer = RNTupleFileWriter::new(
            Cursor::new(Vec::new()),
            "rntuple_test.root",
            "Events",
            schema,
            RNTupleWriteOptions::default(),
        )
        .unwrap();

        writer
            .fill(&[
                EntryValue::Bool(true),
                EntryValue::U32(273158),
                EntryValue::F64(1.5),
                EntryValue::List(vec![EntryValue::F32(65.0), EntryValue::F32(35.0)]),
                EntryValue::List(vec![EntryValue::I32(5), EntryValue::I32(21)]),
            ])
            .unwrap();
        writer
            .fill(&[
                EntryValue::Bool(false),
                EntryValue::U32(273158),
                EntryValue::F64(0.5),
                EntryValue::List(vec![]),
                EntryValue::List(vec![]),
            ])
            .unwrap();
        writer
            .fill(&[
                EntryValue::Bool(true),
                EntryValue::U32(273302),
                EntryValue::F64(2.0),
                EntryValue::List(vec![EntryValue::F32(120.5)]),
                EntryValue::List(vec![EntryValue::I32(-5)]),
            ])
            .unwrap();

        let bytes = writer.finish().unwrap().into_inner();
        let rf = RootFile::open(MemorySource(bytes)).unwrap();
        let nt = rf.rntuple_at("Events").unwrap();
        assert_eq!(nt.entries, 3);

        let pass = flat_bool(
            &rf.read_field(&nt, "pass", 0, 3)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();
        let run = flat_u32(
            &rf.read_field(&nt, "run", 0, 3)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();
        let gen_w = flat_f64(
            &rf.read_field(&nt, "genWeight", 0, 3)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();
        let jet_pt_vals = rf
            .read_field(&nt, "Jet_pt", 0, 3)
            .unwrap()
            .into_values()
            .unwrap();
        let jet_pt = jagged_f32(&jet_pt_vals).unwrap();
        let jet_flav = jagged_i32(
            &rf.read_field(&nt, "Jet_partonFlavour", 0, 3)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();

        assert_eq!(pass, vec![true, false, true]);
        assert_eq!(run, vec![273158, 273158, 273302]);
        assert_eq!(gen_w, vec![1.5, 0.5, 2.0]);
        assert_eq!(offsets(&jet_pt_vals).unwrap(), vec![0, 2, 2, 3]);
        assert_eq!(
            jet_pt,
            Jagged {
                offsets: vec![0, 2, 2, 3],
                values: vec![65.0, 35.0, 120.5],
            }
        );
        assert_eq!(
            jet_flav,
            Jagged {
                offsets: vec![0, 2, 2, 3],
                values: vec![5, 21, -5],
            }
        );
    }

    #[cfg(feature = "hist")]
    #[test]
    fn rntuple_into_values_decode_and_fill_hep_hist() {
        use crate::hist::{fill_histogram_1d, fill_profile_1d};
        use crate::vectors::Particles;
        use hep_hist::{json, zip, Axis, Histogram, Storage, StorageType};
        use hep_root::rntuple::{
            EntryValue, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
        };
        use std::io::Cursor;

        // 1. Write a synthetic Format 1.0 ROOT::RNTuple with flat weights & jagged jet kinematics.
        let schema = RNTupleSchema::new()
            .field("genWeight", FieldSpec::F64)
            .field("Jet_pt", FieldSpec::rvec(FieldSpec::F32))
            .field("Jet_eta", FieldSpec::rvec(FieldSpec::F32))
            .field("Jet_phi", FieldSpec::rvec(FieldSpec::F32))
            .field("Jet_mass", FieldSpec::rvec(FieldSpec::F32));

        let mut writer = RNTupleFileWriter::new(
            Cursor::new(Vec::new()),
            "nano_rntuple.root",
            "Events",
            schema,
            RNTupleWriteOptions::default(),
        )
        .unwrap();

        type JetRow<'a> = (f64, &'a [(f32, f32, f32, f32)]);
        let rows: &[JetRow<'_>] = &[
            (1.5, &[(60.0, 0.5, 0.2, 8.0), (40.0, -0.5, -2.9, 5.0)]),
            (0.8, &[]),
            (
                2.0,
                &[
                    (80.0, 0.1, 1.0, 10.0),
                    (50.0, 0.4, -2.0, 7.0),
                    (30.0, -1.2, 0.0, 4.0),
                ],
            ),
            (1.2, &[(45.0, -0.8, 0.5, 6.0)]),
        ];
        for &(w, jets) in rows {
            writer
                .fill(&[
                    EntryValue::F64(w),
                    EntryValue::List(jets.iter().map(|j| EntryValue::F32(j.0)).collect()),
                    EntryValue::List(jets.iter().map(|j| EntryValue::F32(j.1)).collect()),
                    EntryValue::List(jets.iter().map(|j| EntryValue::F32(j.2)).collect()),
                    EntryValue::List(jets.iter().map(|j| EntryValue::F32(j.3)).collect()),
                ])
                .unwrap();
        }
        let bytes = writer.finish().unwrap().into_inner();

        // 2. Read RNTuple fields via `FieldData::into_values` and decode with `hep_columns::root`.
        let rf = RootFile::open(MemorySource(bytes)).unwrap();
        let nt = rf.rntuple_at("Events").unwrap();
        let n = nt.entries;
        let gen_w = flat_f64(
            &rf.read_field(&nt, "genWeight", 0, n)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();
        let pt = jagged_f32(
            &rf.read_field(&nt, "Jet_pt", 0, n)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();
        let eta = jagged_f32(
            &rf.read_field(&nt, "Jet_eta", 0, n)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();
        let phi = jagged_f32(
            &rf.read_field(&nt, "Jet_phi", 0, n)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();
        let mass = jagged_f32(
            &rf.read_field(&nt, "Jet_mass", 0, n)
                .unwrap()
                .into_values()
                .unwrap(),
        )
        .unwrap();

        // 3. Compute event HT and leading jet pt via `hep_columns::vectors::Particles`.
        let jets = Particles::new(
            &pt.offsets,
            &pt.values,
            &eta.values,
            &phi.values,
            Some(&mass.values),
        );
        let ht = jets.ht();
        assert_eq!(ht, vec![100.0, 0.0, 160.0, 45.0]);
        let dijet_m = jets.pair_masses();
        assert_eq!(dijet_m.events(), 4);
        assert_eq!(dijet_m.len(), 4); // C(2,2) + C(0,2) + C(3,2) + C(1,2)

        // 4. Fill both a weighted `hep_hist::Histogram` and a `WeightedMean` profile, and
        //    verify sparse JSON + Deflate/sparse ZIP round-trip with `eq_bits`.
        let mut h_ht = Histogram::new(
            vec![Axis::regular(4, 0.0, 200.0).with_metadata("name", "ht")],
            Storage::Empty(StorageType::Weighted),
        )
        .unwrap()
        .with_metadata("label", "RNTuple HT");
        fill_histogram_1d(&mut h_ht, &ht, Some(&gen_w)).unwrap();
        // Bins [0,50): evt1(0, w=0.8) + evt3(45, w=1.2) -> 2.0 (var 0.64 + 1.44 = 2.08)
        // Bin [50,100): 0; Bin [100,150): evt0(100, w=1.5); Bin [150,200): evt2(160, w=2.0)
        assert!((h_ht.values(false)[0] - 2.0).abs() < 1e-12);
        assert!((h_ht.variances(false).unwrap()[0] - 2.08).abs() < 1e-12);
        assert!((h_ht.values(false)[2] - 1.5).abs() < 1e-12);
        assert!((h_ht.values(false)[3] - 2.0).abs() < 1e-12);

        // Profile average jet mass vs jet pt across all jets in the RNTuple.
        let jet_event_w = crate::lists::broadcast_event(&pt.offsets, &gen_w);
        let mut p_mass = Histogram::zeros(
            vec![Axis::regular(2, 0.0, 100.0).without_flow()],
            StorageType::WeightedMean,
        )
        .unwrap();
        fill_profile_1d(
            &mut p_mass,
            &pt.values,
            &mass.values,
            Some(&jet_event_w.values),
        )
        .unwrap();
        // Bin [0, 50): (40, m=5, w=1.5), (30, m=4, w=2.0), (45, m=6, w=1.2)
        // Bin [50, 100): (60, m=8, w=1.5), (80, m=10, w=2.0), (50, m=7, w=2.0)
        let expected_m0 = (5.0 * 1.5 + 4.0 * 2.0 + 6.0 * 1.2) / (1.5 + 2.0 + 1.2);
        let expected_m1 = (8.0 * 1.5 + 10.0 * 2.0 + 7.0 * 2.0) / (1.5 + 2.0 + 2.0);
        assert!((p_mass.values(true)[0] - expected_m0).abs() < 1e-12);
        assert!((p_mass.values(true)[1] - expected_m1).abs() < 1e-12);

        let sparse_json = json::to_string_sparse(&h_ht).unwrap();
        assert!(json::from_str(&sparse_json).unwrap().eq_bits(&h_ht));
        let opts = zip::WriteOptions::new()
            .with_compression(zip::Compression::Deflated)
            .with_sparse(true);
        let zip_bytes = zip::write_with(
            Cursor::new(Vec::new()),
            [("ht", &h_ht), ("jet_mass_vs_pt", &p_mass)],
            &opts,
        )
        .unwrap()
        .into_inner();
        let restored = zip::read(Cursor::new(zip_bytes)).unwrap();
        assert!(restored["ht"].eq_bits(&h_ht));
        assert!(restored["jet_mass_vs_pt"].eq_bits(&p_mass));
    }
}
