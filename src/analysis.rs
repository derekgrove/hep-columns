//! Event-level HEP analysis bookkeeping: bit-packed cutflows, event weights, and luminosity masks.
//!
//! All types in this module have zero external dependencies (with optional `serde` support when
//! the `serde` feature is enabled) and reproduce the semantics of `coffea.analysis_tools` and
//! CMS Golden JSON luminosity masks.

use std::collections::BTreeMap;

/// Summary statistics for a single step in a cutflow or N-1 table.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CutflowStep {
    /// Name of the selection cut (or `"all"` for the initial uncut step of a cutflow).
    pub name: String,
    /// Unweighted number of passing events.
    pub count: usize,
    /// Sum of event weights for passing events (equals `count as f64` when unweighted).
    pub sum_weights: f64,
    /// Sum of squared event weights for passing events (equals `count as f64` when unweighted).
    pub sum_weights_sq: f64,
}

/// Bit-packed boolean event selection container supporting arbitrarily many named cuts.
///
/// Each 64 cuts share one `u64` word per event, storing masks in contiguous banks of length
/// `n_events`. Reproduces `coffea.analysis_tools.PackedSelection` without limiting analyses
/// to 64 cuts.
///
/// ```
/// use hep_columns::analysis::PackedSelection;
///
/// let mut sel = PackedSelection::new(4);
/// sel.add("trigger", &[true, true, false, true]);
/// sel.add("pt", &[true, false, true, true]);
///
/// assert_eq!(sel.all(&["trigger", "pt"]), vec![true, false, false, true]);
/// assert_eq!(sel.any(&["trigger", "pt"]), vec![true, true, true, true]);
/// assert_eq!(sel.all_false(&["trigger", "pt"]), vec![false, false, false, false]);
/// assert_eq!(sel.require(&[("trigger", true), ("pt", false)]), vec![false, true, false, false]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PackedSelection {
    n_events: usize,
    names: Vec<String>,
    name_to_idx: BTreeMap<String, usize>,
    banks: Vec<Vec<u64>>,
}

impl PackedSelection {
    /// Creates an empty selection container for `n_events` events.
    pub fn new(n_events: usize) -> Self {
        Self {
            n_events,
            names: Vec::new(),
            name_to_idx: BTreeMap::new(),
            banks: Vec::new(),
        }
    }

    /// Returns the number of events tracked by this selection.
    pub fn n_events(&self) -> usize {
        self.n_events
    }

    /// Returns the registered cut names in insertion order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Adds a named boolean event mask to the selection.
    ///
    /// # Panics
    ///
    /// Panics if `mask.len() != self.n_events()` or if `name` has already been added.
    pub fn add(&mut self, name: impl Into<String>, mask: &[bool]) {
        assert_eq!(
            mask.len(),
            self.n_events,
            "PackedSelection::add: mask length {} does not match n_events {}",
            mask.len(),
            self.n_events
        );
        let name = name.into();
        assert!(
            !self.name_to_idx.contains_key(&name),
            "PackedSelection::add: duplicate selection name {name:?}"
        );

        let idx = self.names.len();
        let bank_idx = idx / 64;
        let bit = 1u64 << (idx % 64);
        if bank_idx == self.banks.len() {
            self.banks.push(vec![0u64; self.n_events]);
        }
        let bank = &mut self.banks[bank_idx];
        for (word, &passed) in bank.iter_mut().zip(mask.iter()) {
            if passed {
                *word |= bit;
            }
        }
        self.name_to_idx.insert(name.clone(), idx);
        self.names.push(name);
    }

    /// Resolves a registered selection name to its bit index.
    fn lookup(&self, name: &str) -> usize {
        *self
            .name_to_idx
            .get(name)
            .unwrap_or_else(|| panic!("PackedSelection: unknown selection name {name:?}"))
    }

    /// Builds non-zero `(bank_idx, bitmask)` pairs for a list of cut names.
    fn bank_masks(&self, names: &[&str]) -> Vec<(usize, u64)> {
        let mut masks = vec![0u64; self.banks.len()];
        for &name in names {
            let idx = self.lookup(name);
            masks[idx / 64] |= 1u64 << (idx % 64);
        }
        masks
            .into_iter()
            .enumerate()
            .filter(|&(_, m)| m != 0)
            .collect()
    }

    /// Returns a mask of events passing **all** named cuts (logical AND).
    ///
    /// An empty `names` slice vacuously accepts all events (`vec![true; self.n_events()]`).
    ///
    /// # Panics
    ///
    /// Panics if any name in `names` was not previously added.
    pub fn all(&self, names: &[&str]) -> Vec<bool> {
        let active = self.bank_masks(names);
        let Some(&(first_bank, first_mask)) = active.first() else {
            return vec![true; self.n_events];
        };
        let mut out: Vec<bool> = self.banks[first_bank]
            .iter()
            .map(|&w| (w & first_mask) == first_mask)
            .collect();
        for &(bank_idx, mask) in &active[1..] {
            for (o, &w) in out.iter_mut().zip(&self.banks[bank_idx]) {
                *o &= (w & mask) == mask;
            }
        }
        out
    }

    /// Returns a mask of events passing **at least one** named cut (logical OR).
    ///
    /// An empty `names` slice rejects all events (`vec![false; self.n_events()]`).
    ///
    /// # Panics
    ///
    /// Panics if any name in `names` was not previously added.
    pub fn any(&self, names: &[&str]) -> Vec<bool> {
        let active = self.bank_masks(names);
        let Some(&(first_bank, first_mask)) = active.first() else {
            return vec![false; self.n_events];
        };
        let mut out: Vec<bool> = self.banks[first_bank]
            .iter()
            .map(|&w| (w & first_mask) != 0)
            .collect();
        for &(bank_idx, mask) in &active[1..] {
            for (o, &w) in out.iter_mut().zip(&self.banks[bank_idx]) {
                *o |= (w & mask) != 0;
            }
        }
        out
    }

    /// Returns a mask of events failing **all** named cuts (logical NOR).
    ///
    /// An empty `names` slice vacuously accepts all events (`vec![true; self.n_events()]`).
    ///
    /// # Panics
    ///
    /// Panics if any name in `names` was not previously added.
    pub fn all_false(&self, names: &[&str]) -> Vec<bool> {
        let active = self.bank_masks(names);
        let Some(&(first_bank, first_mask)) = active.first() else {
            return vec![true; self.n_events];
        };
        let mut out: Vec<bool> = self.banks[first_bank]
            .iter()
            .map(|&w| (w & first_mask) == 0)
            .collect();
        for &(bank_idx, mask) in &active[1..] {
            for (o, &w) in out.iter_mut().zip(&self.banks[bank_idx]) {
                *o &= (w & mask) == 0;
            }
        }
        out
    }

    /// Returns a mask of events matching each `(name, required)` boolean requirement.
    ///
    /// Reproduces `coffea.analysis_tools.PackedSelection.require`. An empty `reqs` slice
    /// vacuously accepts all events; contradictory requirements on the same cut name accept
    /// no events.
    ///
    /// # Panics
    ///
    /// Panics if any name in `reqs` was not previously added.
    pub fn require(&self, reqs: &[(&str, bool)]) -> Vec<bool> {
        let mut masks = vec![0u64; self.banks.len()];
        let mut expected = vec![0u64; self.banks.len()];
        let mut conflict = false;

        for &(name, required) in reqs {
            let idx = self.lookup(name);
            let bank_idx = idx / 64;
            let bit = 1u64 << (idx % 64);
            if (masks[bank_idx] & bit) != 0 && ((expected[bank_idx] & bit) != 0) != required {
                conflict = true;
            }
            masks[bank_idx] |= bit;
            if required {
                expected[bank_idx] |= bit;
            }
        }
        if conflict {
            return vec![false; self.n_events];
        }

        let active: Vec<(usize, u64, u64)> = masks
            .into_iter()
            .zip(expected)
            .enumerate()
            .filter_map(|(b, (m, e))| (m != 0).then_some((b, m, e)))
            .collect();
        let Some(&(first_bank, first_mask, first_exp)) = active.first() else {
            return vec![true; self.n_events];
        };
        let mut out: Vec<bool> = self.banks[first_bank]
            .iter()
            .map(|&w| (w & first_mask) == first_exp)
            .collect();
        for &(bank_idx, mask, exp) in &active[1..] {
            for (o, &w) in out.iter_mut().zip(&self.banks[bank_idx]) {
                *o &= (w & mask) == exp;
            }
        }
        out
    }

    /// Computes a cumulative sequential cutflow over `names`.
    ///
    /// The returned vector has length `names.len() + 1`:
    /// - Index `0` is the baseline `"all"` step covering all `n_events` before any cut.
    /// - Index `i + 1` is named `names[i]` and counts events passing `names[0..=i]`.
    ///
    /// When `weights` is `None`, every event has weight `1.0` so `sum_weights` and
    /// `sum_weights_sq` both equal `count as f64`.
    ///
    /// # Panics
    ///
    /// Panics if `weights` has a length different from `self.n_events()`, or if any name
    /// in `names` was not previously added.
    pub fn cutflow(&self, names: &[&str], weights: Option<&[f64]>) -> Vec<CutflowStep> {
        if let Some(w) = weights {
            assert_eq!(
                w.len(),
                self.n_events,
                "PackedSelection::cutflow: weights length {} does not match n_events {}",
                w.len(),
                self.n_events
            );
        }
        let resolved: Vec<(&str, usize, u64)> = names
            .iter()
            .map(|&name| {
                let idx = self.lookup(name);
                (name, idx / 64, 1u64 << (idx % 64))
            })
            .collect();

        let mut steps = Vec::with_capacity(names.len() + 1);
        steps.push(summarize_all("all", self.n_events, weights));

        let mut surviving: Vec<usize> = (0..self.n_events).collect();
        for (name, bank_idx, bit) in resolved {
            let bank = &self.banks[bank_idx];
            surviving.retain(|&ev| (bank[ev] & bit) != 0);
            steps.push(summarize_indices(name, &surviving, weights));
        }
        steps
    }

    /// Computes N-1 selection yields for `names`.
    ///
    /// The returned vector has length `names.len()`: entry `i` is named `names[i]` and
    /// summarizes events passing **all** cuts in `names` **except** `names[i]`.
    ///
    /// # Panics
    ///
    /// Panics if `weights` has a length different from `self.n_events()`, or if any name
    /// in `names` was not previously added.
    pub fn n_minus_one(&self, names: &[&str], weights: Option<&[f64]>) -> Vec<CutflowStep> {
        if let Some(w) = weights {
            assert_eq!(
                w.len(),
                self.n_events,
                "PackedSelection::n_minus_one: weights length {} does not match n_events {}",
                w.len(),
                self.n_events
            );
        }
        let indices: Vec<usize> = names.iter().map(|&name| self.lookup(name)).collect();

        let mut steps = Vec::with_capacity(names.len());
        let mut bank_masks = vec![0u64; self.banks.len()];
        let mut active: Vec<(usize, u64)> = Vec::new();

        for (i, &name) in names.iter().enumerate() {
            let omitted = indices[i];
            bank_masks.fill(0);
            for &idx in &indices {
                if idx != omitted {
                    bank_masks[idx / 64] |= 1u64 << (idx % 64);
                }
            }
            active.clear();
            for (b, &m) in bank_masks.iter().enumerate() {
                if m != 0 {
                    active.push((b, m));
                }
            }

            if active.is_empty() {
                steps.push(summarize_all(name, self.n_events, weights));
                continue;
            }

            let mut count = 0usize;
            let mut sum_weights = 0.0_f64;
            let mut sum_weights_sq = 0.0_f64;

            match weights {
                Some(ws) => {
                    for (ev, &w) in ws.iter().enumerate() {
                        if active.iter().all(|&(b, m)| (self.banks[b][ev] & m) == m) {
                            count += 1;
                            sum_weights += w;
                            sum_weights_sq += w * w;
                        }
                    }
                }
                None => {
                    for ev in 0..self.n_events {
                        if active.iter().all(|&(b, m)| (self.banks[b][ev] & m) == m) {
                            count += 1;
                        }
                    }
                    sum_weights = count as f64;
                    sum_weights_sq = count as f64;
                }
            }

            steps.push(CutflowStep {
                name: name.to_string(),
                count,
                sum_weights,
                sum_weights_sq,
            });
        }

        steps
    }
}

fn summarize_all(name: &str, n_events: usize, weights: Option<&[f64]>) -> CutflowStep {
    match weights {
        Some(ws) => {
            let mut sum_weights = 0.0_f64;
            let mut sum_weights_sq = 0.0_f64;
            for &w in ws {
                sum_weights += w;
                sum_weights_sq += w * w;
            }
            CutflowStep {
                name: name.to_string(),
                count: n_events,
                sum_weights,
                sum_weights_sq,
            }
        }
        None => CutflowStep {
            name: name.to_string(),
            count: n_events,
            sum_weights: n_events as f64,
            sum_weights_sq: n_events as f64,
        },
    }
}

fn summarize_indices(name: &str, indices: &[usize], weights: Option<&[f64]>) -> CutflowStep {
    let count = indices.len();
    match weights {
        Some(ws) => {
            let mut sum_weights = 0.0_f64;
            let mut sum_weights_sq = 0.0_f64;
            for &ev in indices {
                let w = ws[ev];
                sum_weights += w;
                sum_weights_sq += w * w;
            }
            CutflowStep {
                name: name.to_string(),
                count,
                sum_weights,
                sum_weights_sq,
            }
        }
        None => CutflowStep {
            name: name.to_string(),
            count,
            sum_weights: count as f64,
            sum_weights_sq: count as f64,
        },
    }
}

/// Summary statistics for an event-weight vector.
///
/// When `count == 0`, `sumw` and `sumw2` are `0.0`, `minw` is `f64::INFINITY`, and `maxw` is
/// `f64::NEG_INFINITY` (matching `coffea.analysis_tools.WeightStatistics`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WeightStats {
    /// Sum of event weights (`Σ w_i`).
    pub sumw: f64,
    /// Sum of squared event weights (`Σ w_i²`).
    pub sumw2: f64,
    /// Minimum event weight (`f64::INFINITY` when `count == 0`).
    pub minw: f64,
    /// Maximum event weight (`f64::NEG_INFINITY` when `count == 0`).
    pub maxw: f64,
    /// Number of events.
    pub count: usize,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct WeightEntry {
    name: String,
    nominal: Vec<f64>,
    up: Option<Vec<f64>>,
    down: Option<Vec<f64>>,
}

/// Multiplicative event-weight and systematic-variation tracker.
///
/// Reproduces `coffea.analysis_tools.Weights`, storing each individual weight factor so
/// partial weights and systematic variations remain exact even when a nominal factor is `0.0`.
///
/// ```
/// use hep_columns::analysis::Weights;
///
/// let mut w = Weights::new(3);
/// w.add_nominal("gen", &[1.0, 2.0, -1.0]);
/// w.add("pu", &[0.9, 1.1, 1.0], &[1.0, 1.2, 1.05], &[0.8, 1.0, 0.95]);
///
/// assert_eq!(w.variations(), vec!["puUp", "puDown"]);
/// assert_eq!(w.weight(None), vec![0.9, 2.2, -1.0]);
/// assert_eq!(w.weight(Some("puUp")), vec![1.0, 2.4, -1.05]);
/// assert_eq!(w.partial_weight(&["gen"], &[]), vec![1.0, 2.0, -1.0]);
/// ```
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Weights {
    n_events: usize,
    entries: Vec<WeightEntry>,
    name_to_idx: BTreeMap<String, usize>,
    modifier_to_entry: BTreeMap<String, (usize, bool)>,
}

impl Weights {
    /// Creates a weight container for `n_events` events with initial unit weight (`1.0`).
    pub fn new(n_events: usize) -> Self {
        Self {
            n_events,
            entries: Vec::new(),
            name_to_idx: BTreeMap::new(),
            modifier_to_entry: BTreeMap::new(),
        }
    }

    /// Returns the number of events tracked by this container.
    pub fn n_events(&self) -> usize {
        self.n_events
    }

    /// Adds a nominal-only weight factor with no systematic variations.
    ///
    /// # Panics
    ///
    /// Panics if `weight.len() != self.n_events()` or if `name` was already added.
    pub fn add_nominal(&mut self, name: impl Into<String>, weight: &[f64]) {
        assert_eq!(
            weight.len(),
            self.n_events,
            "Weights::add_nominal: weight length {} does not match n_events {}",
            weight.len(),
            self.n_events
        );
        let name = name.into();
        assert!(
            !self.name_to_idx.contains_key(&name),
            "Weights::add_nominal: duplicate weight name {name:?}"
        );
        let idx = self.entries.len();
        self.name_to_idx.insert(name.clone(), idx);
        self.entries.push(WeightEntry {
            name,
            nominal: weight.to_vec(),
            up: None,
            down: None,
        });
    }

    /// Adds a weight factor together with absolute `weight_up` and `weight_down` variations.
    ///
    /// Registers modifiers `"{name}Up"` and `"{name}Down"`. When evaluating a modifier, that
    /// factor's nominal values are replaced directly by `weight_up` or `weight_down` (without
    /// dividing by `weight`), avoiding `0/0` `NaN`s when a nominal weight is zero.
    ///
    /// # Panics
    ///
    /// Panics if any slice length differs from `self.n_events()`, or if `name` or either
    /// modifier name is already registered.
    pub fn add(
        &mut self,
        name: impl Into<String>,
        weight: &[f64],
        weight_up: &[f64],
        weight_down: &[f64],
    ) {
        assert_eq!(
            weight.len(),
            self.n_events,
            "Weights::add: weight length {} does not match n_events {}",
            weight.len(),
            self.n_events
        );
        assert_eq!(
            weight_up.len(),
            self.n_events,
            "Weights::add: weight_up length {} does not match n_events {}",
            weight_up.len(),
            self.n_events
        );
        assert_eq!(
            weight_down.len(),
            self.n_events,
            "Weights::add: weight_down length {} does not match n_events {}",
            weight_down.len(),
            self.n_events
        );
        let name = name.into();
        let up_name = format!("{name}Up");
        let down_name = format!("{name}Down");
        assert!(
            !self.name_to_idx.contains_key(&name),
            "Weights::add: duplicate weight name {name:?}"
        );
        assert!(
            !self.modifier_to_entry.contains_key(&up_name)
                && !self.modifier_to_entry.contains_key(&down_name),
            "Weights::add: duplicate modifier name for {name:?}"
        );

        let idx = self.entries.len();
        self.name_to_idx.insert(name.clone(), idx);
        self.modifier_to_entry.insert(up_name, (idx, true));
        self.modifier_to_entry.insert(down_name, (idx, false));
        self.entries.push(WeightEntry {
            name,
            nominal: weight.to_vec(),
            up: Some(weight_up.to_vec()),
            down: Some(weight_down.to_vec()),
        });
    }

    /// Adds a weight factor together with relative multiplicative shifts (`shift=True` in Coffea).
    ///
    /// Registers modifiers `"{name}Up"` (using `weight * shift_up`) and `"{name}Down"`
    /// (using `weight * shift_down`).
    ///
    /// # Panics
    ///
    /// Panics if any slice length differs from `self.n_events()`, or if `name` or either
    /// modifier name is already registered.
    pub fn add_shift(
        &mut self,
        name: impl Into<String>,
        weight: &[f64],
        shift_up: &[f64],
        shift_down: &[f64],
    ) {
        assert_eq!(
            weight.len(),
            self.n_events,
            "Weights::add_shift: weight length {} does not match n_events {}",
            weight.len(),
            self.n_events
        );
        assert_eq!(
            shift_up.len(),
            self.n_events,
            "Weights::add_shift: shift_up length {} does not match n_events {}",
            shift_up.len(),
            self.n_events
        );
        assert_eq!(
            shift_down.len(),
            self.n_events,
            "Weights::add_shift: shift_down length {} does not match n_events {}",
            shift_down.len(),
            self.n_events
        );
        let up: Vec<f64> = weight
            .iter()
            .zip(shift_up.iter())
            .map(|(&w, &s)| w * s)
            .collect();
        let down: Vec<f64> = weight
            .iter()
            .zip(shift_down.iter())
            .map(|(&w, &s)| w * s)
            .collect();
        self.add(name, weight, &up, &down);
    }

    /// Returns all registered systematic modifier names (`"{name}Up"`, `"{name}Down"`) in
    /// insertion order.
    pub fn variations(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.modifier_to_entry.len());
        for entry in &self.entries {
            if entry.up.is_some() {
                out.push(format!("{}Up", entry.name));
                out.push(format!("{}Down", entry.name));
            }
        }
        out
    }

    /// Returns the total event weight vector, optionally applying a single systematic `modifier`.
    ///
    /// Pass `None` for the nominal weight, or `Some("{name}Up")` / `Some("{name}Down")` for a
    /// registered variation.
    ///
    /// # Panics
    ///
    /// Panics if `modifier` is `Some(name)` and `name` is not a registered variation.
    pub fn weight(&self, modifier: Option<&str>) -> Vec<f64> {
        let target = modifier.map(|m| {
            *self
                .modifier_to_entry
                .get(m)
                .unwrap_or_else(|| panic!("Weights::weight: unknown variation modifier {m:?}"))
        });
        let mut out = vec![1.0_f64; self.n_events];
        for (idx, entry) in self.entries.iter().enumerate() {
            let factor: &[f64] = match target {
                Some((target_idx, true)) if idx == target_idx => {
                    entry.up.as_deref().expect("registered up modifier")
                }
                Some((target_idx, false)) if idx == target_idx => {
                    entry.down.as_deref().expect("registered down modifier")
                }
                _ => &entry.nominal,
            };
            for (o, &f) in out.iter_mut().zip(factor.iter()) {
                *o *= f;
            }
        }
        out
    }

    /// Returns the product of a subset of nominal weight factors.
    ///
    /// - If `include` is non-empty (and `exclude` is empty), multiplies only the listed factors.
    /// - If `exclude` is non-empty (and `include` is empty), multiplies all factors except those
    ///   listed.
    /// - If both slices are empty, returns the full nominal weight (same as `self.weight(None)`).
    ///
    /// Factors are always multiplied in their original insertion order, at most once each.
    ///
    /// # Panics
    ///
    /// Panics if both `include` and `exclude` are non-empty, or if any listed name was not
    /// previously added.
    pub fn partial_weight(&self, include: &[&str], exclude: &[&str]) -> Vec<f64> {
        assert!(
            include.is_empty() || exclude.is_empty(),
            "Weights::partial_weight: cannot specify both include and exclude"
        );
        if include.is_empty() && exclude.is_empty() {
            return self.weight(None);
        }

        let mut out = vec![1.0_f64; self.n_events];
        if !include.is_empty() {
            let mut keep = vec![false; self.entries.len()];
            for &name in include {
                let &idx = self.name_to_idx.get(name).unwrap_or_else(|| {
                    panic!("Weights::partial_weight: unknown weight name {name:?}")
                });
                keep[idx] = true;
            }
            for (idx, entry) in self.entries.iter().enumerate() {
                if keep[idx] {
                    for (o, &f) in out.iter_mut().zip(entry.nominal.iter()) {
                        *o *= f;
                    }
                }
            }
        } else {
            let mut drop = vec![false; self.entries.len()];
            for &name in exclude {
                let &idx = self.name_to_idx.get(name).unwrap_or_else(|| {
                    panic!("Weights::partial_weight: unknown weight name {name:?}")
                });
                drop[idx] = true;
            }
            for (idx, entry) in self.entries.iter().enumerate() {
                if !drop[idx] {
                    for (o, &f) in out.iter_mut().zip(entry.nominal.iter()) {
                        *o *= f;
                    }
                }
            }
        }
        out
    }

    /// Computes summary statistics ([`WeightStats`]) for the nominal or varied weight vector.
    ///
    /// # Panics
    ///
    /// Panics if `modifier` is `Some(name)` and `name` is not a registered variation.
    pub fn stats(&self, modifier: Option<&str>) -> WeightStats {
        let w = self.weight(modifier);
        let mut sumw = 0.0_f64;
        let mut sumw2 = 0.0_f64;
        let mut minw = f64::INFINITY;
        let mut maxw = f64::NEG_INFINITY;
        for &val in &w {
            sumw += val;
            sumw2 += val * val;
            if val.is_nan() || val < minw {
                minw = val;
            }
            if val.is_nan() || val > maxw {
                maxw = val;
            }
        }
        WeightStats {
            sumw,
            sumw2,
            minw,
            maxw,
            count: w.len(),
        }
    }
}

/// Golden JSON certified `(run, luminosityBlock)` interval filter.
///
/// Constructed from pre-parsed inclusive `(run, start_lumi, end_lumi)` triples so JSON parsing
/// remains outside this zero-dependency crate. Overlapping and adjacent intervals for the same
/// run are sorted and merged during construction for O(log N) binary-search queries.
///
/// ```
/// use hep_columns::analysis::LumiMask;
///
/// let lumi = LumiMask::from_ranges(&[
///     (273158, 1, 100),
///     (273158, 101, 200),
///     (273158, 300, 350),
///     (273302, 10, 20),
/// ]);
///
/// assert!(lumi.contains(273158, 150));
/// assert!(!lumi.contains(273158, 250));
/// assert_eq!(
///     lumi.mask(&[273158, 273158, 273302], &[100, 250, 15]),
///     vec![true, false, true]
/// );
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LumiMask {
    runs: Vec<(u32, Vec<(u32, u32)>)>,
}

impl LumiMask {
    /// Builds a [`LumiMask`] from inclusive `(run, start, end)` luminosity-block intervals.
    ///
    /// Intervals with `start > end` are ignored. Overlapping and immediately adjacent intervals
    /// (e.g. `[1, 10]` and `[11, 20]`) within the same run are merged.
    pub fn from_ranges(ranges: &[(u32, u32, u32)]) -> Self {
        let mut by_run: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        for &(run, start, end) in ranges {
            if start <= end {
                by_run.entry(run).or_default().push((start, end));
            }
        }
        let mut runs = Vec::with_capacity(by_run.len());
        for (run, mut intervals) in by_run {
            intervals.sort_unstable();
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
            for (start, end) in intervals {
                if let Some(last) = merged.last_mut() {
                    if start <= last.1.saturating_add(1) {
                        if end > last.1 {
                            last.1 = end;
                        }
                        continue;
                    }
                }
                merged.push((start, end));
            }
            runs.push((run, merged));
        }
        Self { runs }
    }

    /// Returns `true` if `(run, lumi)` lies within any certified interval.
    pub fn contains(&self, run: u32, lumi: u32) -> bool {
        let Ok(run_idx) = self.runs.binary_search_by_key(&run, |&(r, _)| r) else {
            return false;
        };
        let intervals = &self.runs[run_idx].1;
        let pos = intervals.partition_point(|&(start, _)| start <= lumi);
        pos > 0 && lumi <= intervals[pos - 1].1
    }

    /// Evaluates [`Self::contains`] elementwise across parallel `runs` and `lumis` columns.
    ///
    /// # Panics
    ///
    /// Panics if `runs.len() != lumis.len()`.
    pub fn mask(&self, runs: &[u32], lumis: &[u32]) -> Vec<bool> {
        assert_eq!(
            runs.len(),
            lumis.len(),
            "LumiMask::mask: runs length {} does not match lumis length {}",
            runs.len(),
            lumis.len()
        );
        runs.iter()
            .zip(lumis.iter())
            .map(|(&r, &l)| self.contains(r, l))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_selection_basic_and_multi_bank() {
        // Test > 128 cuts spanning 3 u64 banks.
        let n_events = 5;
        let mut sel = PackedSelection::new(n_events);
        assert_eq!(sel.n_events(), n_events);
        assert!(sel.names().is_empty());

        for i in 0..135 {
            let mask: Vec<bool> = (0..n_events).map(|ev| (ev + i) % 2 == 0).collect();
            sel.add(format!("cut_{i}"), &mask);
        }
        assert_eq!(sel.names().len(), 135);
        assert_eq!(sel.banks.len(), 3);
        assert_eq!(sel.names()[0], "cut_0");
        assert_eq!(sel.names()[134], "cut_134");

        // cut_0 (bank 0, bit 0): [T, F, T, F, T]
        // cut_64 (bank 1, bit 0): [T, F, T, F, T]
        // cut_128 (bank 2, bit 0): [T, F, T, F, T]
        // cut_65 (bank 1, bit 1): [F, T, F, T, F]
        assert_eq!(
            sel.all(&["cut_0", "cut_64", "cut_128"]),
            vec![true, false, true, false, true]
        );
        assert_eq!(sel.all(&["cut_0", "cut_65"]), vec![false; n_events]);
        assert_eq!(sel.any(&["cut_0", "cut_65"]), vec![true; n_events]);
        assert_eq!(
            sel.all_false(&["cut_0", "cut_64", "cut_128"]),
            vec![false, true, false, true, false]
        );
        assert_eq!(
            sel.require(&[("cut_0", true), ("cut_65", false), ("cut_128", true)]),
            vec![true, false, true, false, true]
        );
        // Contradictory requirements reject all events.
        assert_eq!(
            sel.require(&[("cut_0", true), ("cut_0", false)]),
            vec![false; n_events]
        );
        // Empty queries.
        assert_eq!(sel.all(&[]), vec![true; n_events]);
        assert_eq!(sel.any(&[]), vec![false; n_events]);
        assert_eq!(sel.all_false(&[]), vec![true; n_events]);
        assert_eq!(sel.require(&[]), vec![true; n_events]);
    }

    #[test]
    fn packed_selection_cutflow_and_n_minus_one() {
        let mut sel = PackedSelection::new(5);
        sel.add("trig", &[true, true, true, false, true]);
        sel.add("pt", &[true, true, false, true, true]);
        sel.add("iso", &[true, false, true, true, true]);
        let weights = [1.0, 2.0, 0.5, 3.0, -0.5];

        // Unweighted cutflow
        let cf = sel.cutflow(&["trig", "pt", "iso"], None);
        assert_eq!(cf.len(), 4);
        assert_eq!(
            cf[0],
            CutflowStep {
                name: "all".into(),
                count: 5,
                sum_weights: 5.0,
                sum_weights_sq: 5.0
            }
        );
        assert_eq!(cf[1].name, "trig");
        assert_eq!(cf[1].count, 4);
        assert_eq!(cf[2].name, "pt");
        assert_eq!(cf[2].count, 3); // ev 0, 1, 4
        assert_eq!(cf[3].name, "iso");
        assert_eq!(cf[3].count, 2); // ev 0, 4

        // Weighted cutflow
        let wcf = sel.cutflow(&["trig", "pt", "iso"], Some(&weights));
        assert_eq!(wcf[0].count, 5);
        assert!((wcf[0].sum_weights - 6.0).abs() < 1e-12);
        assert!((wcf[0].sum_weights_sq - 14.5).abs() < 1e-12);
        // After trig: ev 0(1.0), 1(2.0), 2(0.5), 4(-0.5) => sum=3.0, sum2=5.5
        assert_eq!(wcf[1].count, 4);
        assert!((wcf[1].sum_weights - 3.0).abs() < 1e-12);
        assert!((wcf[1].sum_weights_sq - 5.5).abs() < 1e-12);
        // After pt: ev 0(1.0), 1(2.0), 4(-0.5) => sum=2.5, sum2=5.25
        assert_eq!(wcf[2].count, 3);
        assert!((wcf[2].sum_weights - 2.5).abs() < 1e-12);
        assert!((wcf[2].sum_weights_sq - 5.25).abs() < 1e-12);
        // After iso: ev 0(1.0), 4(-0.5) => sum=0.5, sum2=1.25
        assert_eq!(wcf[3].count, 2);
        assert!((wcf[3].sum_weights - 0.5).abs() < 1e-12);
        assert!((wcf[3].sum_weights_sq - 1.25).abs() < 1e-12);

        // N-1 table
        // Omit trig => pt & iso: ev 0(1.0), 3(3.0), 4(-0.5) => count 3, sum 3.5, sum2 10.25
        // Omit pt   => trig & iso: ev 0(1.0), 2(0.5), 4(-0.5) => count 3, sum 1.0, sum2 1.5
        // Omit iso  => trig & pt: ev 0(1.0), 1(2.0), 4(-0.5) => count 3, sum 2.5, sum2 5.25
        let n1 = sel.n_minus_one(&["trig", "pt", "iso"], Some(&weights));
        assert_eq!(n1.len(), 3);
        assert_eq!(n1[0].name, "trig");
        assert_eq!(n1[0].count, 3);
        assert!((n1[0].sum_weights - 3.5).abs() < 1e-12);
        assert!((n1[0].sum_weights_sq - 10.25).abs() < 1e-12);
        assert_eq!(n1[1].name, "pt");
        assert_eq!(n1[1].count, 3);
        assert!((n1[1].sum_weights - 1.0).abs() < 1e-12);
        assert!((n1[1].sum_weights_sq - 1.5).abs() < 1e-12);
        assert_eq!(n1[2].name, "iso");
        assert_eq!(n1[2].count, 3);
        assert!((n1[2].sum_weights - 2.5).abs() < 1e-12);
        assert!((n1[2].sum_weights_sq - 5.25).abs() < 1e-12);

        // Single-cut N-1 omits the only cut => all events pass.
        let n1_single = sel.n_minus_one(&["trig"], None);
        assert_eq!(n1_single.len(), 1);
        assert_eq!(n1_single[0].count, 5);
        assert!(sel.n_minus_one(&[], None).is_empty());
    }

    #[test]
    #[should_panic(expected = "duplicate selection name")]
    fn packed_selection_rejects_duplicate_name() {
        let mut sel = PackedSelection::new(2);
        sel.add("a", &[true, false]);
        sel.add("a", &[false, true]);
    }

    #[test]
    #[should_panic(expected = "mask length")]
    fn packed_selection_rejects_length_mismatch() {
        let mut sel = PackedSelection::new(3);
        sel.add("a", &[true, false]);
    }

    #[test]
    #[should_panic(expected = "unknown selection name")]
    fn packed_selection_rejects_unknown_name() {
        let sel = PackedSelection::new(2);
        let _ = sel.all(&["missing"]);
    }

    #[test]
    fn weights_nominal_variations_shift_partial_and_stats() {
        let mut w = Weights::new(3);
        assert_eq!(w.n_events(), 3);
        assert_eq!(w.weight(None), vec![1.0, 1.0, 1.0]);
        assert!(w.variations().is_empty());

        w.add_nominal("gen", &[1.0, -2.0, 3.0]);
        // Include a zero nominal weight to ensure zero-safe substitution (no 0/0 NaN).
        w.add("pu", &[0.0, 1.5, 2.0], &[0.5, 1.8, 2.2], &[0.0, 1.2, 1.8]);
        w.add_shift(
            "btag",
            &[2.0, 1.0, 0.5],
            &[1.1, 1.05, 1.2],
            &[0.9, 0.95, 0.8],
        );

        assert_eq!(w.variations(), vec!["puUp", "puDown", "btagUp", "btagDown"]);

        let nom = w.weight(None);
        assert!((nom[0] - 0.0).abs() < 1e-12);
        assert!((nom[1] - (-3.0)).abs() < 1e-12);
        assert!((nom[2] - 3.0).abs() < 1e-12);

        // puUp replaces nominal 0.0 cleanly: 1.0 * 0.5 * 2.0 = 1.0
        let pu_up = w.weight(Some("puUp"));
        assert!((pu_up[0] - 1.0).abs() < 1e-12);
        assert!((pu_up[1] - (-3.6)).abs() < 1e-12);
        assert!((pu_up[2] - 3.3).abs() < 1e-12);

        // btagDown multiplies btag by shift_down: [0.0, -2*1.5*0.95, 3*2*(0.5*0.8)]
        let btag_down = w.weight(Some("btagDown"));
        assert!((btag_down[0] - 0.0).abs() < 1e-12);
        assert!((btag_down[1] - (-2.85)).abs() < 1e-12);
        assert!((btag_down[2] - 2.4).abs() < 1e-12);

        // Partial weights
        assert_eq!(
            w.partial_weight(&["gen", "btag"], &[]),
            vec![2.0, -2.0, 1.5]
        );
        assert_eq!(w.partial_weight(&[], &["pu"]), vec![2.0, -2.0, 1.5]);
        assert_eq!(w.partial_weight(&[], &[]), nom);

        // Stats
        let st = w.stats(None);
        assert_eq!(st.count, 3);
        assert!((st.sumw - 0.0).abs() < 1e-12);
        assert!((st.sumw2 - 18.0).abs() < 1e-12);
        assert!((st.minw - (-3.0)).abs() < 1e-12);
        assert!((st.maxw - 3.0).abs() < 1e-12);

        // Empty weights stats
        let empty = Weights::new(0);
        let empty_stats = empty.stats(None);
        assert_eq!(empty_stats.count, 0);
        assert_eq!(empty_stats.sumw, 0.0);
        assert_eq!(empty_stats.sumw2, 0.0);
        assert_eq!(empty_stats.minw, f64::INFINITY);
        assert_eq!(empty_stats.maxw, f64::NEG_INFINITY);
    }

    #[test]
    #[should_panic(expected = "cannot specify both include and exclude")]
    fn weights_partial_rejects_both_include_and_exclude() {
        let mut w = Weights::new(2);
        w.add_nominal("a", &[1.0, 2.0]);
        let _ = w.partial_weight(&["a"], &["a"]);
    }

    #[test]
    #[should_panic(expected = "unknown variation modifier")]
    fn weights_rejects_unknown_modifier() {
        let w = Weights::new(2);
        let _ = w.weight(Some("missingUp"));
    }

    #[test]
    fn lumi_mask_merges_intervals_and_queries() {
        let mask = LumiMask::from_ranges(&[
            (300000, 10, 20),
            (300000, 15, 25), // overlapping
            (300000, 26, 30), // adjacent
            (300000, 50, 40), // inverted -> ignored
            (300000, 100, 100),
            (299999, 1, 5),
            (u32::MAX, u32::MAX - 1, u32::MAX),
        ]);
        // Run 300000 merged into [(10, 30), (100, 100)]
        assert!(!mask.contains(300000, 9));
        assert!(mask.contains(300000, 10));
        assert!(mask.contains(300000, 25));
        assert!(mask.contains(300000, 26));
        assert!(mask.contains(300000, 30));
        assert!(!mask.contains(300000, 31));
        assert!(!mask.contains(300000, 45));
        assert!(mask.contains(300000, 100));
        assert!(!mask.contains(300000, 101));
        assert!(mask.contains(299999, 1));
        assert!(mask.contains(299999, 5));
        assert!(!mask.contains(299999, 6));
        assert!(!mask.contains(123456, 1));
        assert!(mask.contains(u32::MAX, u32::MAX));

        assert_eq!(
            mask.mask(&[299999, 300000, 300000, 1], &[3, 22, 45, 1]),
            vec![true, true, false, false]
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn analysis_types_implement_serde() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
        assert_serde::<CutflowStep>();
        assert_serde::<PackedSelection>();
        assert_serde::<WeightStats>();
        assert_serde::<Weights>();
        assert_serde::<LumiMask>();
    }
}
