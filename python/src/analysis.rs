use std::collections::HashSet;

use hep_columns::analysis;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

use crate::convert::{check_same_len, FloatInput, IntInput, Slice1};

/// Bit-packed boolean event selection container supporting arbitrarily many named cuts.
#[pyclass(module = "hep_columns._hep_columns")]
pub struct PackedSelection {
    inner: analysis::PackedSelection,
    known: HashSet<String>,
}

impl PackedSelection {
    fn check_known(&self, names: &[String]) -> PyResult<()> {
        for name in names {
            if !self.known.contains(name) {
                return Err(PyKeyError::new_err(format!(
                    "PackedSelection: unknown selection name {name:?}"
                )));
            }
        }
        Ok(())
    }
}

#[pymethods]
impl PackedSelection {
    #[new]
    fn new(n_events: usize) -> Self {
        Self {
            inner: analysis::PackedSelection::new(n_events),
            known: HashSet::new(),
        }
    }

    #[getter]
    fn n_events(&self) -> usize {
        self.inner.n_events()
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names().to_vec()
    }

    fn add(&mut self, py: Python<'_>, name: String, mask: &Bound<'_, PyAny>) -> PyResult<()> {
        let m = Slice1::<bool>::extract(mask, "mask")?;
        if m.len() != self.inner.n_events() {
            return Err(PyValueError::new_err(format!(
                "PackedSelection.add: mask length ({}) does not match n_events ({})",
                m.len(),
                self.inner.n_events()
            )));
        }
        if self.known.contains(&name) {
            return Err(PyValueError::new_err(format!(
                "PackedSelection.add: duplicate selection name {name:?}"
            )));
        }
        let sl = m.as_slice();
        let inner = &mut self.inner;
        let name_clone = name.clone();
        py.detach(|| inner.add(name_clone, sl));
        self.known.insert(name);
        Ok(())
    }

    fn all<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        self.check_known(&names)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let inner = &self.inner;
        let out = py.detach(|| inner.all(&refs));
        Ok(out.into_pyarray(py))
    }

    fn any<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        self.check_known(&names)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let inner = &self.inner;
        let out = py.detach(|| inner.any(&refs));
        Ok(out.into_pyarray(py))
    }

    fn all_false<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        self.check_known(&names)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let inner = &self.inner;
        let out = py.detach(|| inner.all_false(&refs));
        Ok(out.into_pyarray(py))
    }

    fn require<'py>(
        &self,
        py: Python<'py>,
        reqs: Vec<(String, bool)>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        for (name, _) in &reqs {
            if !self.known.contains(name) {
                return Err(PyKeyError::new_err(format!(
                    "PackedSelection.require: unknown selection name {name:?}"
                )));
            }
        }
        let refs: Vec<(&str, bool)> = reqs.iter().map(|(s, b)| (s.as_str(), *b)).collect();
        let inner = &self.inner;
        let out = py.detach(|| inner.require(&refs));
        Ok(out.into_pyarray(py))
    }

    #[pyo3(signature = (names, weights = None))]
    fn cutflow(
        &self,
        py: Python<'_>,
        names: Vec<String>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(String, usize, f64, f64)>> {
        self.check_known(&names)?;
        let fw = weights
            .map(|w| FloatInput::extract(w, "weights"))
            .transpose()?;
        if let Some(ref w) = fw {
            if w.len() != self.inner.n_events() {
                return Err(PyValueError::new_err(format!(
                    "PackedSelection.cutflow: weights length ({}) does not match n_events ({})",
                    w.len(),
                    self.inner.n_events()
                )));
            }
        }
        let wc = fw.as_ref().map(FloatInput::to_f64_cow);
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let inner = &self.inner;
        let steps = py.detach(|| inner.cutflow(&refs, wc.as_deref()));
        Ok(steps
            .into_iter()
            .map(|s| (s.name, s.count, s.sum_weights, s.sum_weights_sq))
            .collect())
    }

    #[pyo3(signature = (names, weights = None))]
    fn n_minus_one(
        &self,
        py: Python<'_>,
        names: Vec<String>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(String, usize, f64, f64)>> {
        self.check_known(&names)?;
        let fw = weights
            .map(|w| FloatInput::extract(w, "weights"))
            .transpose()?;
        if let Some(ref w) = fw {
            if w.len() != self.inner.n_events() {
                return Err(PyValueError::new_err(format!(
                    "PackedSelection.n_minus_one: weights length ({}) does not match n_events ({})",
                    w.len(),
                    self.inner.n_events()
                )));
            }
        }
        let wc = fw.as_ref().map(FloatInput::to_f64_cow);
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let inner = &self.inner;
        let steps = py.detach(|| inner.n_minus_one(&refs, wc.as_deref()));
        Ok(steps
            .into_iter()
            .map(|s| (s.name, s.count, s.sum_weights, s.sum_weights_sq))
            .collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "PackedSelection(n_events={}, cuts={})",
            self.inner.n_events(),
            self.inner.names().len()
        )
    }
}

/// Multiplicative event-weight and systematic-variation tracker.
#[pyclass(module = "hep_columns._hep_columns")]
pub struct Weights {
    inner: analysis::Weights,
    names: HashSet<String>,
    modifiers: HashSet<String>,
}

#[pymethods]
impl Weights {
    #[new]
    fn new(n_events: usize) -> Self {
        Self {
            inner: analysis::Weights::new(n_events),
            names: HashSet::new(),
            modifiers: HashSet::new(),
        }
    }

    #[getter]
    fn n_events(&self) -> usize {
        self.inner.n_events()
    }

    #[getter]
    fn variations(&self) -> Vec<String> {
        self.inner.variations()
    }

    fn add_nominal(
        &mut self,
        py: Python<'_>,
        name: String,
        weight: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let fw = FloatInput::extract(weight, "weight")?;
        if fw.len() != self.inner.n_events() {
            return Err(PyValueError::new_err(format!(
                "Weights.add_nominal: weight length ({}) does not match n_events ({})",
                fw.len(),
                self.inner.n_events()
            )));
        }
        if self.names.contains(&name) {
            return Err(PyValueError::new_err(format!(
                "Weights.add_nominal: duplicate weight name {name:?}"
            )));
        }
        let wc = fw.to_f64_cow();
        let inner = &mut self.inner;
        let name_clone = name.clone();
        py.detach(|| inner.add_nominal(name_clone, wc.as_ref()));
        self.names.insert(name);
        Ok(())
    }

    #[pyo3(signature = (name, weight, weight_up = None, weight_down = None, shift = false))]
    fn add(
        &mut self,
        py: Python<'_>,
        name: String,
        weight: &Bound<'_, PyAny>,
        weight_up: Option<&Bound<'_, PyAny>>,
        weight_down: Option<&Bound<'_, PyAny>>,
        shift: bool,
    ) -> PyResult<()> {
        match (weight_up, weight_down) {
            (None, None) => self.add_nominal(py, name, weight),
            (Some(up), Some(down)) => {
                if shift {
                    self.add_shift(py, name, weight, up, down)
                } else {
                    self.add_varied(py, name, weight, up, down)
                }
            }
            _ => Err(PyValueError::new_err(
                "Weights.add: weight_up and weight_down must either both be provided or both be None",
            )),
        }
    }

    fn add_shift(
        &mut self,
        py: Python<'_>,
        name: String,
        weight: &Bound<'_, PyAny>,
        shift_up: &Bound<'_, PyAny>,
        shift_down: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let fw = FloatInput::extract(weight, "weight")?;
        let fu = FloatInput::extract(shift_up, "shift_up")?;
        let fd = FloatInput::extract(shift_down, "shift_down")?;
        let n = self.inner.n_events();
        if fw.len() != n || fu.len() != n || fd.len() != n {
            return Err(PyValueError::new_err(format!(
                "Weights.add_shift: slice lengths ({}, {}, {}) must match n_events ({n})",
                fw.len(),
                fu.len(),
                fd.len()
            )));
        }
        let up_name = format!("{name}Up");
        let down_name = format!("{name}Down");
        if self.names.contains(&name)
            || self.modifiers.contains(&up_name)
            || self.modifiers.contains(&down_name)
        {
            return Err(PyValueError::new_err(format!(
                "Weights.add_shift: duplicate weight or modifier name {name:?}"
            )));
        }
        let (wc, uc, dc) = (fw.to_f64_cow(), fu.to_f64_cow(), fd.to_f64_cow());
        let inner = &mut self.inner;
        let name_clone = name.clone();
        py.detach(|| inner.add_shift(name_clone, wc.as_ref(), uc.as_ref(), dc.as_ref()));
        self.names.insert(name);
        self.modifiers.insert(up_name);
        self.modifiers.insert(down_name);
        Ok(())
    }

    #[pyo3(signature = (modifier = None))]
    fn weight<'py>(
        &self,
        py: Python<'py>,
        modifier: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if let Some(m) = modifier {
            if !self.modifiers.contains(m) {
                return Err(PyKeyError::new_err(format!(
                    "Weights.weight: unknown variation modifier {m:?}"
                )));
            }
        }
        let inner = &self.inner;
        let out = py.detach(|| inner.weight(modifier));
        Ok(out.into_pyarray(py))
    }

    #[pyo3(signature = (include = None, exclude = None))]
    fn partial_weight<'py>(
        &self,
        py: Python<'py>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let inc = include.unwrap_or_default();
        let exc = exclude.unwrap_or_default();
        if !inc.is_empty() && !exc.is_empty() {
            return Err(PyValueError::new_err(
                "Weights.partial_weight: cannot specify both include and exclude",
            ));
        }
        for name in inc.iter().chain(exc.iter()) {
            if !self.names.contains(name) {
                return Err(PyKeyError::new_err(format!(
                    "Weights.partial_weight: unknown weight name {name:?}"
                )));
            }
        }
        let inc_refs: Vec<&str> = inc.iter().map(String::as_str).collect();
        let exc_refs: Vec<&str> = exc.iter().map(String::as_str).collect();
        let inner = &self.inner;
        let out = py.detach(|| inner.partial_weight(&inc_refs, &exc_refs));
        Ok(out.into_pyarray(py))
    }

    #[pyo3(signature = (modifier = None))]
    fn stats(
        &self,
        py: Python<'_>,
        modifier: Option<&str>,
    ) -> PyResult<(f64, f64, f64, f64, usize)> {
        if let Some(m) = modifier {
            if !self.modifiers.contains(m) {
                return Err(PyKeyError::new_err(format!(
                    "Weights.stats: unknown variation modifier {m:?}"
                )));
            }
        }
        let inner = &self.inner;
        let st = py.detach(|| inner.stats(modifier));
        Ok((st.sumw, st.sumw2, st.minw, st.maxw, st.count))
    }

    fn __repr__(&self) -> String {
        format!(
            "Weights(n_events={}, variations={})",
            self.inner.n_events(),
            self.inner.variations().len()
        )
    }
}

impl Weights {
    fn add_varied(
        &mut self,
        py: Python<'_>,
        name: String,
        weight: &Bound<'_, PyAny>,
        weight_up: &Bound<'_, PyAny>,
        weight_down: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let fw = FloatInput::extract(weight, "weight")?;
        let fu = FloatInput::extract(weight_up, "weight_up")?;
        let fd = FloatInput::extract(weight_down, "weight_down")?;
        let n = self.inner.n_events();
        if fw.len() != n || fu.len() != n || fd.len() != n {
            return Err(PyValueError::new_err(format!(
                "Weights.add: slice lengths ({}, {}, {}) must match n_events ({n})",
                fw.len(),
                fu.len(),
                fd.len()
            )));
        }
        let up_name = format!("{name}Up");
        let down_name = format!("{name}Down");
        if self.names.contains(&name)
            || self.modifiers.contains(&up_name)
            || self.modifiers.contains(&down_name)
        {
            return Err(PyValueError::new_err(format!(
                "Weights.add: duplicate weight or modifier name {name:?}"
            )));
        }
        let (wc, uc, dc) = (fw.to_f64_cow(), fu.to_f64_cow(), fd.to_f64_cow());
        let inner = &mut self.inner;
        let name_clone = name.clone();
        py.detach(|| inner.add(name_clone, wc.as_ref(), uc.as_ref(), dc.as_ref()));
        self.names.insert(name);
        self.modifiers.insert(up_name);
        self.modifiers.insert(down_name);
        Ok(())
    }
}

fn extract_u32_slice<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Slice1<'py, u32>> {
    let input = IntInput::extract(obj, name)?;
    match input {
        IntInput::U32(s) => Ok(s),
        IntInput::U16(s) => Ok(Slice1::Owned(
            s.as_slice().iter().map(|&v| v as u32).collect(),
        )),
        IntInput::U8(s) => Ok(Slice1::Owned(
            s.as_slice().iter().map(|&v| v as u32).collect(),
        )),
        IntInput::U64(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} exceeds uint32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
        IntInput::I64(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} out of uint32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
        IntInput::I32(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} out of uint32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
        IntInput::I16(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} out of uint32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
        IntInput::I8(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} out of uint32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
    }
}

/// Golden JSON certified `(run, luminosityBlock)` interval filter.
#[pyclass(frozen, module = "hep_columns._hep_columns")]
pub struct LumiMask {
    inner: analysis::LumiMask,
    n_ranges: usize,
}

#[pymethods]
impl LumiMask {
    #[new]
    fn new(ranges: Vec<(u32, u32, u32)>) -> Self {
        let n_ranges = ranges.len();
        Self {
            inner: analysis::LumiMask::from_ranges(&ranges),
            n_ranges,
        }
    }

    #[staticmethod]
    fn from_ranges(ranges: Vec<(u32, u32, u32)>) -> Self {
        Self::new(ranges)
    }

    fn contains(&self, run: u32, lumi: u32) -> bool {
        self.inner.contains(run, lumi)
    }

    fn mask<'py>(
        &self,
        py: Python<'py>,
        runs: &Bound<'py, PyAny>,
        lumis: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let r = extract_u32_slice(runs, "runs")?;
        let l = extract_u32_slice(lumis, "lumis")?;
        check_same_len(r.len(), l.len(), "LumiMask.mask", "runs", "lumis")?;
        let (rs, ls) = (r.as_slice(), l.as_slice());
        let inner = &self.inner;
        let out = py.detach(|| inner.mask(rs, ls));
        Ok(out.into_pyarray(py))
    }

    fn __call__<'py>(
        &self,
        py: Python<'py>,
        runs: &Bound<'py, PyAny>,
        lumis: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        self.mask(py, runs, lumis)
    }

    fn __repr__(&self) -> String {
        format!("LumiMask(ranges={})", self.n_ranges)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PackedSelection>()?;
    m.add_class::<Weights>()?;
    m.add_class::<LumiMask>()?;
    Ok(())
}
