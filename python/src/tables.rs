use hep_columns::tables::Directions;
use hep_columns::{events, Float, Jagged};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert::{
    check_same_len, extract_offsets, pack_jagged, pack_jagged_match, pack_jagged_option,
    pack_jagged_usize, validate_offsets_len, FloatInput,
};

fn validate_pair_dirs(
    fn_name: &str,
    a_off: &[usize],
    a_eta_len: usize,
    a_phi_len: usize,
    b_off: &[usize],
    b_eta_len: usize,
    b_phi_len: usize,
) -> PyResult<()> {
    check_same_len(a_eta_len, a_phi_len, fn_name, "a_eta", "a_phi")?;
    check_same_len(b_eta_len, b_phi_len, fn_name, "b_eta", "b_phi")?;
    validate_offsets_len(a_off, a_eta_len, fn_name)?;
    validate_offsets_len(b_off, b_eta_len, fn_name)?;
    if events(a_off) != events(b_off) {
        return Err(PyValueError::new_err(format!(
            "{fn_name}: event count mismatch ({} vs {})",
            events(a_off),
            events(b_off)
        )));
    }
    Ok(())
}

/// Runs a binary `Directions` operation with zero-copy support for `(f64, f64)`, `(f32, f32)`,
/// `(f32, f64)`, and `(f64, f32)` pairs (and widening fallback if eta/phi within one side differ).
macro_rules! dispatch_pair_dirs {
    ($py:expr, $a_off:expr, $ae:expr, $ap:expr, $b_off:expr, $be:expr, $bp:expr, |$da:ident, $db:ident| $call:expr) => {
        match (&$ae, &$ap, &$be, &$bp) {
            (
                FloatInput::F64(sae),
                FloatInput::F64(sap),
                FloatInput::F64(sbe),
                FloatInput::F64(sbp),
            ) => {
                let $da = Directions::new($a_off, sae.as_slice(), sap.as_slice());
                let $db = Directions::new($b_off, sbe.as_slice(), sbp.as_slice());
                $py.detach(|| $call)
            }
            (
                FloatInput::F32(sae),
                FloatInput::F32(sap),
                FloatInput::F32(sbe),
                FloatInput::F32(sbp),
            ) => {
                let $da = Directions::new($a_off, sae.as_slice(), sap.as_slice());
                let $db = Directions::new($b_off, sbe.as_slice(), sbp.as_slice());
                $py.detach(|| $call)
            }
            (
                FloatInput::F32(sae),
                FloatInput::F32(sap),
                FloatInput::F64(sbe),
                FloatInput::F64(sbp),
            ) => {
                let $da = Directions::new($a_off, sae.as_slice(), sap.as_slice());
                let $db = Directions::new($b_off, sbe.as_slice(), sbp.as_slice());
                $py.detach(|| $call)
            }
            (
                FloatInput::F64(sae),
                FloatInput::F64(sap),
                FloatInput::F32(sbe),
                FloatInput::F32(sbp),
            ) => {
                let $da = Directions::new($a_off, sae.as_slice(), sap.as_slice());
                let $db = Directions::new($b_off, sbe.as_slice(), sbp.as_slice());
                $py.detach(|| $call)
            }
            _ => {
                let (cae, cap, cbe, cbp) = (
                    $ae.to_f64_cow(),
                    $ap.to_f64_cow(),
                    $be.to_f64_cow(),
                    $bp.to_f64_cow(),
                );
                let $da = Directions::new($a_off, cae.as_ref(), cap.as_ref());
                let $db = Directions::new($b_off, cbe.as_ref(), cbp.as_ref());
                $py.detach(|| $call)
            }
        }
    };
}

type MatchOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
);

#[pyfunction]
pub fn nearest<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
) -> PyResult<MatchOut<'py>> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "nearest",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.nearest(db) }
    );
    pack_jagged_match(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn nearest_within<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    max_dr: f64,
) -> PyResult<MatchOut<'py>> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "nearest_within",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.nearest_within(db, max_dr) }
    );
    pack_jagged_match(py, res)
}

#[pyfunction]
pub fn farthest<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
) -> PyResult<MatchOut<'py>> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "farthest",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.farthest(db) }
    );
    pack_jagged_match(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn ranked_nearest<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    rank: usize,
) -> PyResult<MatchOut<'py>> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "ranked_nearest",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.ranked_nearest(db, rank) }
    );
    pack_jagged_match(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn ranked_farthest<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    rank: usize,
) -> PyResult<MatchOut<'py>> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "ranked_farthest",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.ranked_farthest(db, rank) }
    );
    pack_jagged_match(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn none_within_dr<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    max_dr: f64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<bool>>)> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "none_within_dr",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.none_within_dr(db, max_dr) }
    );
    pack_jagged(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn any_within_dr<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    max_dr: f64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<bool>>)> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "any_within_dr",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.any_within_dr(db, max_dr) }
    );
    pack_jagged(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn count_within_dr<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    max_dr: f64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "count_within_dr",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.count_within_dr(db, max_dr) }
    );
    pack_jagged_usize(py, res)
}

#[pyfunction]
pub fn min_dr<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "min_dr",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res: Jagged<Option<f64>> = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.min_dr(db) }
    );
    pack_jagged_option(py, res)
}

#[pyfunction]
pub fn nearest_self<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
) -> PyResult<MatchOut<'py>> {
    let off = extract_offsets(offsets, "offsets")?;
    let fe = FloatInput::extract(eta, "eta")?;
    let fp = FloatInput::extract(phi, "phi")?;
    check_same_len(fe.len(), fp.len(), "nearest_self", "eta", "phi")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fe.len(), "nearest_self")?;
    let res = match (&fe, &fp) {
        (FloatInput::F64(e), FloatInput::F64(p)) => {
            let d = Directions::new(off_s, e.as_slice(), p.as_slice());
            py.detach(|| d.nearest_self())
        }
        (FloatInput::F32(e), FloatInput::F32(p)) => {
            let d = Directions::new(off_s, e.as_slice(), p.as_slice());
            py.detach(|| d.nearest_self())
        }
        _ => {
            let (ce, cp) = (fe.to_f64_cow(), fp.to_f64_cow());
            let d = Directions::new(off_s, ce.as_ref(), cp.as_ref());
            py.detach(|| d.nearest_self())
        }
    };
    pack_jagged_match(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn match_unique<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    max_dr: f64,
) -> PyResult<MatchOut<'py>> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let ae = FloatInput::extract(a_eta, "a_eta")?;
    let ap = FloatInput::extract(a_phi, "a_phi")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let be = FloatInput::extract(b_eta, "b_eta")?;
    let bp = FloatInput::extract(b_phi, "b_phi")?;
    validate_pair_dirs(
        "match_unique",
        a_off.as_slice(),
        ae.len(),
        ap.len(),
        b_off.as_slice(),
        be.len(),
        bp.len(),
    )?;
    let res = dispatch_pair_dirs!(
        py,
        a_off.as_slice(),
        ae,
        ap,
        b_off.as_slice(),
        be,
        bp,
        |da, db| { da.match_unique(db, max_dr) }
    );
    pack_jagged_match(py, res)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nearest, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_within, m)?)?;
    m.add_function(wrap_pyfunction!(farthest, m)?)?;
    m.add_function(wrap_pyfunction!(ranked_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(ranked_farthest, m)?)?;
    m.add_function(wrap_pyfunction!(none_within_dr, m)?)?;
    m.add_function(wrap_pyfunction!(any_within_dr, m)?)?;
    m.add_function(wrap_pyfunction!(count_within_dr, m)?)?;
    m.add_function(wrap_pyfunction!(min_dr, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_self, m)?)?;
    m.add_function(wrap_pyfunction!(match_unique, m)?)?;
    Ok(())
}

// Keep unused-import-free when `Float` is only used via trait methods.
#[allow(dead_code)]
fn _assert_float<F: Float>() {}
