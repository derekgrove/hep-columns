use hep_columns::vectors::{self, Momentum, Particles};
use hep_columns::{events, members, CartesianPairs, Float, IndexValue, Jagged, Pairs, Triplets};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::convert::{
    check_same_len, extract_offsets, pack_jagged, pack_momenta, pack_transverse, usize_vec_to_i64,
    validate_offsets_len, FloatInput, IntInput,
};
use crate::dispatch_int;

type MomentaOut<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

type JaggedMomentaOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

type TransverseOut<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

fn validate_kinematics(
    fn_name: &str,
    pt_len: usize,
    eta_len: usize,
    phi_len: usize,
    mass_len: Option<usize>,
) -> PyResult<()> {
    check_same_len(pt_len, eta_len, fn_name, "pt", "eta")?;
    check_same_len(pt_len, phi_len, fn_name, "pt", "phi")?;
    if let Some(ml) = mass_len {
        check_same_len(pt_len, ml, fn_name, "pt", "mass")?;
    }
    Ok(())
}

fn extract_global_indices(
    obj: &Bound<'_, PyAny>,
    name: &str,
    limit: usize,
) -> PyResult<Vec<usize>> {
    let input = IntInput::extract(obj, name)?;
    let mut out = Vec::with_capacity(input.len());
    dispatch_int!(input, |slice| {
        for (pos, &raw) in slice.iter().enumerate() {
            let idx = raw.to_local_index().ok_or_else(|| {
                PyIndexError::new_err(format!("{name}[{pos}]: negative or invalid index {raw}"))
            })?;
            if idx >= limit {
                return Err(PyIndexError::new_err(format!(
                    "{name}[{pos}]: index {idx} out of bounds for length {limit}"
                )));
            }
            out.push(idx);
        }
    });
    Ok(out)
}

fn pack_jagged_momenta<'py>(
    py: Python<'py>,
    jagged: Jagged<Momentum>,
) -> PyResult<JaggedMomentaOut<'py>> {
    let off = usize_vec_to_i64(py, jagged.offsets)?;
    let (px, py_arr, pz, e) = pack_momenta(py, jagged.values);
    Ok((off, px, py_arr, pz, e))
}

/// Runs a kinematics closure with zero-copy `f64` or `f32` slices, widening mixed precision cleanly.
macro_rules! dispatch_kin {
    ($py:expr, $pt:expr, $eta:expr, $phi:expr, $mass:expr, |$spt:ident, $seta:ident, $sphi:ident, $smass:ident| $call:expr) => {
        match (&$pt, &$eta, &$phi, &$mass) {
            (FloatInput::F64(a), FloatInput::F64(b), FloatInput::F64(c), None) => {
                let ($spt, $seta, $sphi, $smass) =
                    (a.as_slice(), b.as_slice(), c.as_slice(), None::<&[f64]>);
                $py.detach(|| $call)
            }
            (
                FloatInput::F64(a),
                FloatInput::F64(b),
                FloatInput::F64(c),
                Some(FloatInput::F64(d)),
            ) => {
                let ($spt, $seta, $sphi, $smass) =
                    (a.as_slice(), b.as_slice(), c.as_slice(), Some(d.as_slice()));
                $py.detach(|| $call)
            }
            (FloatInput::F32(a), FloatInput::F32(b), FloatInput::F32(c), None) => {
                let ($spt, $seta, $sphi, $smass) =
                    (a.as_slice(), b.as_slice(), c.as_slice(), None::<&[f32]>);
                $py.detach(|| $call)
            }
            (
                FloatInput::F32(a),
                FloatInput::F32(b),
                FloatInput::F32(c),
                Some(FloatInput::F32(d)),
            ) => {
                let ($spt, $seta, $sphi, $smass) =
                    (a.as_slice(), b.as_slice(), c.as_slice(), Some(d.as_slice()));
                $py.detach(|| $call)
            }
            _ => {
                let ca = $pt.to_f64_cow();
                let cb = $eta.to_f64_cow();
                let cc = $phi.to_f64_cow();
                let cd = $mass.as_ref().map(FloatInput::to_f64_cow);
                let ($spt, $seta, $sphi, $smass) =
                    (ca.as_ref(), cb.as_ref(), cc.as_ref(), cd.as_deref());
                $py.detach(|| $call)
            }
        }
    };
}

#[pyfunction]
#[pyo3(signature = (offsets, pt, eta, phi, mass = None))]
pub fn sum_per_event<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<MomentaOut<'py>> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "sum_per_event",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "sum_per_event")?;
    let momenta: Vec<Momentum> = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::sum_per_event(off_s, p, e, ph, m).collect()
    });
    Ok(pack_momenta(py, momenta))
}

#[pyfunction]
#[pyo3(signature = (offsets, pt, eta, phi, mass = None))]
pub fn mass_per_event<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "mass_per_event",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "mass_per_event")?;
    let out = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::mass_per_event(off_s, p, e, ph, m)
    });
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (offsets, pt, eta, phi, mass = None))]
pub fn pair_masses<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "pair_masses",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "pair_masses")?;
    let res = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::pair_masses(off_s, p, e, ph, m)
    });
    pack_jagged(py, res)
}

#[pyfunction]
#[pyo3(signature = (offsets, pt, eta, phi, mass = None))]
pub fn pair_sums<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<JaggedMomentaOut<'py>> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "pair_sums",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "pair_sums")?;
    let res = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::pair_sums(off_s, p, e, ph, m)
    });
    pack_jagged_momenta(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (pair_offsets, first, second, pt, eta, phi, mass = None))]
pub fn pair_masses_of<'py>(
    py: Python<'py>,
    pair_offsets: &Bound<'py, PyAny>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let poff = extract_offsets(pair_offsets, "pair_offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "pair_masses_of",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let first_v = extract_global_indices(first, "first", fpt.len())?;
    let second_v = extract_global_indices(second, "second", fpt.len())?;
    check_same_len(
        first_v.len(),
        second_v.len(),
        "pair_masses_of",
        "first",
        "second",
    )?;
    validate_offsets_len(poff.as_slice(), first_v.len(), "pair_masses_of")?;
    let pairs = Pairs {
        offsets: poff.as_slice().to_vec(),
        first: first_v,
        second: second_v,
    };
    let res = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::pair_masses_of(&pairs, p, e, ph, m)
    });
    pack_jagged(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (pair_offsets, first, second, pt, eta, phi, mass = None))]
pub fn pair_sums_of<'py>(
    py: Python<'py>,
    pair_offsets: &Bound<'py, PyAny>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<JaggedMomentaOut<'py>> {
    let poff = extract_offsets(pair_offsets, "pair_offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "pair_sums_of",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let first_v = extract_global_indices(first, "first", fpt.len())?;
    let second_v = extract_global_indices(second, "second", fpt.len())?;
    check_same_len(
        first_v.len(),
        second_v.len(),
        "pair_sums_of",
        "first",
        "second",
    )?;
    validate_offsets_len(poff.as_slice(), first_v.len(), "pair_sums_of")?;
    let pairs = Pairs {
        offsets: poff.as_slice().to_vec(),
        first: first_v,
        second: second_v,
    };
    let res = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::pair_sums_of(&pairs, p, e, ph, m)
    });
    pack_jagged_momenta(py, res)
}

#[pyfunction]
#[pyo3(signature = (offsets, pt, eta, phi, mass = None))]
pub fn triplet_masses<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "triplet_masses",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "triplet_masses")?;
    let res = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::triplet_masses(off_s, p, e, ph, m)
    });
    pack_jagged(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (triplet_offsets, first, second, third, pt, eta, phi, mass = None))]
pub fn triplet_masses_of<'py>(
    py: Python<'py>,
    triplet_offsets: &Bound<'py, PyAny>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    third: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let toff = extract_offsets(triplet_offsets, "triplet_offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "triplet_masses_of",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let first_v = extract_global_indices(first, "first", fpt.len())?;
    let second_v = extract_global_indices(second, "second", fpt.len())?;
    let third_v = extract_global_indices(third, "third", fpt.len())?;
    check_same_len(
        first_v.len(),
        second_v.len(),
        "triplet_masses_of",
        "first",
        "second",
    )?;
    check_same_len(
        first_v.len(),
        third_v.len(),
        "triplet_masses_of",
        "first",
        "third",
    )?;
    validate_offsets_len(toff.as_slice(), first_v.len(), "triplet_masses_of")?;
    let triplets = Triplets {
        offsets: toff.as_slice().to_vec(),
        first: first_v,
        second: second_v,
        third: third_v,
    };
    let res = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::triplet_masses_of(&triplets, p, e, ph, m)
    });
    pack_jagged(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (triplet_offsets, first, second, third, pt, eta, phi, mass = None))]
pub fn triplet_sums_of<'py>(
    py: Python<'py>,
    triplet_offsets: &Bound<'py, PyAny>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    third: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<JaggedMomentaOut<'py>> {
    let toff = extract_offsets(triplet_offsets, "triplet_offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    validate_kinematics(
        "triplet_sums_of",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    let first_v = extract_global_indices(first, "first", fpt.len())?;
    let second_v = extract_global_indices(second, "second", fpt.len())?;
    let third_v = extract_global_indices(third, "third", fpt.len())?;
    check_same_len(
        first_v.len(),
        second_v.len(),
        "triplet_sums_of",
        "first",
        "second",
    )?;
    check_same_len(
        first_v.len(),
        third_v.len(),
        "triplet_sums_of",
        "first",
        "third",
    )?;
    validate_offsets_len(toff.as_slice(), first_v.len(), "triplet_sums_of")?;
    let triplets = Triplets {
        offsets: toff.as_slice().to_vec(),
        first: first_v,
        second: second_v,
        third: third_v,
    };
    let res = dispatch_kin!(py, fpt, feta, fphi, fmass, |p, e, ph, m| {
        vectors::triplet_sums_of(&triplets, p, e, ph, m)
    });
    pack_jagged_momenta(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (a_offsets, a_pt, a_eta, a_phi, b_offsets, b_pt, b_eta, b_phi, a_mass = None, b_mass = None))]
pub fn cross_pair_masses<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    a_pt: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
    b_pt: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    a_mass: Option<&Bound<'py, PyAny>>,
    b_mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let a_off = extract_offsets(a_offsets, "a_offsets")?;
    let b_off = extract_offsets(b_offsets, "b_offsets")?;
    let fap = FloatInput::extract(a_pt, "a_pt")?;
    let fae = FloatInput::extract(a_eta, "a_eta")?;
    let faph = FloatInput::extract(a_phi, "a_phi")?;
    let fam = a_mass
        .map(|m| FloatInput::extract(m, "a_mass"))
        .transpose()?;
    let fbp = FloatInput::extract(b_pt, "b_pt")?;
    let fbe = FloatInput::extract(b_eta, "b_eta")?;
    let fbph = FloatInput::extract(b_phi, "b_phi")?;
    let fbm = b_mass
        .map(|m| FloatInput::extract(m, "b_mass"))
        .transpose()?;
    validate_kinematics(
        "cross_pair_masses (a)",
        fap.len(),
        fae.len(),
        faph.len(),
        fam.as_ref().map(FloatInput::len),
    )?;
    validate_kinematics(
        "cross_pair_masses (b)",
        fbp.len(),
        fbe.len(),
        fbph.len(),
        fbm.as_ref().map(FloatInput::len),
    )?;
    let (ao, bo) = (a_off.as_slice(), b_off.as_slice());
    validate_offsets_len(ao, fap.len(), "cross_pair_masses (a)")?;
    validate_offsets_len(bo, fbp.len(), "cross_pair_masses (b)")?;
    if events(ao) != events(bo) {
        return Err(PyValueError::new_err(format!(
            "cross_pair_masses: event count mismatch ({} vs {})",
            events(ao),
            events(bo)
        )));
    }
    let all_f32 = matches!(
        (&fap, &fae, &faph, &fam, &fbp, &fbe, &fbph, &fbm),
        (
            FloatInput::F32(_),
            FloatInput::F32(_),
            FloatInput::F32(_),
            None | Some(FloatInput::F32(_)),
            FloatInput::F32(_),
            FloatInput::F32(_),
            FloatInput::F32(_),
            None | Some(FloatInput::F32(_)),
        )
    );
    let res = if all_f32 {
        let (
            FloatInput::F32(ap),
            FloatInput::F32(ae),
            FloatInput::F32(aph),
            FloatInput::F32(bp),
            FloatInput::F32(be),
            FloatInput::F32(bph),
        ) = (&fap, &fae, &faph, &fbp, &fbe, &fbph)
        else {
            unreachable!()
        };
        let am = match &fam {
            Some(FloatInput::F32(m)) => Some(m.as_slice()),
            None => None,
            _ => unreachable!(),
        };
        let bm = match &fbm {
            Some(FloatInput::F32(m)) => Some(m.as_slice()),
            None => None,
            _ => unreachable!(),
        };
        let pa = Particles::new(ao, ap.as_slice(), ae.as_slice(), aph.as_slice(), am);
        let pb = Particles::new(bo, bp.as_slice(), be.as_slice(), bph.as_slice(), bm);
        py.detach(|| pa.cross_pair_masses(pb))
    } else {
        let (cap, cae, caph, cam) = (
            fap.to_f64_cow(),
            fae.to_f64_cow(),
            faph.to_f64_cow(),
            fam.as_ref().map(FloatInput::to_f64_cow),
        );
        let (cbp, cbe, cbph, cbm) = (
            fbp.to_f64_cow(),
            fbe.to_f64_cow(),
            fbph.to_f64_cow(),
            fbm.as_ref().map(FloatInput::to_f64_cow),
        );
        let pa = Particles::new(
            ao,
            cap.as_ref(),
            cae.as_ref(),
            caph.as_ref(),
            cam.as_deref(),
        );
        let pb = Particles::new(
            bo,
            cbp.as_ref(),
            cbe.as_ref(),
            cbph.as_ref(),
            cbm.as_deref(),
        );
        py.detach(|| pa.cross_pair_masses(pb))
    };
    pack_jagged(py, res)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (pair_offsets, left, right, a_pt, a_eta, a_phi, b_pt, b_eta, b_phi, a_mass = None, b_mass = None))]
pub fn cross_pair_masses_of<'py>(
    py: Python<'py>,
    pair_offsets: &Bound<'py, PyAny>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    a_pt: &Bound<'py, PyAny>,
    a_eta: &Bound<'py, PyAny>,
    a_phi: &Bound<'py, PyAny>,
    b_pt: &Bound<'py, PyAny>,
    b_eta: &Bound<'py, PyAny>,
    b_phi: &Bound<'py, PyAny>,
    a_mass: Option<&Bound<'py, PyAny>>,
    b_mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let poff = extract_offsets(pair_offsets, "pair_offsets")?;
    let fap = FloatInput::extract(a_pt, "a_pt")?;
    let fae = FloatInput::extract(a_eta, "a_eta")?;
    let faph = FloatInput::extract(a_phi, "a_phi")?;
    let fam = a_mass
        .map(|m| FloatInput::extract(m, "a_mass"))
        .transpose()?;
    let fbp = FloatInput::extract(b_pt, "b_pt")?;
    let fbe = FloatInput::extract(b_eta, "b_eta")?;
    let fbph = FloatInput::extract(b_phi, "b_phi")?;
    let fbm = b_mass
        .map(|m| FloatInput::extract(m, "b_mass"))
        .transpose()?;
    validate_kinematics(
        "cross_pair_masses_of (a)",
        fap.len(),
        fae.len(),
        faph.len(),
        fam.as_ref().map(FloatInput::len),
    )?;
    validate_kinematics(
        "cross_pair_masses_of (b)",
        fbp.len(),
        fbe.len(),
        fbph.len(),
        fbm.as_ref().map(FloatInput::len),
    )?;
    let left_v = extract_global_indices(left, "left", fap.len())?;
    let right_v = extract_global_indices(right, "right", fbp.len())?;
    check_same_len(
        left_v.len(),
        right_v.len(),
        "cross_pair_masses_of",
        "left",
        "right",
    )?;
    validate_offsets_len(poff.as_slice(), left_v.len(), "cross_pair_masses_of")?;
    let pairs = CartesianPairs {
        offsets: poff.as_slice().to_vec(),
        left: left_v,
        right: right_v,
    };
    let all_f32 = matches!(
        (&fap, &fae, &faph, &fam, &fbp, &fbe, &fbph, &fbm),
        (
            FloatInput::F32(_),
            FloatInput::F32(_),
            FloatInput::F32(_),
            None | Some(FloatInput::F32(_)),
            FloatInput::F32(_),
            FloatInput::F32(_),
            FloatInput::F32(_),
            None | Some(FloatInput::F32(_)),
        )
    );
    let res = if all_f32 {
        let (
            FloatInput::F32(ap),
            FloatInput::F32(ae),
            FloatInput::F32(aph),
            FloatInput::F32(bp),
            FloatInput::F32(be),
            FloatInput::F32(bph),
        ) = (&fap, &fae, &faph, &fbp, &fbe, &fbph)
        else {
            unreachable!()
        };
        let am = match &fam {
            Some(FloatInput::F32(m)) => Some(m.as_slice()),
            None => None,
            _ => unreachable!(),
        };
        let bm = match &fbm {
            Some(FloatInput::F32(m)) => Some(m.as_slice()),
            None => None,
            _ => unreachable!(),
        };
        let (aps, aes, aphs, bps, bes, bphs) = (
            ap.as_slice(),
            ae.as_slice(),
            aph.as_slice(),
            bp.as_slice(),
            be.as_slice(),
            bph.as_slice(),
        );
        py.detach(|| vectors::cross_pair_masses(&pairs, aps, aes, aphs, am, bps, bes, bphs, bm))
    } else {
        let (cap, cae, caph, cam) = (
            fap.to_f64_cow(),
            fae.to_f64_cow(),
            faph.to_f64_cow(),
            fam.as_ref().map(FloatInput::to_f64_cow),
        );
        let (cbp, cbe, cbph, cbm) = (
            fbp.to_f64_cow(),
            fbe.to_f64_cow(),
            fbph.to_f64_cow(),
            fbm.as_ref().map(FloatInput::to_f64_cow),
        );
        py.detach(|| {
            vectors::cross_pair_masses(
                &pairs,
                cap.as_ref(),
                cae.as_ref(),
                caph.as_ref(),
                cam.as_deref(),
                cbp.as_ref(),
                cbe.as_ref(),
                cbph.as_ref(),
                cbm.as_deref(),
            )
        })
    };
    pack_jagged(py, res)
}

#[pyfunction]
pub fn ht<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "ht")?;
    let out = match &fpt {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| vectors::ht(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| vectors::ht(off_s, sl))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn mht<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
) -> PyResult<TransverseOut<'py>> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    check_same_len(fpt.len(), fphi.len(), "mht", "pt", "phi")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "mht")?;
    let out = match (&fpt, &fphi) {
        (FloatInput::F64(p), FloatInput::F64(ph)) => {
            let (p, ph) = (p.as_slice(), ph.as_slice());
            py.detach(|| vectors::mht(off_s, p, ph))
        }
        (FloatInput::F32(p), FloatInput::F32(ph)) => {
            let (p, ph) = (p.as_slice(), ph.as_slice());
            py.detach(|| vectors::mht(off_s, p, ph))
        }
        _ => {
            let (cp, cph) = (fpt.to_f64_cow(), fphi.to_f64_cow());
            py.detach(|| vectors::mht(off_s, cp.as_ref(), cph.as_ref()))
        }
    };
    Ok(pack_transverse(py, out))
}

#[pyfunction]
pub fn transverse_mass<'py>(
    py: Python<'py>,
    pt1: &Bound<'py, PyAny>,
    phi1: &Bound<'py, PyAny>,
    pt2: &Bound<'py, PyAny>,
    phi2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let fp1 = FloatInput::extract(pt1, "pt1")?;
    let fph1 = FloatInput::extract(phi1, "phi1")?;
    let fp2 = FloatInput::extract(pt2, "pt2")?;
    let fph2 = FloatInput::extract(phi2, "phi2")?;
    check_same_len(fp1.len(), fph1.len(), "transverse_mass", "pt1", "phi1")?;
    check_same_len(fp1.len(), fp2.len(), "transverse_mass", "pt1", "pt2")?;
    check_same_len(fp1.len(), fph2.len(), "transverse_mass", "pt1", "phi2")?;
    let out = match (&fp1, &fph1, &fp2, &fph2) {
        (FloatInput::F64(a), FloatInput::F64(b), FloatInput::F64(c), FloatInput::F64(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| vectors::transverse_mass_slice(a, b, c, d))
        }
        (FloatInput::F32(a), FloatInput::F32(b), FloatInput::F32(c), FloatInput::F32(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| vectors::transverse_mass_slice(a, b, c, d))
        }
        _ => {
            let (ca, cb, cc, cd) = (
                fp1.to_f64_cow(),
                fph1.to_f64_cow(),
                fp2.to_f64_cow(),
                fph2.to_f64_cow(),
            );
            py.detach(|| {
                vectors::transverse_mass_slice(ca.as_ref(), cb.as_ref(), cc.as_ref(), cd.as_ref())
            })
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn type1_met_shift<'py>(
    py: Python<'py>,
    met_pt: &Bound<'py, PyAny>,
    met_phi: &Bound<'py, PyAny>,
    raw_offsets: &Bound<'py, PyAny>,
    raw_pt: &Bound<'py, PyAny>,
    raw_phi: &Bound<'py, PyAny>,
    corr_offsets: &Bound<'py, PyAny>,
    corr_pt: &Bound<'py, PyAny>,
    corr_phi: &Bound<'py, PyAny>,
) -> PyResult<TransverseOut<'py>> {
    let fmp = FloatInput::extract(met_pt, "met_pt")?;
    let fmph = FloatInput::extract(met_phi, "met_phi")?;
    let roff = extract_offsets(raw_offsets, "raw_offsets")?;
    let frp = FloatInput::extract(raw_pt, "raw_pt")?;
    let frph = FloatInput::extract(raw_phi, "raw_phi")?;
    let coff = extract_offsets(corr_offsets, "corr_offsets")?;
    let fcp = FloatInput::extract(corr_pt, "corr_pt")?;
    let fcph = FloatInput::extract(corr_phi, "corr_phi")?;
    check_same_len(
        fmp.len(),
        fmph.len(),
        "type1_met_shift",
        "met_pt",
        "met_phi",
    )?;
    check_same_len(
        frp.len(),
        frph.len(),
        "type1_met_shift",
        "raw_pt",
        "raw_phi",
    )?;
    check_same_len(
        fcp.len(),
        fcph.len(),
        "type1_met_shift",
        "corr_pt",
        "corr_phi",
    )?;
    let (ro, co) = (roff.as_slice(), coff.as_slice());
    validate_offsets_len(ro, frp.len(), "type1_met_shift (raw)")?;
    validate_offsets_len(co, fcp.len(), "type1_met_shift (corr)")?;
    if events(ro) != fmp.len() || events(co) != fmp.len() {
        return Err(PyValueError::new_err(format!(
            "type1_met_shift: event count mismatch (met={}, raw={}, corr={})",
            fmp.len(),
            events(ro),
            events(co)
        )));
    }
    let out = match (&fmp, &fmph, &frp, &frph, &fcp, &fcph) {
        (
            FloatInput::F64(mp),
            FloatInput::F64(mph),
            FloatInput::F64(rp),
            FloatInput::F64(rph),
            FloatInput::F64(cp),
            FloatInput::F64(cph),
        ) => {
            let (mps, mphs, rps, rphs, cps, cphs) = (
                mp.as_slice(),
                mph.as_slice(),
                rp.as_slice(),
                rph.as_slice(),
                cp.as_slice(),
                cph.as_slice(),
            );
            py.detach(|| vectors::type1_met_shift(mps, mphs, ro, rps, rphs, co, cps, cphs))
        }
        (
            FloatInput::F32(mp),
            FloatInput::F32(mph),
            FloatInput::F32(rp),
            FloatInput::F32(rph),
            FloatInput::F32(cp),
            FloatInput::F32(cph),
        ) => {
            let (mps, mphs, rps, rphs, cps, cphs) = (
                mp.as_slice(),
                mph.as_slice(),
                rp.as_slice(),
                rph.as_slice(),
                cp.as_slice(),
                cph.as_slice(),
            );
            py.detach(|| vectors::type1_met_shift(mps, mphs, ro, rps, rphs, co, cps, cphs))
        }
        _ => {
            let (cmp, cmph, crp, crph, ccp, ccph) = (
                fmp.to_f64_cow(),
                fmph.to_f64_cow(),
                frp.to_f64_cow(),
                frph.to_f64_cow(),
                fcp.to_f64_cow(),
                fcph.to_f64_cow(),
            );
            py.detach(|| {
                vectors::type1_met_shift(
                    cmp.as_ref(),
                    cmph.as_ref(),
                    ro,
                    crp.as_ref(),
                    crph.as_ref(),
                    co,
                    ccp.as_ref(),
                    ccph.as_ref(),
                )
            })
        }
    };
    Ok(pack_transverse(py, out))
}

#[allow(clippy::too_many_arguments)]
fn boost_detector_flat_kernel<F: Float, G: Float>(
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
    p_pt: &[G],
    p_eta: &[G],
    p_phi: &[G],
    p_mass: Option<&[G]>,
) -> Vec<Momentum> {
    let n = pt.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let m = mass.map_or(0.0, |ms| ms[i].to_f64());
        let pm = p_mass.map_or(0.0, |ms| ms[i].to_f64());
        let child = Momentum::from_detector(pt[i].to_f64(), eta[i].to_f64(), phi[i].to_f64(), m);
        let parent =
            Momentum::from_detector(p_pt[i].to_f64(), p_eta[i].to_f64(), p_phi[i].to_f64(), pm);
        out.push(child.boost_to_rest_of(parent));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn boost_detector_jagged_kernel<F: Float, G: Float>(
    offsets: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
    p_pt: &[G],
    p_eta: &[G],
    p_phi: &[G],
    p_mass: Option<&[G]>,
) -> Jagged<Momentum> {
    let base = offsets[0];
    let out_offsets: Vec<usize> = offsets.iter().map(|&o| o - base).collect();
    let active = *offsets.last().unwrap() - base;
    let mut out = Vec::with_capacity(active);
    for ev in 0..events(offsets) {
        let pm = p_mass.map_or(0.0, |ms| ms[ev].to_f64());
        let parent = Momentum::from_detector(
            p_pt[ev].to_f64(),
            p_eta[ev].to_f64(),
            p_phi[ev].to_f64(),
            pm,
        );
        for i in members(offsets, ev) {
            let m = mass.map_or(0.0, |ms| ms[i].to_f64());
            let child =
                Momentum::from_detector(pt[i].to_f64(), eta[i].to_f64(), phi[i].to_f64(), m);
            out.push(child.boost_to_rest_of(parent));
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out,
    }
}

/// Batch 4-vector boost of flat `(pt, eta, phi, mass)` into rest frame of `(parent_pt, parent_eta,
/// parent_phi, parent_mass)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (pt, eta, phi, mass, parent_pt, parent_eta, parent_phi, parent_mass = None))]
pub fn boost_to_rest_of<'py>(
    py: Python<'py>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
    parent_pt: &Bound<'py, PyAny>,
    parent_eta: &Bound<'py, PyAny>,
    parent_phi: &Bound<'py, PyAny>,
    parent_mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<MomentaOut<'py>> {
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    let fppt = FloatInput::extract(parent_pt, "parent_pt")?;
    let fpeta = FloatInput::extract(parent_eta, "parent_eta")?;
    let fpphi = FloatInput::extract(parent_phi, "parent_phi")?;
    let fpmass = parent_mass
        .map(|m| FloatInput::extract(m, "parent_mass"))
        .transpose()?;
    validate_kinematics(
        "boost_to_rest_of",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    validate_kinematics(
        "boost_to_rest_of (parent)",
        fppt.len(),
        fpeta.len(),
        fpphi.len(),
        fpmass.as_ref().map(FloatInput::len),
    )?;
    check_same_len(fpt.len(), fppt.len(), "boost_to_rest_of", "pt", "parent_pt")?;
    let out = match (&fpt, &feta, &fphi, &fmass, &fppt, &fpeta, &fpphi, &fpmass) {
        (
            FloatInput::F32(pt),
            FloatInput::F32(eta),
            FloatInput::F32(phi),
            None | Some(FloatInput::F32(_)),
            FloatInput::F32(ppt),
            FloatInput::F32(peta),
            FloatInput::F32(pphi),
            None | Some(FloatInput::F32(_)),
        ) => {
            let (pts, etas, phis) = (pt.as_slice(), eta.as_slice(), phi.as_slice());
            let ms = fmass.as_ref().map(|m| match m {
                FloatInput::F32(s) => s.as_slice(),
                _ => unreachable!(),
            });
            let (ppts, petas, pphis) = (ppt.as_slice(), peta.as_slice(), pphi.as_slice());
            let pms = fpmass.as_ref().map(|m| match m {
                FloatInput::F32(s) => s.as_slice(),
                _ => unreachable!(),
            });
            py.detach(|| boost_detector_flat_kernel(pts, etas, phis, ms, ppts, petas, pphis, pms))
        }
        (
            FloatInput::F32(pt),
            FloatInput::F32(eta),
            FloatInput::F32(phi),
            None | Some(FloatInput::F32(_)),
            FloatInput::F64(ppt),
            FloatInput::F64(peta),
            FloatInput::F64(pphi),
            None | Some(FloatInput::F64(_)),
        ) => {
            let (pts, etas, phis) = (pt.as_slice(), eta.as_slice(), phi.as_slice());
            let ms = fmass.as_ref().map(|m| match m {
                FloatInput::F32(s) => s.as_slice(),
                _ => unreachable!(),
            });
            let (ppts, petas, pphis) = (ppt.as_slice(), peta.as_slice(), pphi.as_slice());
            let pms = fpmass.as_ref().map(|m| match m {
                FloatInput::F64(s) => s.as_slice(),
                _ => unreachable!(),
            });
            py.detach(|| boost_detector_flat_kernel(pts, etas, phis, ms, ppts, petas, pphis, pms))
        }
        _ => {
            let (cpt, ceta, cphi, cmass) = (
                fpt.to_f64_cow(),
                feta.to_f64_cow(),
                fphi.to_f64_cow(),
                fmass.as_ref().map(FloatInput::to_f64_cow),
            );
            let (cppt, cpeta, cpphi, cpmass) = (
                fppt.to_f64_cow(),
                fpeta.to_f64_cow(),
                fpphi.to_f64_cow(),
                fpmass.as_ref().map(FloatInput::to_f64_cow),
            );
            py.detach(|| {
                boost_detector_flat_kernel(
                    cpt.as_ref(),
                    ceta.as_ref(),
                    cphi.as_ref(),
                    cmass.as_deref(),
                    cppt.as_ref(),
                    cpeta.as_ref(),
                    cpphi.as_ref(),
                    cpmass.as_deref(),
                )
            })
        }
    };
    Ok(pack_momenta(py, out))
}

/// Batch 4-vector boost of jagged particles `(offsets, pt, eta, phi, mass)` into each event's
/// parent rest frame `(parent_pt, parent_eta, parent_phi, parent_mass)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (offsets, pt, eta, phi, mass, parent_pt, parent_eta, parent_phi, parent_mass = None))]
pub fn boost_to_rest_of_jagged<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pt: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    phi: &Bound<'py, PyAny>,
    mass: Option<&Bound<'py, PyAny>>,
    parent_pt: &Bound<'py, PyAny>,
    parent_eta: &Bound<'py, PyAny>,
    parent_phi: &Bound<'py, PyAny>,
    parent_mass: Option<&Bound<'py, PyAny>>,
) -> PyResult<JaggedMomentaOut<'py>> {
    let off = extract_offsets(offsets, "offsets")?;
    let fpt = FloatInput::extract(pt, "pt")?;
    let feta = FloatInput::extract(eta, "eta")?;
    let fphi = FloatInput::extract(phi, "phi")?;
    let fmass = mass.map(|m| FloatInput::extract(m, "mass")).transpose()?;
    let fppt = FloatInput::extract(parent_pt, "parent_pt")?;
    let fpeta = FloatInput::extract(parent_eta, "parent_eta")?;
    let fpphi = FloatInput::extract(parent_phi, "parent_phi")?;
    let fpmass = parent_mass
        .map(|m| FloatInput::extract(m, "parent_mass"))
        .transpose()?;
    validate_kinematics(
        "boost_to_rest_of_jagged",
        fpt.len(),
        feta.len(),
        fphi.len(),
        fmass.as_ref().map(FloatInput::len),
    )?;
    validate_kinematics(
        "boost_to_rest_of_jagged (parent)",
        fppt.len(),
        fpeta.len(),
        fpphi.len(),
        fpmass.as_ref().map(FloatInput::len),
    )?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, fpt.len(), "boost_to_rest_of_jagged")?;
    if events(off_s) != fppt.len() {
        return Err(PyValueError::new_err(format!(
            "boost_to_rest_of_jagged: event count mismatch ({} vs {})",
            events(off_s),
            fppt.len()
        )));
    }
    let res = match (&fpt, &feta, &fphi, &fmass, &fppt, &fpeta, &fpphi, &fpmass) {
        (
            FloatInput::F32(pt),
            FloatInput::F32(eta),
            FloatInput::F32(phi),
            None | Some(FloatInput::F32(_)),
            FloatInput::F32(ppt),
            FloatInput::F32(peta),
            FloatInput::F32(pphi),
            None | Some(FloatInput::F32(_)),
        ) => {
            let (pts, etas, phis) = (pt.as_slice(), eta.as_slice(), phi.as_slice());
            let ms = fmass.as_ref().map(|m| match m {
                FloatInput::F32(s) => s.as_slice(),
                _ => unreachable!(),
            });
            let (ppts, petas, pphis) = (ppt.as_slice(), peta.as_slice(), pphi.as_slice());
            let pms = fpmass.as_ref().map(|m| match m {
                FloatInput::F32(s) => s.as_slice(),
                _ => unreachable!(),
            });
            py.detach(|| {
                boost_detector_jagged_kernel(off_s, pts, etas, phis, ms, ppts, petas, pphis, pms)
            })
        }
        (
            FloatInput::F32(pt),
            FloatInput::F32(eta),
            FloatInput::F32(phi),
            None | Some(FloatInput::F32(_)),
            FloatInput::F64(ppt),
            FloatInput::F64(peta),
            FloatInput::F64(pphi),
            None | Some(FloatInput::F64(_)),
        ) => {
            let (pts, etas, phis) = (pt.as_slice(), eta.as_slice(), phi.as_slice());
            let ms = fmass.as_ref().map(|m| match m {
                FloatInput::F32(s) => s.as_slice(),
                _ => unreachable!(),
            });
            let (ppts, petas, pphis) = (ppt.as_slice(), peta.as_slice(), pphi.as_slice());
            let pms = fpmass.as_ref().map(|m| match m {
                FloatInput::F64(s) => s.as_slice(),
                _ => unreachable!(),
            });
            py.detach(|| {
                boost_detector_jagged_kernel(off_s, pts, etas, phis, ms, ppts, petas, pphis, pms)
            })
        }
        _ => {
            let (cpt, ceta, cphi, cmass) = (
                fpt.to_f64_cow(),
                feta.to_f64_cow(),
                fphi.to_f64_cow(),
                fmass.as_ref().map(FloatInput::to_f64_cow),
            );
            let (cppt, cpeta, cpphi, cpmass) = (
                fppt.to_f64_cow(),
                fpeta.to_f64_cow(),
                fpphi.to_f64_cow(),
                fpmass.as_ref().map(FloatInput::to_f64_cow),
            );
            py.detach(|| {
                boost_detector_jagged_kernel(
                    off_s,
                    cpt.as_ref(),
                    ceta.as_ref(),
                    cphi.as_ref(),
                    cmass.as_deref(),
                    cppt.as_ref(),
                    cpeta.as_ref(),
                    cpphi.as_ref(),
                    cpmass.as_deref(),
                )
            })
        }
    };
    pack_jagged_momenta(py, res)
}

/// Batch 4-vector boost of Cartesian `(px, py, pz, e)` into rest frame of Cartesian parent.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn boost_to_rest_of_cartesian<'py>(
    py: Python<'py>,
    px: &Bound<'py, PyAny>,
    py_in: &Bound<'py, PyAny>,
    pz: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    parent_px: &Bound<'py, PyAny>,
    parent_py: &Bound<'py, PyAny>,
    parent_pz: &Bound<'py, PyAny>,
    parent_e: &Bound<'py, PyAny>,
) -> PyResult<MomentaOut<'py>> {
    let fpx = FloatInput::extract(px, "px")?;
    let fpy = FloatInput::extract(py_in, "py")?;
    let fpz = FloatInput::extract(pz, "pz")?;
    let fe = FloatInput::extract(e, "e")?;
    let fppx = FloatInput::extract(parent_px, "parent_px")?;
    let fppy = FloatInput::extract(parent_py, "parent_py")?;
    let fppz = FloatInput::extract(parent_pz, "parent_pz")?;
    let fpe = FloatInput::extract(parent_e, "parent_e")?;
    let n = fpx.len();
    for (name, len) in [
        ("py", fpy.len()),
        ("pz", fpz.len()),
        ("e", fe.len()),
        ("parent_px", fppx.len()),
        ("parent_py", fppy.len()),
        ("parent_pz", fppz.len()),
        ("parent_e", fpe.len()),
    ] {
        check_same_len(n, len, "boost_to_rest_of_cartesian", "px", name)?;
    }
    let (cpx, cpy, cpz, ce) = (
        fpx.to_f64_cow(),
        fpy.to_f64_cow(),
        fpz.to_f64_cow(),
        fe.to_f64_cow(),
    );
    let (cppx, cppy, cppz, cpe) = (
        fppx.to_f64_cow(),
        fppy.to_f64_cow(),
        fppz.to_f64_cow(),
        fpe.to_f64_cow(),
    );
    let out = py.detach(|| {
        let mut res = Vec::with_capacity(n);
        for i in 0..n {
            let child = Momentum::from_cartesian(cpx[i], cpy[i], cpz[i], ce[i]);
            let parent = Momentum::from_cartesian(cppx[i], cppy[i], cppz[i], cpe[i]);
            res.push(child.boost_to_rest_of(parent));
        }
        res
    });
    Ok(pack_momenta(py, out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sum_per_event, m)?)?;
    m.add_function(wrap_pyfunction!(mass_per_event, m)?)?;
    m.add_function(wrap_pyfunction!(pair_masses, m)?)?;
    m.add_function(wrap_pyfunction!(pair_sums, m)?)?;
    m.add_function(wrap_pyfunction!(pair_masses_of, m)?)?;
    m.add_function(wrap_pyfunction!(pair_sums_of, m)?)?;
    m.add_function(wrap_pyfunction!(triplet_masses, m)?)?;
    m.add_function(wrap_pyfunction!(triplet_masses_of, m)?)?;
    m.add_function(wrap_pyfunction!(triplet_sums_of, m)?)?;
    m.add_function(wrap_pyfunction!(cross_pair_masses, m)?)?;
    m.add_function(wrap_pyfunction!(cross_pair_masses_of, m)?)?;
    m.add_function(wrap_pyfunction!(ht, m)?)?;
    m.add_function(wrap_pyfunction!(mht, m)?)?;
    m.add_function(wrap_pyfunction!(transverse_mass, m)?)?;
    m.add_function(wrap_pyfunction!(type1_met_shift, m)?)?;
    m.add_function(wrap_pyfunction!(boost_to_rest_of, m)?)?;
    m.add_function(wrap_pyfunction!(boost_to_rest_of_jagged, m)?)?;
    m.add_function(wrap_pyfunction!(boost_to_rest_of_cartesian, m)?)?;
    Ok(())
}
