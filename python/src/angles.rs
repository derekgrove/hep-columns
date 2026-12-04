use hep_columns::angles;
use hep_columns::tables::Directions;
use hep_columns::{events, members, Float, Jagged};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert::{
    check_same_len, extract_offsets, pack_jagged, validate_offsets_len, FloatInput,
};

#[pyfunction]
pub fn delta_phi<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let fa = FloatInput::extract(a, "a")?;
    let fb = FloatInput::extract(b, "b")?;
    check_same_len(fa.len(), fb.len(), "delta_phi", "a", "b")?;
    let out = match (&fa, &fb) {
        (FloatInput::F64(sa), FloatInput::F64(sb)) => {
            let (a, b) = (sa.as_slice(), sb.as_slice());
            py.detach(|| angles::delta_phi_slice(a, b))
        }
        (FloatInput::F32(sa), FloatInput::F32(sb)) => {
            let (a, b) = (sa.as_slice(), sb.as_slice());
            py.detach(|| angles::delta_phi_slice(a, b))
        }
        _ => {
            let ca = fa.to_f64_cow();
            let cb = fb.to_f64_cow();
            let (a, b) = (ca.as_ref(), cb.as_ref());
            py.detach(|| angles::delta_phi_slice(a, b))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn delta_eta<'py>(
    py: Python<'py>,
    eta_a: &Bound<'py, PyAny>,
    eta_b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let fa = FloatInput::extract(eta_a, "eta_a")?;
    let fb = FloatInput::extract(eta_b, "eta_b")?;
    check_same_len(fa.len(), fb.len(), "delta_eta", "eta_a", "eta_b")?;
    let out = match (&fa, &fb) {
        (FloatInput::F64(sa), FloatInput::F64(sb)) => {
            let (a, b) = (sa.as_slice(), sb.as_slice());
            py.detach(|| angles::delta_eta_slice(a, b))
        }
        (FloatInput::F32(sa), FloatInput::F32(sb)) => {
            let (a, b) = (sa.as_slice(), sb.as_slice());
            py.detach(|| angles::delta_eta_slice(a, b))
        }
        _ => {
            let ca = fa.to_f64_cow();
            let cb = fb.to_f64_cow();
            let (a, b) = (ca.as_ref(), cb.as_ref());
            py.detach(|| angles::delta_eta_slice(a, b))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn delta_r<'py>(
    py: Python<'py>,
    eta_a: &Bound<'py, PyAny>,
    phi_a: &Bound<'py, PyAny>,
    eta_b: &Bound<'py, PyAny>,
    phi_b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ea = FloatInput::extract(eta_a, "eta_a")?;
    let pa = FloatInput::extract(phi_a, "phi_a")?;
    let eb = FloatInput::extract(eta_b, "eta_b")?;
    let pb = FloatInput::extract(phi_b, "phi_b")?;
    check_same_len(ea.len(), pa.len(), "delta_r", "eta_a", "phi_a")?;
    check_same_len(ea.len(), eb.len(), "delta_r", "eta_a", "eta_b")?;
    check_same_len(ea.len(), pb.len(), "delta_r", "eta_a", "phi_b")?;
    let out = match (&ea, &pa, &eb, &pb) {
        (
            FloatInput::F64(sea),
            FloatInput::F64(spa),
            FloatInput::F64(seb),
            FloatInput::F64(spb),
        ) => {
            let (ea, pa, eb, pb) = (
                sea.as_slice(),
                spa.as_slice(),
                seb.as_slice(),
                spb.as_slice(),
            );
            py.detach(|| angles::delta_r_slice(ea, pa, eb, pb))
        }
        (
            FloatInput::F32(sea),
            FloatInput::F32(spa),
            FloatInput::F32(seb),
            FloatInput::F32(spb),
        ) => {
            let (ea, pa, eb, pb) = (
                sea.as_slice(),
                spa.as_slice(),
                seb.as_slice(),
                spb.as_slice(),
            );
            py.detach(|| angles::delta_r_slice(ea, pa, eb, pb))
        }
        _ => {
            let (cea, cpa, ceb, cpb) = (
                ea.to_f64_cow(),
                pa.to_f64_cow(),
                eb.to_f64_cow(),
                pb.to_f64_cow(),
            );
            let (ea, pa, eb, pb) = (cea.as_ref(), cpa.as_ref(), ceb.as_ref(), cpb.as_ref());
            py.detach(|| angles::delta_r_slice(ea, pa, eb, pb))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn delta_r2<'py>(
    py: Python<'py>,
    eta_a: &Bound<'py, PyAny>,
    phi_a: &Bound<'py, PyAny>,
    eta_b: &Bound<'py, PyAny>,
    phi_b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ea = FloatInput::extract(eta_a, "eta_a")?;
    let pa = FloatInput::extract(phi_a, "phi_a")?;
    let eb = FloatInput::extract(eta_b, "eta_b")?;
    let pb = FloatInput::extract(phi_b, "phi_b")?;
    check_same_len(ea.len(), pa.len(), "delta_r2", "eta_a", "phi_a")?;
    check_same_len(ea.len(), eb.len(), "delta_r2", "eta_a", "eta_b")?;
    check_same_len(ea.len(), pb.len(), "delta_r2", "eta_a", "phi_b")?;
    let out = match (&ea, &pa, &eb, &pb) {
        (
            FloatInput::F64(sea),
            FloatInput::F64(spa),
            FloatInput::F64(seb),
            FloatInput::F64(spb),
        ) => {
            let (ea, pa, eb, pb) = (
                sea.as_slice(),
                spa.as_slice(),
                seb.as_slice(),
                spb.as_slice(),
            );
            py.detach(|| angles::delta_r2_slice(ea, pa, eb, pb))
        }
        (
            FloatInput::F32(sea),
            FloatInput::F32(spa),
            FloatInput::F32(seb),
            FloatInput::F32(spb),
        ) => {
            let (ea, pa, eb, pb) = (
                sea.as_slice(),
                spa.as_slice(),
                seb.as_slice(),
                spb.as_slice(),
            );
            py.detach(|| angles::delta_r2_slice(ea, pa, eb, pb))
        }
        _ => {
            let (cea, cpa, ceb, cpb) = (
                ea.to_f64_cow(),
                pa.to_f64_cow(),
                eb.to_f64_cow(),
                pb.to_f64_cow(),
            );
            let (ea, pa, eb, pb) = (cea.as_ref(), cpa.as_ref(), ceb.as_ref(), cpb.as_ref());
            py.detach(|| angles::delta_r2_slice(ea, pa, eb, pb))
        }
    };
    Ok(out.into_pyarray(py))
}

fn delta_rapidity_phi_kernel<FA: Float, FB: Float>(
    ya: &[FA],
    pa: &[FA],
    yb: &[FB],
    pb: &[FB],
    take_sqrt: bool,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(ya.len());
    if take_sqrt {
        for (((&r_ya, &r_pa), &r_yb), &r_pb) in
            ya.iter().zip(pa.iter()).zip(yb.iter()).zip(pb.iter())
        {
            out.push(angles::delta_rapidity_phi(
                r_ya.to_f64(),
                r_pa.to_f64(),
                r_yb.to_f64(),
                r_pb.to_f64(),
            ));
        }
    } else {
        for (((&r_ya, &r_pa), &r_yb), &r_pb) in
            ya.iter().zip(pa.iter()).zip(yb.iter()).zip(pb.iter())
        {
            out.push(angles::delta_rapidity_phi2(
                r_ya.to_f64(),
                r_pa.to_f64(),
                r_yb.to_f64(),
                r_pb.to_f64(),
            ));
        }
    }
    out
}

#[pyfunction]
pub fn delta_rapidity_phi<'py>(
    py: Python<'py>,
    rapidity_a: &Bound<'py, PyAny>,
    phi_a: &Bound<'py, PyAny>,
    rapidity_b: &Bound<'py, PyAny>,
    phi_b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ya = FloatInput::extract(rapidity_a, "rapidity_a")?;
    let pa = FloatInput::extract(phi_a, "phi_a")?;
    let yb = FloatInput::extract(rapidity_b, "rapidity_b")?;
    let pb = FloatInput::extract(phi_b, "phi_b")?;
    check_same_len(
        ya.len(),
        pa.len(),
        "delta_rapidity_phi",
        "rapidity_a",
        "phi_a",
    )?;
    check_same_len(
        ya.len(),
        yb.len(),
        "delta_rapidity_phi",
        "rapidity_a",
        "rapidity_b",
    )?;
    check_same_len(
        ya.len(),
        pb.len(),
        "delta_rapidity_phi",
        "rapidity_a",
        "phi_b",
    )?;
    let out = match (&ya, &pa, &yb, &pb) {
        (FloatInput::F64(a), FloatInput::F64(b), FloatInput::F64(c), FloatInput::F64(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| delta_rapidity_phi_kernel(a, b, c, d, true))
        }
        (FloatInput::F32(a), FloatInput::F32(b), FloatInput::F32(c), FloatInput::F32(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| delta_rapidity_phi_kernel(a, b, c, d, true))
        }
        _ => {
            let (ca, cb, cc, cd) = (
                ya.to_f64_cow(),
                pa.to_f64_cow(),
                yb.to_f64_cow(),
                pb.to_f64_cow(),
            );
            let (a, b, c, d) = (ca.as_ref(), cb.as_ref(), cc.as_ref(), cd.as_ref());
            py.detach(|| delta_rapidity_phi_kernel(a, b, c, d, true))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn delta_rapidity_phi2<'py>(
    py: Python<'py>,
    rapidity_a: &Bound<'py, PyAny>,
    phi_a: &Bound<'py, PyAny>,
    rapidity_b: &Bound<'py, PyAny>,
    phi_b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ya = FloatInput::extract(rapidity_a, "rapidity_a")?;
    let pa = FloatInput::extract(phi_a, "phi_a")?;
    let yb = FloatInput::extract(rapidity_b, "rapidity_b")?;
    let pb = FloatInput::extract(phi_b, "phi_b")?;
    check_same_len(
        ya.len(),
        pa.len(),
        "delta_rapidity_phi2",
        "rapidity_a",
        "phi_a",
    )?;
    check_same_len(
        ya.len(),
        yb.len(),
        "delta_rapidity_phi2",
        "rapidity_a",
        "rapidity_b",
    )?;
    check_same_len(
        ya.len(),
        pb.len(),
        "delta_rapidity_phi2",
        "rapidity_a",
        "phi_b",
    )?;
    let out = match (&ya, &pa, &yb, &pb) {
        (FloatInput::F64(a), FloatInput::F64(b), FloatInput::F64(c), FloatInput::F64(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| delta_rapidity_phi_kernel(a, b, c, d, false))
        }
        (FloatInput::F32(a), FloatInput::F32(b), FloatInput::F32(c), FloatInput::F32(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| delta_rapidity_phi_kernel(a, b, c, d, false))
        }
        _ => {
            let (ca, cb, cc, cd) = (
                ya.to_f64_cow(),
                pa.to_f64_cow(),
                yb.to_f64_cow(),
                pb.to_f64_cow(),
            );
            let (a, b, c, d) = (ca.as_ref(), cb.as_ref(), cc.as_ref(), cd.as_ref());
            py.detach(|| delta_rapidity_phi_kernel(a, b, c, d, false))
        }
    };
    Ok(out.into_pyarray(py))
}

fn delta_phi_to_event_mixed<F: Float, G: Float>(
    offsets: &[usize],
    obj_phi: &[F],
    event_phi: &[G],
) -> Jagged<f64> {
    let base = offsets[0];
    let out_offsets: Vec<usize> = offsets.iter().map(|&o| o - base).collect();
    let active = *offsets.last().unwrap() - base;
    let mut values = Vec::with_capacity(active);
    for (event, &ep_raw) in event_phi.iter().enumerate() {
        let ep = ep_raw.to_f64();
        for &op in &obj_phi[members(offsets, event)] {
            values.push(angles::delta_phi(op.to_f64(), ep));
        }
    }
    Jagged {
        offsets: out_offsets,
        values,
    }
}

#[pyfunction]
pub fn delta_phi_to_event<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    obj_phi: &Bound<'py, PyAny>,
    event_phi: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let op = FloatInput::extract(obj_phi, "obj_phi")?;
    let ep = FloatInput::extract(event_phi, "event_phi")?;
    let off_slice = off.as_slice();
    validate_offsets_len(off_slice, op.len(), "delta_phi_to_event")?;
    if events(off_slice) != ep.len() {
        return Err(PyValueError::new_err(format!(
            "delta_phi_to_event: event count mismatch ({} vs {})",
            events(off_slice),
            ep.len()
        )));
    }
    let res = match (&op, &ep) {
        (FloatInput::F64(o), FloatInput::F64(e)) => {
            let (o, e) = (o.as_slice(), e.as_slice());
            py.detach(|| angles::delta_phi_to_event(off_slice, o, e))
        }
        (FloatInput::F32(o), FloatInput::F32(e)) => {
            let (o, e) = (o.as_slice(), e.as_slice());
            py.detach(|| angles::delta_phi_to_event(off_slice, o, e))
        }
        (FloatInput::F32(o), FloatInput::F64(e)) => {
            let (o, e) = (o.as_slice(), e.as_slice());
            py.detach(|| delta_phi_to_event_mixed(off_slice, o, e))
        }
        (FloatInput::F64(o), FloatInput::F32(e)) => {
            let (o, e) = (o.as_slice(), e.as_slice());
            py.detach(|| delta_phi_to_event_mixed(off_slice, o, e))
        }
    };
    pack_jagged(py, res)
}

#[pyfunction]
pub fn delta_r_to_event<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    obj_eta: &Bound<'py, PyAny>,
    obj_phi: &Bound<'py, PyAny>,
    event_eta: &Bound<'py, PyAny>,
    event_phi: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let oe = FloatInput::extract(obj_eta, "obj_eta")?;
    let op = FloatInput::extract(obj_phi, "obj_phi")?;
    let ee = FloatInput::extract(event_eta, "event_eta")?;
    let ep = FloatInput::extract(event_phi, "event_phi")?;
    let off_slice = off.as_slice();
    check_same_len(oe.len(), op.len(), "delta_r_to_event", "obj_eta", "obj_phi")?;
    check_same_len(
        ee.len(),
        ep.len(),
        "delta_r_to_event",
        "event_eta",
        "event_phi",
    )?;
    validate_offsets_len(off_slice, oe.len(), "delta_r_to_event")?;
    if events(off_slice) != ee.len() {
        return Err(PyValueError::new_err(format!(
            "delta_r_to_event: event count mismatch ({} vs {})",
            events(off_slice),
            ee.len()
        )));
    }
    let res = match (&oe, &op, &ee, &ep) {
        (FloatInput::F64(a), FloatInput::F64(b), FloatInput::F64(c), FloatInput::F64(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| Directions::new(off_slice, a, b).delta_r_to_event(c, d))
        }
        (FloatInput::F32(a), FloatInput::F32(b), FloatInput::F32(c), FloatInput::F32(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| Directions::new(off_slice, a, b).delta_r_to_event(c, d))
        }
        (FloatInput::F32(a), FloatInput::F32(b), FloatInput::F64(c), FloatInput::F64(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| Directions::new(off_slice, a, b).delta_r_to_event(c, d))
        }
        (FloatInput::F64(a), FloatInput::F64(b), FloatInput::F32(c), FloatInput::F32(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| Directions::new(off_slice, a, b).delta_r_to_event(c, d))
        }
        _ => {
            let (ca, cb, cc, cd) = (
                oe.to_f64_cow(),
                op.to_f64_cow(),
                ee.to_f64_cow(),
                ep.to_f64_cow(),
            );
            let (a, b, c, d) = (ca.as_ref(), cb.as_ref(), cc.as_ref(), cd.as_ref());
            py.detach(|| angles::delta_r_to_event(off_slice, a, b, c, d))
        }
    };
    pack_jagged(py, res)
}

#[pyfunction]
pub fn delta_r2_to_event<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    obj_eta: &Bound<'py, PyAny>,
    obj_phi: &Bound<'py, PyAny>,
    event_eta: &Bound<'py, PyAny>,
    event_phi: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let oe = FloatInput::extract(obj_eta, "obj_eta")?;
    let op = FloatInput::extract(obj_phi, "obj_phi")?;
    let ee = FloatInput::extract(event_eta, "event_eta")?;
    let ep = FloatInput::extract(event_phi, "event_phi")?;
    let off_slice = off.as_slice();
    check_same_len(
        oe.len(),
        op.len(),
        "delta_r2_to_event",
        "obj_eta",
        "obj_phi",
    )?;
    check_same_len(
        ee.len(),
        ep.len(),
        "delta_r2_to_event",
        "event_eta",
        "event_phi",
    )?;
    validate_offsets_len(off_slice, oe.len(), "delta_r2_to_event")?;
    if events(off_slice) != ee.len() {
        return Err(PyValueError::new_err(format!(
            "delta_r2_to_event: event count mismatch ({} vs {})",
            events(off_slice),
            ee.len()
        )));
    }
    let res = match (&oe, &op, &ee, &ep) {
        (FloatInput::F64(a), FloatInput::F64(b), FloatInput::F64(c), FloatInput::F64(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| angles::delta_r2_to_event(off_slice, a, b, c, d))
        }
        (FloatInput::F32(a), FloatInput::F32(b), FloatInput::F32(c), FloatInput::F32(d)) => {
            let (a, b, c, d) = (a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice());
            py.detach(|| angles::delta_r2_to_event(off_slice, a, b, c, d))
        }
        _ => {
            let (ca, cb, cc, cd) = (
                oe.to_f64_cow(),
                op.to_f64_cow(),
                ee.to_f64_cow(),
                ep.to_f64_cow(),
            );
            let (a, b, c, d) = (ca.as_ref(), cb.as_ref(), cc.as_ref(), cd.as_ref());
            py.detach(|| angles::delta_r2_to_event(off_slice, a, b, c, d))
        }
    };
    pack_jagged(py, res)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(delta_phi, m)?)?;
    m.add_function(wrap_pyfunction!(delta_eta, m)?)?;
    m.add_function(wrap_pyfunction!(delta_r, m)?)?;
    m.add_function(wrap_pyfunction!(delta_r2, m)?)?;
    m.add_function(wrap_pyfunction!(delta_rapidity_phi, m)?)?;
    m.add_function(wrap_pyfunction!(delta_rapidity_phi2, m)?)?;
    m.add_function(wrap_pyfunction!(delta_phi_to_event, m)?)?;
    m.add_function(wrap_pyfunction!(delta_r_to_event, m)?)?;
    m.add_function(wrap_pyfunction!(delta_r2_to_event, m)?)?;
    Ok(())
}
