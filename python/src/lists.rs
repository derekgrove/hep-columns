use hep_columns::{events, lists, members, IndexValue, Order};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::convert::{
    extract_offsets, pack_jagged, pack_jagged_option, pack_jagged_option_usize, pack_jagged_usize,
    pack_option_vec, usize_vec_to_i64, validate_offsets_len, FloatInput, IntInput, Offsets, Slice1,
    ValueInput,
};
use crate::{dispatch_int, dispatch_value};

#[pyfunction]
pub fn counts<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let off_s = off.as_slice();
    let out = py.detach(|| hep_columns::counts(off_s));
    usize_vec_to_i64(py, out)
}

#[pyfunction]
pub fn counts_to_offsets<'py>(
    py: Python<'py>,
    counts_arr: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let input = IntInput::extract(counts_arr, "counts")?;
    let res: Result<Vec<usize>, String> = dispatch_int!(input, |s| py.detach(|| {
        let mut total: usize = 0;
        for &c in s {
            let n = c.to_local_index().unwrap_or(0);
            total = total.checked_add(n).ok_or_else(|| {
                "counts_to_offsets: total element count overflowed usize".to_string()
            })?;
        }
        Ok(hep_columns::counts_to_offsets(s))
    }));
    let offsets = res.map_err(PyValueError::new_err)?;
    usize_vec_to_i64(py, offsets)
}

#[pyfunction]
pub fn filter<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let m = Slice1::<bool>::extract(mask, "mask")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "filter")?;
    let active = *off_s.last().unwrap() - off_s[0];
    let mask_s = m.as_slice();
    if mask_s.len() != active {
        return Err(PyValueError::new_err(format!(
            "filter: mask length ({}) does not match active element count ({active})",
            mask_s.len()
        )));
    }
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::filter(off_s, sl, mask_s));
        let (o, v) = pack_jagged(py, out)?;
        Ok((o, v.into_any()))
    })
}

#[pyfunction]
pub fn filter_events<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    event_mask: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let m = Slice1::<bool>::extract(event_mask, "event_mask")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "filter_events")?;
    let mask_s = m.as_slice();
    if mask_s.len() != events(off_s) {
        return Err(PyValueError::new_err(format!(
            "filter_events: event_mask length ({}) does not match event count ({})",
            mask_s.len(),
            events(off_s)
        )));
    }
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::filter_events(off_s, sl, mask_s));
        let (o, v) = pack_jagged(py, out)?;
        Ok((o, v.into_any()))
    })
}

#[pyfunction]
pub fn slice_prefix<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    max_len: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "slice_prefix")?;
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::slice_prefix(off_s, sl, max_len));
        let (o, v) = pack_jagged(py, out)?;
        Ok((o, v.into_any()))
    })
}

#[pyfunction]
pub fn firsts<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "firsts")?;
    Ok(dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::firsts(off_s, sl));
        let (v, idx) = pack_option_vec(py, out);
        (v.into_any(), idx)
    }))
}

#[pyfunction]
pub fn nth<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "nth")?;
    Ok(dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::nth(off_s, sl, k));
        let (v, idx) = pack_option_vec(py, out);
        (v.into_any(), idx)
    }))
}

#[pyfunction]
#[pyo3(signature = (offsets, values, target, clip = false))]
pub fn pad_none<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    target: usize,
    clip: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyAny>,
    Bound<'py, PyArray1<i64>>,
)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "pad_none")?;
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::pad_none(off_s, sl, target, clip));
        let (o, v, idx) = pack_jagged_option(py, out)?;
        Ok((o, v.into_any(), idx))
    })
}

#[pyfunction]
pub fn argsort_asc<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "argsort_asc")?;
    let order = dispatch_value!(vals, |sl| py.detach(|| lists::argsort_asc(off_s, sl)));
    Ok((
        usize_vec_to_i64(py, order.offsets)?,
        usize_vec_to_i64(py, order.local_indices)?,
    ))
}

#[pyfunction]
pub fn argsort_desc<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "argsort_desc")?;
    let order = dispatch_value!(vals, |sl| py.detach(|| lists::argsort_desc(off_s, sl)));
    Ok((
        usize_vec_to_i64(py, order.offsets)?,
        usize_vec_to_i64(py, order.local_indices)?,
    ))
}

#[pyfunction]
pub fn sort_asc<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "sort_asc")?;
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::sort_asc(off_s, sl));
        let (o, v) = pack_jagged(py, out)?;
        Ok((o, v.into_any()))
    })
}

#[pyfunction]
pub fn sort_desc<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "sort_desc")?;
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::sort_desc(off_s, sl));
        let (o, v) = pack_jagged(py, out)?;
        Ok((o, v.into_any()))
    })
}

#[pyfunction]
pub fn permute<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    order_offsets: &Bound<'py, PyAny>,
    local_indices: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let ord_off = extract_offsets(order_offsets, "order_offsets")?;
    let idx_in = IntInput::extract(local_indices, "local_indices")?;
    let off_s = off.as_slice();
    let ord_off_s = ord_off.as_slice();
    validate_offsets_len(off_s, vals.len(), "permute")?;
    validate_offsets_len(ord_off_s, idx_in.len(), "permute (order)")?;
    if events(off_s) != events(ord_off_s) {
        return Err(PyValueError::new_err(format!(
            "permute: event count mismatch ({} vs {})",
            events(off_s),
            events(ord_off_s)
        )));
    }
    let mut local_vec = Vec::with_capacity(idx_in.len());
    dispatch_int!(idx_in, |sl| {
        for (pos, &raw) in sl.iter().enumerate() {
            let u = raw.to_local_index().ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "permute: local_indices[{pos}] ({raw}) is negative or out of range"
                ))
            })?;
            local_vec.push(u);
        }
    });
    for ev in 0..events(off_s) {
        let ev_len = members(off_s, ev).len();
        for k in members(ord_off_s, ev) {
            if local_vec[k] >= ev_len {
                return Err(PyIndexError::new_err(format!(
                    "permute: local index {} out of bounds for event {ev} of length {ev_len}",
                    local_vec[k]
                )));
            }
        }
    }
    let order = Order {
        offsets: ord_off_s.to_vec(),
        local_indices: local_vec,
    };
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::permute(off_s, sl, &order));
        let (o, v) = pack_jagged(py, out)?;
        Ok((o, v.into_any()))
    })
}

#[pyfunction]
pub fn take_indices<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    pos_offsets: &Bound<'py, PyAny>,
    positions: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let off = extract_offsets(offsets, "offsets")?;
    let poff = extract_offsets(pos_offsets, "pos_offsets")?;
    let pos = IntInput::extract(positions, "positions")?;
    let off_s = off.as_slice();
    let poff_s = poff.as_slice();
    validate_offsets_len(poff_s, pos.len(), "take_indices (positions)")?;
    if events(off_s) != events(poff_s) {
        return Err(PyValueError::new_err(format!(
            "take_indices: event count mismatch ({} vs {})",
            events(off_s),
            events(poff_s)
        )));
    }
    let res = dispatch_int!(pos, |ps| py
        .detach(|| lists::take_indices(off_s, poff_s, ps)));
    pack_jagged_option_usize(py, res)
}

#[pyfunction]
pub fn take_values<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    pos_offsets: &Bound<'py, PyAny>,
    positions: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyAny>,
    Bound<'py, PyArray1<i64>>,
)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let poff = extract_offsets(pos_offsets, "pos_offsets")?;
    let pos = IntInput::extract(positions, "positions")?;
    let off_s = off.as_slice();
    let poff_s = poff.as_slice();
    validate_offsets_len(off_s, vals.len(), "take_values (values)")?;
    validate_offsets_len(poff_s, pos.len(), "take_values (positions)")?;
    if events(off_s) != events(poff_s) {
        return Err(PyValueError::new_err(format!(
            "take_values: event count mismatch ({} vs {})",
            events(off_s),
            events(poff_s)
        )));
    }
    dispatch_value!(vals, |vs| {
        let out = dispatch_int!(pos, |ps| py
            .detach(|| lists::take_values(off_s, vs, poff_s, ps)));
        let (o, v, idx) = pack_jagged_option(py, out)?;
        Ok((o, v.into_any(), idx))
    })
}

#[pyfunction]
pub fn take_values_or<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    pos_offsets: &Bound<'py, PyAny>,
    positions: &Bound<'py, PyAny>,
    fill: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let poff = extract_offsets(pos_offsets, "pos_offsets")?;
    let pos = IntInput::extract(positions, "positions")?;
    let off_s = off.as_slice();
    let poff_s = poff.as_slice();
    validate_offsets_len(off_s, vals.len(), "take_values_or (values)")?;
    validate_offsets_len(poff_s, pos.len(), "take_values_or (positions)")?;
    if events(off_s) != events(poff_s) {
        return Err(PyValueError::new_err(format!(
            "take_values_or: event count mismatch ({} vs {})",
            events(off_s),
            events(poff_s)
        )));
    }
    macro_rules! run_fill {
        ($vs:expr, $ty:ty) => {{
            let vs = $vs;
            let f: $ty = fill.extract()?;
            let out = dispatch_int!(pos, |ps| py
                .detach(|| lists::take_values_or(off_s, vs, poff_s, ps, f)));
            let (o, v) = pack_jagged(py, out)?;
            Ok((o, v.into_any()))
        }};
    }
    match &vals {
        ValueInput::F64(s) => run_fill!(s.as_slice(), f64),
        ValueInput::F32(s) => run_fill!(s.as_slice(), f32),
        ValueInput::I64(s) => run_fill!(s.as_slice(), i64),
        ValueInput::I32(s) => run_fill!(s.as_slice(), i32),
        ValueInput::I16(s) => run_fill!(s.as_slice(), i16),
        ValueInput::I8(s) => run_fill!(s.as_slice(), i8),
        ValueInput::U64(s) => run_fill!(s.as_slice(), u64),
        ValueInput::U32(s) => run_fill!(s.as_slice(), u32),
        ValueInput::U16(s) => run_fill!(s.as_slice(), u16),
        ValueInput::U8(s) => run_fill!(s.as_slice(), u8),
        ValueInput::Bool(s) => run_fill!(s.as_slice(), bool),
    }
}

#[pyfunction]
pub fn take_one<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    per_event_idx: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let idx = IntInput::extract(per_event_idx, "per_event_idx")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "take_one")?;
    if idx.len() != events(off_s) {
        return Err(PyValueError::new_err(format!(
            "take_one: per_event_idx length ({}) does not match event count ({})",
            idx.len(),
            events(off_s)
        )));
    }
    Ok(dispatch_value!(vals, |vs| {
        let out = dispatch_int!(idx, |is| py.detach(|| lists::take_one(off_s, vs, is)));
        let (v, opt) = pack_option_vec(py, out);
        (v.into_any(), opt)
    }))
}

fn extract_jagged_seq<'py>(
    items: &Bound<'py, PyAny>,
    fn_name: &str,
) -> PyResult<Vec<(Offsets<'py>, ValueInput<'py>)>> {
    let seq = items
        .extract::<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>>()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "{fn_name}: expected a sequence of (offsets, values) pairs"
            ))
        })?;
    let mut parsed = Vec::with_capacity(seq.len());
    for (i, (off_obj, val_obj)) in seq.iter().enumerate() {
        let off = extract_offsets(off_obj, &format!("{fn_name}[{i}].offsets"))?;
        let val = ValueInput::extract(val_obj, &format!("{fn_name}[{i}].values"))?;
        validate_offsets_len(off.as_slice(), val.len(), fn_name)?;
        parsed.push((off, val));
    }
    if let Some((_, first_v)) = parsed.first() {
        let tag = first_v.dtype_tag();
        if parsed.iter().any(|(_, v)| v.dtype_tag() != tag) {
            return Err(PyTypeError::new_err(format!(
                "{fn_name}: all input arrays must have the same dtype"
            )));
        }
    }
    Ok(parsed)
}

#[pyfunction]
pub fn join<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let parsed = extract_jagged_seq(items, "join")?;
    if parsed.is_empty() {
        return Ok((
            vec![0_i64].into_pyarray(py),
            Vec::<f64>::new().into_pyarray(py).into_any(),
        ));
    }
    let expected_events = parsed[0].0.events();
    for (i, (off, _)) in parsed.iter().enumerate() {
        if off.events() != expected_events {
            return Err(PyValueError::new_err(format!(
                "join: event count mismatch at item {i} ({} vs {expected_events})",
                off.events()
            )));
        }
    }
    macro_rules! run_join {
        ($variant:ident) => {{
            let slices: Vec<(&[usize], &_)> = parsed
                .iter()
                .map(|(o, v)| {
                    let ValueInput::$variant(s) = v else {
                        unreachable!()
                    };
                    (o.as_slice(), s.as_slice())
                })
                .collect();
            let out = py
                .detach(|| lists::join(&slices))
                .ok_or_else(|| PyValueError::new_err("join: event count mismatch"))?;
            let (o, v) = pack_jagged(py, out)?;
            Ok((o, v.into_any()))
        }};
    }
    match parsed[0].1 {
        ValueInput::F64(_) => run_join!(F64),
        ValueInput::F32(_) => run_join!(F32),
        ValueInput::I64(_) => run_join!(I64),
        ValueInput::I32(_) => run_join!(I32),
        ValueInput::I16(_) => run_join!(I16),
        ValueInput::I8(_) => run_join!(I8),
        ValueInput::U64(_) => run_join!(U64),
        ValueInput::U32(_) => run_join!(U32),
        ValueInput::U16(_) => run_join!(U16),
        ValueInput::U8(_) => run_join!(U8),
        ValueInput::Bool(_) => run_join!(Bool),
    }
}

#[pyfunction]
pub fn concat_events<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let parsed = extract_jagged_seq(items, "concat_events")?;
    if parsed.is_empty() {
        return Ok((
            vec![0_i64].into_pyarray(py),
            Vec::<f64>::new().into_pyarray(py).into_any(),
        ));
    }
    macro_rules! run_concat {
        ($variant:ident) => {{
            let slices: Vec<(&[usize], &_)> = parsed
                .iter()
                .map(|(o, v)| {
                    let ValueInput::$variant(s) = v else {
                        unreachable!()
                    };
                    (o.as_slice(), s.as_slice())
                })
                .collect();
            let out = py.detach(|| lists::concat_events(&slices));
            let (o, v) = pack_jagged(py, out)?;
            Ok((o, v.into_any()))
        }};
    }
    match parsed[0].1 {
        ValueInput::F64(_) => run_concat!(F64),
        ValueInput::F32(_) => run_concat!(F32),
        ValueInput::I64(_) => run_concat!(I64),
        ValueInput::I32(_) => run_concat!(I32),
        ValueInput::I16(_) => run_concat!(I16),
        ValueInput::I8(_) => run_concat!(I8),
        ValueInput::U64(_) => run_concat!(U64),
        ValueInput::U32(_) => run_concat!(U32),
        ValueInput::U16(_) => run_concat!(U16),
        ValueInput::U8(_) => run_concat!(U8),
        ValueInput::Bool(_) => run_concat!(Bool),
    }
}

#[pyfunction]
pub fn pairs<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let off = extract_offsets(offsets, "offsets")?;
    let off_s = off.as_slice();
    let res = py.detach(|| lists::pairs(off_s));
    Ok((
        usize_vec_to_i64(py, res.offsets)?,
        usize_vec_to_i64(py, res.first)?,
        usize_vec_to_i64(py, res.second)?,
    ))
}

#[pyfunction]
pub fn pair_count(py: Python<'_>, offsets: &Bound<'_, PyAny>) -> PyResult<usize> {
    let off = extract_offsets(offsets, "offsets")?;
    let off_s = off.as_slice();
    Ok(py.detach(|| lists::pair_count(off_s)))
}

#[pyfunction]
pub fn triplets<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let off = extract_offsets(offsets, "offsets")?;
    let off_s = off.as_slice();
    let res = py.detach(|| lists::triplets(off_s));
    Ok((
        usize_vec_to_i64(py, res.offsets)?,
        usize_vec_to_i64(py, res.first)?,
        usize_vec_to_i64(py, res.second)?,
        usize_vec_to_i64(py, res.third)?,
    ))
}

#[pyfunction]
pub fn triplet_count(py: Python<'_>, offsets: &Bound<'_, PyAny>) -> PyResult<usize> {
    let off = extract_offsets(offsets, "offsets")?;
    let off_s = off.as_slice();
    Ok(py.detach(|| lists::triplet_count(off_s)))
}

#[pyfunction]
pub fn cartesian<'py>(
    py: Python<'py>,
    a_offsets: &Bound<'py, PyAny>,
    b_offsets: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let ao = extract_offsets(a_offsets, "a_offsets")?;
    let bo = extract_offsets(b_offsets, "b_offsets")?;
    let (aos, bos) = (ao.as_slice(), bo.as_slice());
    if events(aos) != events(bos) {
        return Err(PyValueError::new_err(format!(
            "cartesian: event count mismatch ({} vs {})",
            events(aos),
            events(bos)
        )));
    }
    let res = py.detach(|| lists::cartesian(aos, bos));
    Ok((
        usize_vec_to_i64(py, res.offsets)?,
        usize_vec_to_i64(py, res.left)?,
        usize_vec_to_i64(py, res.right)?,
    ))
}

#[pyfunction]
pub fn cartesian_count(
    py: Python<'_>,
    a_offsets: &Bound<'_, PyAny>,
    b_offsets: &Bound<'_, PyAny>,
) -> PyResult<usize> {
    let ao = extract_offsets(a_offsets, "a_offsets")?;
    let bo = extract_offsets(b_offsets, "b_offsets")?;
    let (aos, bos) = (ao.as_slice(), bo.as_slice());
    if events(aos) != events(bos) {
        return Err(PyValueError::new_err(format!(
            "cartesian_count: event count mismatch ({} vs {})",
            events(aos),
            events(bos)
        )));
    }
    Ok(py.detach(|| lists::cartesian_count(aos, bos)))
}

type DisjointOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

#[pyfunction]
pub fn disjoint_pair_of_pairs<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
) -> PyResult<DisjointOut<'py>> {
    let off = extract_offsets(offsets, "offsets")?;
    let off_s = off.as_slice();
    let res = py.detach(|| lists::disjoint_pair_of_pairs(off_s));
    let n = res.values.len();
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    let mut c = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    for ([va, vb], [vc, vd]) in res.values {
        a.push(va as i64);
        b.push(vb as i64);
        c.push(vc as i64);
        d.push(vd as i64);
    }
    Ok((
        usize_vec_to_i64(py, res.offsets)?,
        a.into_pyarray(py),
        b.into_pyarray(py),
        c.into_pyarray(py),
        d.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn local_index<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let off_s = off.as_slice();
    let res = py.detach(|| lists::local_index(off_s));
    pack_jagged_usize(py, res)
}

#[pyfunction]
pub fn broadcast_event<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    event_values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyAny>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(event_values, "event_values")?;
    let off_s = off.as_slice();
    if vals.len() != events(off_s) {
        return Err(PyValueError::new_err(format!(
            "broadcast_event: event_values length ({}) does not match event count ({})",
            vals.len(),
            events(off_s)
        )));
    }
    dispatch_value!(vals, |sl| {
        let out = py.detach(|| lists::broadcast_event(off_s, sl));
        let (o, v) = pack_jagged(py, out)?;
        Ok((o, v.into_any()))
    })
}

#[pyfunction]
pub fn run_lengths<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "run_lengths")?;
    let res = dispatch_value!(vals, |sl| py.detach(|| lists::run_lengths(off_s, sl)));
    pack_jagged_usize(py, res)
}

#[pyfunction]
pub fn clip<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    min_val: f64,
    max_val: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = FloatInput::extract(values, "values")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| lists::clip_slice(sl, min_val, max_val))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| lists::clip_slice(sl, min_val, max_val))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (values, nan = 0.0, posinf = f64::MAX, neginf = f64::MIN))]
pub fn nan_to_num<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    nan: f64,
    posinf: f64,
    neginf: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = FloatInput::extract(values, "values")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| lists::nan_to_num(sl, nan, posinf, neginf))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| lists::nan_to_num(sl, nan, posinf, neginf))
        }
    };
    Ok(out.into_pyarray(py))
}

fn extract_i32_slice<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Slice1<'py, i32>> {
    let input = IntInput::extract(obj, name)?;
    match input {
        IntInput::I32(s) => Ok(s),
        IntInput::I16(s) => Ok(Slice1::Owned(
            s.as_slice().iter().map(|&v| v as i32).collect(),
        )),
        IntInput::I8(s) => Ok(Slice1::Owned(
            s.as_slice().iter().map(|&v| v as i32).collect(),
        )),
        IntInput::I64(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(i32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} exceeds int32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
        IntInput::U16(s) => Ok(Slice1::Owned(
            s.as_slice().iter().map(|&v| v as i32).collect(),
        )),
        IntInput::U8(s) => Ok(Slice1::Owned(
            s.as_slice().iter().map(|&v| v as i32).collect(),
        )),
        IntInput::U32(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(i32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} exceeds int32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
        IntInput::U64(s) => {
            let mut out = Vec::with_capacity(s.len());
            for &v in s.as_slice() {
                out.push(i32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("{name}: value {v} exceeds int32 range"))
                })?);
            }
            Ok(Slice1::Owned(out))
        }
    }
}

#[pyfunction]
pub fn distinct_parent<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    mother_idx: &Bound<'py, PyAny>,
    pdg_id: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let off = extract_offsets(offsets, "offsets")?;
    let mom = IntInput::extract(mother_idx, "mother_idx")?;
    let pdg = extract_i32_slice(pdg_id, "pdg_id")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, mom.len(), "distinct_parent (mother_idx)")?;
    validate_offsets_len(off_s, pdg.len(), "distinct_parent (pdg_id)")?;
    let pdg_s = pdg.as_slice();
    let res = dispatch_int!(mom, |ms| py
        .detach(|| lists::distinct_parent(off_s, ms, pdg_s)));
    pack_jagged_option_usize(py, res)
}

#[pyfunction]
#[pyo3(signature = (offsets, mother_idx, pdg_id, target_pdg, abs_pdg = false))]
pub fn has_ancestor<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    mother_idx: &Bound<'py, PyAny>,
    pdg_id: &Bound<'py, PyAny>,
    target_pdg: i32,
    abs_pdg: bool,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<bool>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let mom = IntInput::extract(mother_idx, "mother_idx")?;
    let pdg = extract_i32_slice(pdg_id, "pdg_id")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, mom.len(), "has_ancestor (mother_idx)")?;
    validate_offsets_len(off_s, pdg.len(), "has_ancestor (pdg_id)")?;
    let pdg_s = pdg.as_slice();
    let res = dispatch_int!(mom, |ms| py
        .detach(|| lists::has_ancestor(off_s, ms, pdg_s, target_pdg, abs_pdg)));
    pack_jagged(py, res)
}

#[pyfunction]
pub fn children<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    mother_idx: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let off = extract_offsets(offsets, "offsets")?;
    let mom = IntInput::extract(mother_idx, "mother_idx")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, mom.len(), "children")?;
    let res = dispatch_int!(mom, |ms| py.detach(|| lists::children(off_s, ms)));
    let outer_off = usize_vec_to_i64(py, res.offsets)?;
    let n_particles = res.values.len();
    let total_children: usize = res.values.iter().map(Vec::len).sum();
    let mut inner_off = Vec::with_capacity(n_particles + 1);
    let mut flat = Vec::with_capacity(total_children);
    inner_off.push(0_i64);
    for child_list in res.values {
        for c in child_list {
            flat.push(c as i64);
        }
        inner_off.push(flat.len() as i64);
    }
    Ok((outer_off, inner_off.into_pyarray(py), flat.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(counts, m)?)?;
    m.add_function(wrap_pyfunction!(counts_to_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(filter, m)?)?;
    m.add_function(wrap_pyfunction!(filter_events, m)?)?;
    m.add_function(wrap_pyfunction!(slice_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(firsts, m)?)?;
    m.add_function(wrap_pyfunction!(nth, m)?)?;
    m.add_function(wrap_pyfunction!(pad_none, m)?)?;
    m.add_function(wrap_pyfunction!(argsort_asc, m)?)?;
    m.add_function(wrap_pyfunction!(argsort_desc, m)?)?;
    m.add_function(wrap_pyfunction!(sort_asc, m)?)?;
    m.add_function(wrap_pyfunction!(sort_desc, m)?)?;
    m.add_function(wrap_pyfunction!(permute, m)?)?;
    m.add_function(wrap_pyfunction!(take_indices, m)?)?;
    m.add_function(wrap_pyfunction!(take_values, m)?)?;
    m.add_function(wrap_pyfunction!(take_values_or, m)?)?;
    m.add_function(wrap_pyfunction!(take_one, m)?)?;
    m.add_function(wrap_pyfunction!(join, m)?)?;
    m.add_function(wrap_pyfunction!(concat_events, m)?)?;
    m.add_function(wrap_pyfunction!(pairs, m)?)?;
    m.add_function(wrap_pyfunction!(pair_count, m)?)?;
    m.add_function(wrap_pyfunction!(triplets, m)?)?;
    m.add_function(wrap_pyfunction!(triplet_count, m)?)?;
    m.add_function(wrap_pyfunction!(cartesian, m)?)?;
    m.add_function(wrap_pyfunction!(cartesian_count, m)?)?;
    m.add_function(wrap_pyfunction!(disjoint_pair_of_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(local_index, m)?)?;
    m.add_function(wrap_pyfunction!(broadcast_event, m)?)?;
    m.add_function(wrap_pyfunction!(run_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(clip, m)?)?;
    m.add_function(wrap_pyfunction!(nan_to_num, m)?)?;
    m.add_function(wrap_pyfunction!(distinct_parent, m)?)?;
    m.add_function(wrap_pyfunction!(has_ancestor, m)?)?;
    m.add_function(wrap_pyfunction!(children, m)?)?;
    Ok(())
}
