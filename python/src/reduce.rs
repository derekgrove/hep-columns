use hep_columns::{events, members, reduce};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert::{
    extract_offsets, pack_option_usize, pack_option_vec, usize_vec_to_i64, validate_offsets_len,
    FloatInput, IntInput, Slice1, ValueInput,
};
use crate::dispatch_value;

#[pyfunction]
pub fn sum<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "sum")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum(off_s, sl))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn sum_int<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = IntInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "sum_int")?;
    let out = match &vals {
        IntInput::I64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum_int(off_s, sl))
        }
        IntInput::I32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum_int(off_s, sl))
        }
        IntInput::I16(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum_int(off_s, sl))
        }
        IntInput::I8(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum_int(off_s, sl))
        }
        IntInput::U32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum_int(off_s, sl))
        }
        IntInput::U16(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum_int(off_s, sl))
        }
        IntInput::U8(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::sum_int(off_s, sl))
        }
        IntInput::U64(s) => {
            let sl = s.as_slice();
            let res: Result<Vec<i64>, String> = py.detach(|| {
                let n = events(off_s);
                let mut acc_out = Vec::with_capacity(n);
                for ev in 0..n {
                    let mut acc = 0_i64;
                    for &v in &sl[members(off_s, ev)] {
                        let signed = i64::try_from(v)
                            .map_err(|_| format!("sum_int: u64 value {v} exceeds i64::MAX"))?;
                        acc = acc
                            .checked_add(signed)
                            .ok_or_else(|| "sum_int: i64 sum overflowed".to_string())?;
                    }
                    acc_out.push(acc);
                }
                Ok(acc_out)
            });
            res.map_err(PyValueError::new_err)?
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn prod<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "prod")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::prod(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::prod(off_s, sl))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn any<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = Slice1::<bool>::extract(values, "values")?;
    let off_s = off.as_slice();
    let val_s = vals.as_slice();
    validate_offsets_len(off_s, val_s.len(), "any")?;
    let out = py.detach(|| reduce::any(off_s, val_s));
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn all<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = Slice1::<bool>::extract(values, "values")?;
    let off_s = off.as_slice();
    let val_s = vals.as_slice();
    validate_offsets_len(off_s, val_s.len(), "all")?;
    let out = py.detach(|| reduce::all(off_s, val_s));
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn count_true<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = Slice1::<bool>::extract(values, "values")?;
    let off_s = off.as_slice();
    let val_s = vals.as_slice();
    validate_offsets_len(off_s, val_s.len(), "count_true")?;
    let out = py.detach(|| reduce::count_true(off_s, val_s));
    usize_vec_to_i64(py, out)
}

fn count_nonzero_eq<T: Copy + PartialEq + Default>(offsets: &[usize], sl: &[T]) -> Vec<usize> {
    let zero = T::default();
    let n = events(offsets);
    let mut res = Vec::with_capacity(n);
    for ev in 0..n {
        res.push(
            sl[members(offsets, ev)]
                .iter()
                .filter(|&&v| v != zero)
                .count(),
        );
    }
    res
}

#[pyfunction]
pub fn count_nonzero<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "count_nonzero")?;
    let out = match &vals {
        ValueInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::count_nonzero(off_s, sl))
        }
        ValueInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::count_nonzero(off_s, sl))
        }
        ValueInput::Bool(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::count_true(off_s, sl))
        }
        _ => dispatch_value!(vals, |sl| py.detach(|| count_nonzero_eq(off_s, sl))),
    };
    usize_vec_to_i64(py, out)
}

#[pyfunction]
pub fn min<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "min")?;
    Ok(dispatch_value!(vals, |sl| {
        let out = py.detach(|| reduce::min(off_s, sl));
        let (v, idx) = pack_option_vec(py, out);
        (v.into_any(), idx)
    }))
}

#[pyfunction]
pub fn max<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "max")?;
    Ok(dispatch_value!(vals, |sl| {
        let out = py.detach(|| reduce::max(off_s, sl));
        let (v, idx) = pack_option_vec(py, out);
        (v.into_any(), idx)
    }))
}

#[pyfunction]
pub fn nan_min<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "nan_min")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_min(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_min(off_s, sl))
        }
    };
    Ok(pack_option_vec(py, out))
}

#[pyfunction]
pub fn nan_max<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "nan_max")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_max(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_max(off_s, sl))
        }
    };
    Ok(pack_option_vec(py, out))
}

#[pyfunction]
pub fn argmin<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "argmin")?;
    let out = dispatch_value!(vals, |sl| py.detach(|| reduce::argmin(off_s, sl)));
    pack_option_usize(py, out)
}

#[pyfunction]
pub fn argmax<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = ValueInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "argmax")?;
    let out = dispatch_value!(vals, |sl| py.detach(|| reduce::argmax(off_s, sl)));
    pack_option_usize(py, out)
}

#[pyfunction]
pub fn nan_argmin<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "nan_argmin")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_argmin(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_argmin(off_s, sl))
        }
    };
    pack_option_usize(py, out)
}

#[pyfunction]
pub fn nan_argmax<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "nan_argmax")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_argmax(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::nan_argmax(off_s, sl))
        }
    };
    pack_option_usize(py, out)
}

#[pyfunction]
pub fn mean<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "mean")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::mean(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::mean(off_s, sl))
        }
    };
    Ok(pack_option_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (offsets, values, ddof = 0))]
pub fn var<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    ddof: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "var")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::var(off_s, sl, ddof))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::var(off_s, sl, ddof))
        }
    };
    Ok(pack_option_vec(py, out))
}

#[pyfunction(name = "std")]
#[pyo3(signature = (offsets, values, ddof = 0))]
pub fn std_dev<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    ddof: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "std")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::std(off_s, sl, ddof))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::std(off_s, sl, ddof))
        }
    };
    Ok(pack_option_vec(py, out))
}

#[pyfunction]
pub fn ptp<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let off = extract_offsets(offsets, "offsets")?;
    let vals = FloatInput::extract(values, "values")?;
    let off_s = off.as_slice();
    validate_offsets_len(off_s, vals.len(), "ptp")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::ptp(off_s, sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::ptp(off_s, sl))
        }
    };
    Ok(pack_option_vec(py, out))
}

#[pyfunction]
pub fn cumsum<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = FloatInput::extract(values, "values")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::cumsum(sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::cumsum(sl))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn diff<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = FloatInput::extract(values, "values")?;
    let out = match &vals {
        FloatInput::F64(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::diff(sl))
        }
        FloatInput::F32(s) => {
            let sl = s.as_slice();
            py.detach(|| reduce::diff(sl))
        }
    };
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn isin<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    test: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let vals = ValueInput::extract(values, "values")?;
    let tst = ValueInput::extract(test, "test")?;
    let out = match (&vals, &tst) {
        (ValueInput::F64(a), ValueInput::F64(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::F32(a), ValueInput::F32(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::I64(a), ValueInput::I64(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::I32(a), ValueInput::I32(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::I16(a), ValueInput::I16(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::I8(a), ValueInput::I8(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::U64(a), ValueInput::U64(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::U32(a), ValueInput::U32(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::U16(a), ValueInput::U16(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::U8(a), ValueInput::U8(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        (ValueInput::Bool(a), ValueInput::Bool(b)) => {
            let (a, b) = (a.as_slice(), b.as_slice());
            py.detach(|| reduce::isin(a, b))
        }
        _ => {
            return Err(PyValueError::new_err(
                "isin: values and test must have the same dtype",
            ));
        }
    };
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sum, m)?)?;
    m.add_function(wrap_pyfunction!(sum_int, m)?)?;
    m.add_function(wrap_pyfunction!(prod, m)?)?;
    m.add_function(wrap_pyfunction!(any, m)?)?;
    m.add_function(wrap_pyfunction!(all, m)?)?;
    m.add_function(wrap_pyfunction!(count_true, m)?)?;
    m.add_function(wrap_pyfunction!(count_nonzero, m)?)?;
    m.add_function(wrap_pyfunction!(min, m)?)?;
    m.add_function(wrap_pyfunction!(max, m)?)?;
    m.add_function(wrap_pyfunction!(nan_min, m)?)?;
    m.add_function(wrap_pyfunction!(nan_max, m)?)?;
    m.add_function(wrap_pyfunction!(argmin, m)?)?;
    m.add_function(wrap_pyfunction!(argmax, m)?)?;
    m.add_function(wrap_pyfunction!(nan_argmin, m)?)?;
    m.add_function(wrap_pyfunction!(nan_argmax, m)?)?;
    m.add_function(wrap_pyfunction!(mean, m)?)?;
    m.add_function(wrap_pyfunction!(var, m)?)?;
    m.add_function(wrap_pyfunction!(std_dev, m)?)?;
    m.add_function(wrap_pyfunction!(ptp, m)?)?;
    m.add_function(wrap_pyfunction!(cumsum, m)?)?;
    m.add_function(wrap_pyfunction!(diff, m)?)?;
    m.add_function(wrap_pyfunction!(isin, m)?)?;
    Ok(())
}
