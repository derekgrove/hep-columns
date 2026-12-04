use hep_columns::{bits, BitInt};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::convert::IntInput;
use crate::dispatch_int;

/// Extracts a Python integer mask for signed type `$s` accepting both signed `$s` and raw
/// unsigned `$u` bitmasks (e.g. `1 << 15` for `i16` `GenPart_statusFlags`).
macro_rules! extract_signed_mask {
    ($mask:expr, $s:ty, $u:ty) => {
        match $mask.extract::<$s>() {
            Ok(v) => Ok::<$s, PyErr>(v),
            Err(_) => $mask.extract::<$u>().map(|u| u as $s),
        }
    };
}

macro_rules! dispatch_bit_mask {
    ($py:expr, $input:expr, $mask:expr, $op:ident) => {
        match $input {
            IntInput::I64(ref s) => {
                let m: i64 = extract_signed_mask!($mask, i64, u64)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
            IntInput::I32(ref s) => {
                let m: i32 = extract_signed_mask!($mask, i32, u32)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
            IntInput::I16(ref s) => {
                let m: i16 = extract_signed_mask!($mask, i16, u16)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
            IntInput::I8(ref s) => {
                let m: i8 = extract_signed_mask!($mask, i8, u8)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
            IntInput::U64(ref s) => {
                let m: u64 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
            IntInput::U32(ref s) => {
                let m: u32 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
            IntInput::U16(ref s) => {
                let m: u16 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
            IntInput::U8(ref s) => {
                let m: u8 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py).into_any()
            }
        }
    };
}

macro_rules! dispatch_bit_mask_bool {
    ($py:expr, $input:expr, $mask:expr, $op:ident) => {
        match $input {
            IntInput::I64(ref s) => {
                let m: i64 = extract_signed_mask!($mask, i64, u64)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
            IntInput::I32(ref s) => {
                let m: i32 = extract_signed_mask!($mask, i32, u32)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
            IntInput::I16(ref s) => {
                let m: i16 = extract_signed_mask!($mask, i16, u16)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
            IntInput::I8(ref s) => {
                let m: i8 = extract_signed_mask!($mask, i8, u8)?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
            IntInput::U64(ref s) => {
                let m: u64 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
            IntInput::U32(ref s) => {
                let m: u32 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
            IntInput::U16(ref s) => {
                let m: u16 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
            IntInput::U8(ref s) => {
                let m: u8 = $mask.extract()?;
                let sl = s.as_slice();
                $py.detach(|| bits::$op(sl, m)).into_pyarray($py)
            }
        }
    };
}

#[pyfunction]
pub fn has_bit<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    bit: u32,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let input = IntInput::extract(values, "values")?;
    let out = dispatch_int!(input, |s| py.detach(|| bits::has_bit_slice(s, bit)));
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn has_all_bits<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_bit_mask_bool!(py, input, mask, has_all_bits_slice))
}

#[pyfunction]
pub fn has_any_bits<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_bit_mask_bool!(py, input, mask, has_any_bits_slice))
}

#[pyfunction]
pub fn extract_bits<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    shift: u32,
    width: u32,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let input = IntInput::extract(values, "values")?;
    let out = dispatch_int!(input, |s| py
        .detach(|| bits::extract_bits_slice(s, shift, width)));
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn bit_and<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_bit_mask!(py, input, mask, bit_and_slice))
}

#[pyfunction]
pub fn bit_or<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_bit_mask!(py, input, mask, bit_or_slice))
}

#[pyfunction]
pub fn bit_xor<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_bit_mask!(py, input, mask, bit_xor_slice))
}

#[pyfunction]
pub fn bit_not<'py>(py: Python<'py>, values: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_int!(input, |s| py
        .detach(|| bits::bit_not_slice(s))
        .into_pyarray(py)
        .into_any()))
}

#[pyfunction]
pub fn shift_left<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    places: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_int!(input, |s| py
        .detach(|| bits::shift_left_slice(s, places))
        .into_pyarray(py)
        .into_any()))
}

#[pyfunction]
pub fn shift_right<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    places: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let input = IntInput::extract(values, "values")?;
    Ok(dispatch_int!(input, |s| py
        .detach(|| bits::shift_right_slice(s, places))
        .into_pyarray(py)
        .into_any()))
}

#[pyfunction]
pub fn popcount<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let input = IntInput::extract(values, "values")?;
    let out = dispatch_int!(input, |s| py.detach(|| {
        s.iter()
            .map(|&v| bits::popcount(v.to_u64_bits()))
            .collect::<Vec<u32>>()
    }));
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(has_bit, m)?)?;
    m.add_function(wrap_pyfunction!(has_all_bits, m)?)?;
    m.add_function(wrap_pyfunction!(has_any_bits, m)?)?;
    m.add_function(wrap_pyfunction!(extract_bits, m)?)?;
    m.add_function(wrap_pyfunction!(bit_and, m)?)?;
    m.add_function(wrap_pyfunction!(bit_or, m)?)?;
    m.add_function(wrap_pyfunction!(bit_xor, m)?)?;
    m.add_function(wrap_pyfunction!(bit_not, m)?)?;
    m.add_function(wrap_pyfunction!(shift_left, m)?)?;
    m.add_function(wrap_pyfunction!(shift_right, m)?)?;
    m.add_function(wrap_pyfunction!(popcount, m)?)?;
    Ok(())
}
