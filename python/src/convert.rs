use std::borrow::Cow;

use hep_columns::tables::Match;
use hep_columns::vectors::{Momentum, Transverse};
use hep_columns::Jagged;
use numpy::{
    dtype, Element, IntoPyArray, PyArray1, PyArrayDescrMethods, PyReadonlyArray1, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// A 1D NumPy buffer borrowed zero-copy when C-contiguous, or copied when strided.
pub enum Slice1<'py, T: Element> {
    Borrowed(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: Element + Copy> Slice1<'py, T> {
    pub fn from_readonly(arr: PyReadonlyArray1<'py, T>) -> Self {
        if arr.as_slice().is_ok() {
            Self::Borrowed(arr)
        } else {
            Self::Owned(arr.as_array().iter().copied().collect())
        }
    }

    pub fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let arr = obj
            .extract::<PyReadonlyArray1<'py, T>>()
            .map_err(|e| PyTypeError::new_err(format!("{name}: expected 1D NumPy array ({e})")))?;
        Ok(Self::from_readonly(arr))
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().expect("verified contiguous"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Validated non-negative, monotonically non-decreasing jagged offsets.
pub enum Offsets<'py> {
    Borrowed(PyReadonlyArray1<'py, usize>),
    Owned(Vec<usize>),
}

impl<'py> Offsets<'py> {
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().expect("verified contiguous"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }

    #[inline]
    pub fn events(&self) -> usize {
        hep_columns::events(self.as_slice())
    }
}

fn check_monotonic_usize(slice: &[usize], name: &str) -> PyResult<()> {
    if slice.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{name}: offsets array must have at least 1 entry"
        )));
    }
    for (event, pair) in slice.windows(2).enumerate() {
        if pair[0] > pair[1] {
            return Err(PyValueError::new_err(format!(
                "{name}: non-monotonic offsets at event {event}: start {} > end {}",
                pair[0], pair[1]
            )));
        }
    }
    Ok(())
}

fn convert_signed_offsets<I: Copy + PartialOrd + TryInto<usize> + std::fmt::Display>(
    iter: impl ExactSizeIterator<Item = I>,
    name: &str,
) -> PyResult<Vec<usize>> {
    if iter.len() == 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: offsets array must have at least 1 entry"
        )));
    }
    let mut out = Vec::with_capacity(iter.len());
    let mut prev = 0usize;
    for (idx, val) in iter.enumerate() {
        let u = val.try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "{name}: offset at position {idx} ({val}) is negative or out of range"
            ))
        })?;
        if idx > 0 && u < prev {
            return Err(PyValueError::new_err(format!(
                "{name}: non-monotonic offsets at event {}: start {prev} > end {u}",
                idx - 1
            )));
        }
        prev = u;
        out.push(u);
    }
    Ok(out)
}

/// Extracts and validates a 1D integer NumPy array of jagged offsets (`i64`, `i32`, `u64`, `u32`,
/// `usize`, `isize`). Borrows zero-copy when the input is contiguous `usize` (`uint64` on 64-bit).
pub fn extract_offsets<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Offsets<'py>> {
    let py = obj.py();
    let untyped = obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected a 1D integer NumPy array")))?;
    if untyped.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected 1D offsets array, got {}D",
            untyped.ndim()
        )));
    }
    let dt = untyped.dtype();
    if dt.is_equiv_to(&dtype::<i64>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, i64>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_signed_offsets(s.iter().copied(), name)?
        } else {
            convert_signed_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<i32>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, i32>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_signed_offsets(s.iter().copied(), name)?
        } else {
            convert_signed_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<usize>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, usize>>()?;
        if let Ok(s) = arr.as_slice() {
            check_monotonic_usize(s, name)?;
            Ok(Offsets::Borrowed(arr))
        } else {
            let out: Vec<usize> = arr.as_array().iter().copied().collect();
            check_monotonic_usize(&out, name)?;
            Ok(Offsets::Owned(out))
        }
    } else if dt.is_equiv_to(&dtype::<u64>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, u64>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_signed_offsets(s.iter().copied(), name)?
        } else {
            convert_signed_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<u32>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, u32>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_signed_offsets(s.iter().copied(), name)?
        } else {
            convert_signed_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<isize>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, isize>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_signed_offsets(s.iter().copied(), name)?
        } else {
            convert_signed_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else {
        Err(PyTypeError::new_err(format!(
            "{name}: unsupported offsets dtype (expected int64, int32, uint64, or uint32)"
        )))
    }
}

/// Validates that `offsets` is non-empty, monotonic, and bounded by `values_len`.
pub fn validate_offsets_len(offsets: &[usize], values_len: usize, context: &str) -> PyResult<()> {
    hep_columns::validate_offsets(offsets, values_len)
        .map_err(|e| PyValueError::new_err(format!("{context}: {e}")))
}

/// Converts a `Vec<usize>` to a NumPy `int64` array, rejecting values above `i64::MAX`.
pub fn usize_vec_to_i64<'py>(
    py: Python<'py>,
    values: Vec<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut out = Vec::with_capacity(values.len());
    for v in values {
        let signed = i64::try_from(v)
            .map_err(|_| PyValueError::new_err(format!("index/offset {v} exceeds int64 range")))?;
        out.push(signed);
    }
    Ok(out.into_pyarray(py))
}

/// Floating-point 1D NumPy input (`f64` or `f32`, zero-copy when contiguous).
pub enum FloatInput<'py> {
    F64(Slice1<'py, f64>),
    F32(Slice1<'py, f32>),
}

impl<'py> FloatInput<'py> {
    pub fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let py = obj.py();
        let untyped = obj.cast::<PyUntypedArray>().map_err(|_| {
            PyTypeError::new_err(format!("{name}: expected a 1D numeric NumPy array"))
        })?;
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected 1D array, got {}D",
                untyped.ndim()
            )));
        }
        let dt = untyped.dtype();
        if dt.is_equiv_to(&dtype::<f64>(py)) {
            Ok(Self::F64(Slice1::from_readonly(
                obj.extract::<PyReadonlyArray1<'py, f64>>()?,
            )))
        } else if dt.is_equiv_to(&dtype::<f32>(py)) {
            Ok(Self::F32(Slice1::from_readonly(
                obj.extract::<PyReadonlyArray1<'py, f32>>()?,
            )))
        } else if dt.is_equiv_to(&dtype::<i64>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, i64>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<i32>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, i32>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<i16>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, i16>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<i8>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, i8>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<u64>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, u64>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<u32>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, u32>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<u16>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, u16>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<u8>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, u8>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else {
            Err(PyTypeError::new_err(format!(
                "{name}: expected float32, float64, or integer 1D NumPy array"
            )))
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(s) => s.len(),
            Self::F32(s) => s.len(),
        }
    }

    /// Borrows `f64` zero-copy or widens `f32` to `Vec<f64>` (for mixed-precision fallbacks).
    pub fn to_f64_cow(&self) -> Cow<'_, [f64]> {
        match self {
            Self::F64(s) => Cow::Borrowed(s.as_slice()),
            Self::F32(s) => Cow::Owned(s.as_slice().iter().map(|&x| x as f64).collect()),
        }
    }
}

/// Narrow/wide integer 1D NumPy input for `BitInt` and `IndexValue` operations.
pub enum IntInput<'py> {
    I64(Slice1<'py, i64>),
    I32(Slice1<'py, i32>),
    I16(Slice1<'py, i16>),
    I8(Slice1<'py, i8>),
    U64(Slice1<'py, u64>),
    U32(Slice1<'py, u32>),
    U16(Slice1<'py, u16>),
    U8(Slice1<'py, u8>),
}

impl<'py> IntInput<'py> {
    pub fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let py = obj.py();
        let untyped = obj.cast::<PyUntypedArray>().map_err(|_| {
            PyTypeError::new_err(format!("{name}: expected a 1D integer NumPy array"))
        })?;
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected 1D array, got {}D",
                untyped.ndim()
            )));
        }
        let dt = untyped.dtype();
        if dt.is_equiv_to(&dtype::<i64>(py)) {
            Ok(Self::I64(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<i32>(py)) {
            Ok(Self::I32(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<i16>(py)) {
            Ok(Self::I16(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<i8>(py)) {
            Ok(Self::I8(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u64>(py)) {
            Ok(Self::U64(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u32>(py)) {
            Ok(Self::U32(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u16>(py)) {
            Ok(Self::U16(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u8>(py)) {
            Ok(Self::U8(Slice1::from_readonly(obj.extract()?)))
        } else {
            Err(PyTypeError::new_err(format!(
                "{name}: expected 1D integer NumPy array (i8..i64 or u8..u64)"
            )))
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::I64(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::I16(s) => s.len(),
            Self::I8(s) => s.len(),
            Self::U64(s) => s.len(),
            Self::U32(s) => s.len(),
            Self::U16(s) => s.len(),
            Self::U8(s) => s.len(),
        }
    }
}

/// Generic 1D NumPy value input covering all 11 scalar NanoAOD/NumPy dtypes.
pub enum ValueInput<'py> {
    F64(Slice1<'py, f64>),
    F32(Slice1<'py, f32>),
    I64(Slice1<'py, i64>),
    I32(Slice1<'py, i32>),
    I16(Slice1<'py, i16>),
    I8(Slice1<'py, i8>),
    U64(Slice1<'py, u64>),
    U32(Slice1<'py, u32>),
    U16(Slice1<'py, u16>),
    U8(Slice1<'py, u8>),
    Bool(Slice1<'py, bool>),
}

impl<'py> ValueInput<'py> {
    pub fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let py = obj.py();
        let untyped = obj
            .cast::<PyUntypedArray>()
            .map_err(|_| PyTypeError::new_err(format!("{name}: expected a 1D NumPy array")))?;
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected 1D array, got {}D",
                untyped.ndim()
            )));
        }
        let dt = untyped.dtype();
        if dt.is_equiv_to(&dtype::<f64>(py)) {
            Ok(Self::F64(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<f32>(py)) {
            Ok(Self::F32(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<i64>(py)) {
            Ok(Self::I64(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<i32>(py)) {
            Ok(Self::I32(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<i16>(py)) {
            Ok(Self::I16(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<i8>(py)) {
            Ok(Self::I8(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u64>(py)) {
            Ok(Self::U64(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u32>(py)) {
            Ok(Self::U32(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u16>(py)) {
            Ok(Self::U16(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<u8>(py)) {
            Ok(Self::U8(Slice1::from_readonly(obj.extract()?)))
        } else if dt.is_equiv_to(&dtype::<bool>(py)) {
            Ok(Self::Bool(Slice1::from_readonly(obj.extract()?)))
        } else {
            Err(PyTypeError::new_err(format!(
                "{name}: unsupported NumPy dtype (expected f64, f32, i8..i64, u8..u64, or bool)"
            )))
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(s) => s.len(),
            Self::F32(s) => s.len(),
            Self::I64(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::I16(s) => s.len(),
            Self::I8(s) => s.len(),
            Self::U64(s) => s.len(),
            Self::U32(s) => s.len(),
            Self::U16(s) => s.len(),
            Self::U8(s) => s.len(),
            Self::Bool(s) => s.len(),
        }
    }

    pub fn dtype_tag(&self) -> u8 {
        match self {
            Self::F64(_) => 0,
            Self::F32(_) => 1,
            Self::I64(_) => 2,
            Self::I32(_) => 3,
            Self::I16(_) => 4,
            Self::I8(_) => 5,
            Self::U64(_) => 6,
            Self::U32(_) => 7,
            Self::U16(_) => 8,
            Self::U8(_) => 9,
            Self::Bool(_) => 10,
        }
    }
}

#[macro_export]
macro_rules! dispatch_int {
    ($input:expr, |$slice:ident| $body:expr) => {
        match $input {
            $crate::convert::IntInput::I64(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::IntInput::I32(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::IntInput::I16(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::IntInput::I8(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::IntInput::U64(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::IntInput::U32(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::IntInput::U16(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::IntInput::U8(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
        }
    };
}

#[macro_export]
macro_rules! dispatch_value {
    ($input:expr, |$slice:ident| $body:expr) => {
        match $input {
            $crate::convert::ValueInput::F64(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::F32(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::I64(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::I32(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::I16(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::I8(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::U64(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::U32(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::U16(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::U8(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
            $crate::convert::ValueInput::Bool(ref _s) => {
                let $slice = _s.as_slice();
                $body
            }
        }
    };
}

/// Packs `Vec<Option<T>>` into `(values, opt_idx)` where `opt_idx[i] = i` when `Some` and `-1`
/// when `None` — directly usable by Awkward `IndexedOptionArray` zero-copy and PyArrow `mask`.
pub fn pack_option_vec<'py, T: Element + Default>(
    py: Python<'py>,
    data: Vec<Option<T>>,
) -> (Bound<'py, PyArray1<T>>, Bound<'py, PyArray1<i64>>) {
    let n = data.len();
    let mut vals = Vec::with_capacity(n);
    let mut opt_idx = Vec::with_capacity(n);
    for (i, item) in data.into_iter().enumerate() {
        match item {
            Some(v) => {
                vals.push(v);
                opt_idx.push(i as i64);
            }
            None => {
                vals.push(T::default());
                opt_idx.push(-1);
            }
        }
    }
    (vals.into_pyarray(py), opt_idx.into_pyarray(py))
}

/// Packs `Vec<Option<usize>>` into `(indices, opt_idx)` where `None` slots hold `-1` in both.
pub fn pack_option_usize<'py>(
    py: Python<'py>,
    data: Vec<Option<usize>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let n = data.len();
    let mut vals = Vec::with_capacity(n);
    let mut opt_idx = Vec::with_capacity(n);
    for (i, item) in data.into_iter().enumerate() {
        match item {
            Some(v) => {
                let signed = i64::try_from(v)
                    .map_err(|_| PyValueError::new_err(format!("index {v} exceeds int64 range")))?;
                vals.push(signed);
                opt_idx.push(i as i64);
            }
            None => {
                vals.push(-1);
                opt_idx.push(-1);
            }
        }
    }
    Ok((vals.into_pyarray(py), opt_idx.into_pyarray(py)))
}

/// Packs `Jagged<T>` into `(offsets, values)`.
pub fn pack_jagged<'py, T: Element>(
    py: Python<'py>,
    jagged: Jagged<T>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<T>>)> {
    let offsets = usize_vec_to_i64(py, jagged.offsets)?;
    Ok((offsets, jagged.values.into_pyarray(py)))
}

/// Packs `Jagged<usize>` into `(offsets, values)` as `int64` arrays.
pub fn pack_jagged_usize<'py>(
    py: Python<'py>,
    jagged: Jagged<usize>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let offsets = usize_vec_to_i64(py, jagged.offsets)?;
    let values = usize_vec_to_i64(py, jagged.values)?;
    Ok((offsets, values))
}

/// Packs `Jagged<Option<T>>` into `(offsets, values, opt_idx)`.
pub fn pack_jagged_option<'py, T: Element + Default>(
    py: Python<'py>,
    jagged: Jagged<Option<T>>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<T>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let offsets = usize_vec_to_i64(py, jagged.offsets)?;
    let (vals, opt_idx) = pack_option_vec(py, jagged.values);
    Ok((offsets, vals, opt_idx))
}

/// Packs `Jagged<Option<usize>>` into `(offsets, indices_with_neg1, opt_idx)`.
pub fn pack_jagged_option_usize<'py>(
    py: Python<'py>,
    jagged: Jagged<Option<usize>>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let offsets = usize_vec_to_i64(py, jagged.offsets)?;
    let (vals, opt_idx) = pack_option_usize(py, jagged.values)?;
    Ok((offsets, vals, opt_idx))
}

/// Packs `Jagged<Option<Match>>` into `(offsets, index, delta_r, opt_idx)`.
pub fn pack_jagged_match<'py>(
    py: Python<'py>,
    jagged: Jagged<Option<Match>>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let offsets = usize_vec_to_i64(py, jagged.offsets)?;
    let n = jagged.values.len();
    let mut indices = Vec::with_capacity(n);
    let mut drs = Vec::with_capacity(n);
    let mut opt_idx = Vec::with_capacity(n);
    for (i, item) in jagged.values.into_iter().enumerate() {
        match item {
            Some(m) => {
                let signed = i64::try_from(m.index).map_err(|_| {
                    PyValueError::new_err(format!("match index {} exceeds int64 range", m.index))
                })?;
                indices.push(signed);
                drs.push(m.delta_r);
                opt_idx.push(i as i64);
            }
            None => {
                indices.push(-1);
                drs.push(f64::NAN);
                opt_idx.push(-1);
            }
        }
    }
    Ok((
        offsets,
        indices.into_pyarray(py),
        drs.into_pyarray(py),
        opt_idx.into_pyarray(py),
    ))
}

/// Unpacks a `Vec<Momentum>` into four contiguous `float64` arrays `(px, py, pz, e)`.
pub fn pack_momenta<'py>(
    py: Python<'py>,
    momenta: Vec<Momentum>,
) -> (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
) {
    let n = momenta.len();
    let mut px = Vec::with_capacity(n);
    let mut py_vec = Vec::with_capacity(n);
    let mut pz = Vec::with_capacity(n);
    let mut e = Vec::with_capacity(n);
    for m in momenta {
        px.push(m.px);
        py_vec.push(m.py);
        pz.push(m.pz);
        e.push(m.e);
    }
    (
        px.into_pyarray(py),
        py_vec.into_pyarray(py),
        pz.into_pyarray(py),
        e.into_pyarray(py),
    )
}

/// Unpacks a `Vec<Transverse>` into two contiguous `float64` arrays `(px, py)`.
pub fn pack_transverse<'py>(
    py: Python<'py>,
    transverse: Vec<Transverse>,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let n = transverse.len();
    let mut px = Vec::with_capacity(n);
    let mut py_vec = Vec::with_capacity(n);
    for t in transverse {
        px.push(t.px);
        py_vec.push(t.py);
    }
    (px.into_pyarray(py), py_vec.into_pyarray(py))
}

/// Checks that two slices have the same length, returning `ValueError` otherwise.
pub fn check_same_len(a: usize, b: usize, context: &str, left: &str, right: &str) -> PyResult<()> {
    if a != b {
        return Err(PyValueError::new_err(format!(
            "{context}: {left} length ({a}) does not match {right} length ({b})"
        )));
    }
    Ok(())
}
