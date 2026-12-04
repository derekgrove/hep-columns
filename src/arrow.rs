//! Optional Apache Arrow integration (`arrow-array`, `arrow-buffer`, `arrow-schema` 60) for
//! converting flat and jagged HEP columns to and from Arrow arrays in pure safe Rust.
//!
//! All conversions validate nullability, data types, and offset invariants without `unsafe` code:
//!
//! - Flat primitive columns can be borrowed zero-copy via [`primitive_values`] when
//!   `null_count() == 0`, or copied with [`from_primitive_array`] /
//!   [`from_primitive_array_nullable`].
//! - Jagged Arrow [`ListArray`] (`i32` offsets) and [`LargeListArray`] (`i64` offsets) inputs
//!   support zero-copy Arrow slicing where `offsets[0] > 0`: [`from_list_array`],
//!   [`from_large_list_array`], and their `_nullable` / `_bool` counterparts rebase returned
//!   [`Jagged`] offsets to start at `0` and copy only the active value slice.
//! - Exporting a [`JaggedSlice`] via [`to_list_array`], [`to_large_list_array`], and their
//!   `_nullable` / `_bool` counterparts likewise rebases sliced views (`offsets[0] > 0`) to start
//!   at `0` and copies only active elements.
//!
//! ```
//! use arrow_array::types::Float32Type;
//! use hep_columns::arrow::{from_list_array, to_list_array};
//! use hep_columns::{Jagged, JaggedSlice};
//!
//! let jagged = Jagged {
//!     offsets: vec![0, 2, 2, 3],
//!     values: vec![45.0_f32, 30.0, 60.0],
//! };
//! let list = to_list_array::<Float32Type>(jagged.as_slice()).unwrap();
//! let roundtrip = from_list_array::<Float32Type>(&list).unwrap();
//! assert_eq!(roundtrip, jagged);
//!
//! // Sliced Arrow ListArrays (offsets[0] > 0) rebase cleanly to 0.
//! let sliced = list.slice(1, 2);
//! let sub = from_list_array::<Float32Type>(&sliced).unwrap();
//! assert_eq!(sub.offsets, [0, 0, 1]);
//! assert_eq!(sub.values, [60.0_f32]);
//! assert_eq!(sub.as_slice(), JaggedSlice::new(&jagged.offsets, &jagged.values).slice_events(1..3));
//! ```

use std::fmt;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, LargeListArray, ListArray, PrimitiveArray,
};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field};

use crate::{Jagged, JaggedSlice};

/// Error returned when converting between Apache Arrow arrays and `hep-columns` layouts.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArrowColumnError {
    /// An outer list entry (event) in a [`ListArray`] or [`LargeListArray`] is null.
    NullListEntry {
        /// Zero-based event index where the null list entry occurred.
        event: usize,
    },
    /// An element value is null in a non-nullable conversion.
    NullValue {
        /// Zero-based index of the first null element within the converted values.
        index: usize,
    },
    /// An Arrow offset buffer contains a negative offset.
    NegativeOffset {
        /// Zero-based position in the offset buffer.
        index: usize,
        /// Negative offset value.
        value: i64,
    },
    /// An event's start offset exceeds its end offset (`offsets[event] > offsets[event + 1]`).
    NonMonotonicOffset {
        /// Zero-based event index where monotonicity failed.
        event: usize,
        /// Start offset `offsets[event]`.
        start: usize,
        /// End offset `offsets[event + 1]`.
        end: usize,
    },
    /// A rebased offset exceeds the representable range of the target Arrow offset type.
    OffsetOverflow {
        /// Offset value that overflowed.
        offset: usize,
    },
    /// The Arrow child values array has a different [`DataType`] than requested.
    TypeMismatch {
        /// Expected Arrow data type.
        expected: String,
        /// Actual Arrow data type found on the array.
        actual: String,
    },
    /// Arrow offsets failed structural validation or construction.
    InvalidOffsets {
        /// Human-readable description of the offset error.
        reason: String,
    },
}

impl fmt::Display for ArrowColumnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullListEntry { event } => {
                write!(f, "null Arrow list entry at event {event}")
            }
            Self::NullValue { index } => {
                write!(
                    f,
                    "null Arrow value at index {index} in non-nullable conversion"
                )
            }
            Self::NegativeOffset { index, value } => {
                write!(f, "negative Arrow offset {value} at index {index}")
            }
            Self::NonMonotonicOffset { event, start, end } => write!(
                f,
                "non-monotonic Arrow offsets at event {event}: start {start} > end {end}"
            ),
            Self::OffsetOverflow { offset } => {
                write!(f, "Arrow offset {offset} overflows target offset type")
            }
            Self::TypeMismatch { expected, actual } => write!(
                f,
                "Arrow column type mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidOffsets { reason } => {
                write!(f, "invalid Arrow offsets: {reason}")
            }
        }
    }
}

impl std::error::Error for ArrowColumnError {}

#[inline]
fn first_null_index(nulls: Option<&NullBuffer>) -> Option<usize> {
    let nulls = nulls?;
    if nulls.null_count() == 0 {
        return None;
    }
    (0..nulls.len()).find(|&i| nulls.is_null(i))
}

fn convert_offsets_i32_slice(raw: &[i32]) -> Result<Vec<usize>, ArrowColumnError> {
    if raw.is_empty() {
        return Err(ArrowColumnError::InvalidOffsets {
            reason: "offsets buffer is empty (must have at least 1 entry)".to_string(),
        });
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut prev = 0usize;
    for (index, &offset) in raw.iter().enumerate() {
        if offset < 0 {
            return Err(ArrowColumnError::NegativeOffset {
                index,
                value: i64::from(offset),
            });
        }
        let val = usize::try_from(offset).map_err(|_| ArrowColumnError::InvalidOffsets {
            reason: format!("offset {offset} at index {index} exceeds usize::MAX"),
        })?;
        if index > 0 && prev > val {
            return Err(ArrowColumnError::NonMonotonicOffset {
                event: index - 1,
                start: prev,
                end: val,
            });
        }
        prev = val;
        out.push(val);
    }
    Ok(out)
}

fn convert_offsets_i64_slice(raw: &[i64]) -> Result<Vec<usize>, ArrowColumnError> {
    if raw.is_empty() {
        return Err(ArrowColumnError::InvalidOffsets {
            reason: "offsets buffer is empty (must have at least 1 entry)".to_string(),
        });
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut prev = 0usize;
    for (index, &offset) in raw.iter().enumerate() {
        if offset < 0 {
            return Err(ArrowColumnError::NegativeOffset {
                index,
                value: offset,
            });
        }
        let val = usize::try_from(offset).map_err(|_| ArrowColumnError::InvalidOffsets {
            reason: format!("offset {offset} at index {index} exceeds usize::MAX"),
        })?;
        if index > 0 && prev > val {
            return Err(ArrowColumnError::NonMonotonicOffset {
                event: index - 1,
                start: prev,
                end: val,
            });
        }
        prev = val;
        out.push(val);
    }
    Ok(out)
}

/// Validates and converts an Arrow 32-bit [`OffsetBuffer<i32>`] to `Vec<usize>`.
///
/// Preserves the raw offset values (including non-zero `offsets[0]` on sliced arrays), so the
/// returned vector can be paired directly with [`primitive_values`] in a zero-copy
/// [`JaggedSlice`].
///
/// # Errors
///
/// Returns [`ArrowColumnError::InvalidOffsets`], [`ArrowColumnError::NegativeOffset`], or
/// [`ArrowColumnError::NonMonotonicOffset`] if the buffer violates offset invariants.
pub fn offsets_i32(offsets: &OffsetBuffer<i32>) -> Result<Vec<usize>, ArrowColumnError> {
    convert_offsets_i32_slice(offsets.as_ref())
}

/// Validates and converts an Arrow 64-bit [`OffsetBuffer<i64>`] to `Vec<usize>`.
///
/// Preserves the raw offset values (including non-zero `offsets[0]` on sliced arrays), so the
/// returned vector can be paired directly with [`primitive_values`] in a zero-copy
/// [`JaggedSlice`].
///
/// # Errors
///
/// Returns [`ArrowColumnError::InvalidOffsets`], [`ArrowColumnError::NegativeOffset`], or
/// [`ArrowColumnError::NonMonotonicOffset`] if the buffer violates offset invariants or an entry
/// exceeds `usize::MAX`.
pub fn offsets_i64(offsets: &OffsetBuffer<i64>) -> Result<Vec<usize>, ArrowColumnError> {
    convert_offsets_i64_slice(offsets.as_ref())
}

fn rebase_and_bounds(
    mut raw_offsets: Vec<usize>,
    values_len: usize,
) -> Result<(Vec<usize>, usize, usize), ArrowColumnError> {
    let Some(&base) = raw_offsets.first() else {
        return Err(ArrowColumnError::InvalidOffsets {
            reason: "offsets buffer is empty (must have at least 1 entry)".to_string(),
        });
    };
    let end = *raw_offsets.last().unwrap();
    if end > values_len {
        return Err(ArrowColumnError::InvalidOffsets {
            reason: format!("final offset {end} exceeds values array length {values_len}"),
        });
    }
    if base > 0 {
        for o in &mut raw_offsets {
            *o -= base;
        }
    }
    Ok((raw_offsets, base, end - base))
}

fn downcast_primitive<T: ArrowPrimitiveType>(
    values: &ArrayRef,
) -> Result<&PrimitiveArray<T>, ArrowColumnError> {
    values
        .as_primitive_opt::<T>()
        .ok_or_else(|| ArrowColumnError::TypeMismatch {
            expected: T::DATA_TYPE.to_string(),
            actual: values.data_type().to_string(),
        })
}

fn downcast_boolean(values: &ArrayRef) -> Result<&BooleanArray, ArrowColumnError> {
    values
        .as_boolean_opt()
        .ok_or_else(|| ArrowColumnError::TypeMismatch {
            expected: DataType::Boolean.to_string(),
            actual: values.data_type().to_string(),
        })
}

fn decode_list_primitive<T: ArrowPrimitiveType>(
    raw_offsets: Vec<usize>,
    prim: &PrimitiveArray<T>,
) -> Result<Jagged<T::Native>, ArrowColumnError> {
    let (offsets, base, len) = rebase_and_bounds(raw_offsets, prim.len())?;
    let active = prim.slice(base, len);
    let values = from_primitive_array(&active)?;
    Ok(Jagged { offsets, values })
}

fn decode_list_primitive_nullable<T: ArrowPrimitiveType>(
    raw_offsets: Vec<usize>,
    prim: &PrimitiveArray<T>,
) -> Result<Jagged<Option<T::Native>>, ArrowColumnError> {
    let (offsets, base, len) = rebase_and_bounds(raw_offsets, prim.len())?;
    let active = prim.slice(base, len);
    let values = from_primitive_array_nullable(&active);
    Ok(Jagged { offsets, values })
}

fn decode_list_bool(
    raw_offsets: Vec<usize>,
    bools: &BooleanArray,
) -> Result<Jagged<bool>, ArrowColumnError> {
    let (offsets, base, len) = rebase_and_bounds(raw_offsets, bools.len())?;
    let active = bools.slice(base, len);
    let values = from_boolean_array(&active)?;
    Ok(Jagged { offsets, values })
}

fn decode_list_bool_nullable(
    raw_offsets: Vec<usize>,
    bools: &BooleanArray,
) -> Result<Jagged<Option<bool>>, ArrowColumnError> {
    let (offsets, base, len) = rebase_and_bounds(raw_offsets, bools.len())?;
    let active = bools.slice(base, len);
    let values = from_boolean_array_nullable(&active);
    Ok(Jagged { offsets, values })
}

/// Converts a non-null Arrow [`ListArray`] of primitive elements into a normalized [`Jagged`]
/// column.
///
/// Handles sliced Arrow arrays (`offsets[0] > 0`) cleanly by rebasing returned offsets to start
/// at `0` and copying only the active element range. Nulls outside the active slice are ignored.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array does not match `T`,
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null,
/// [`ArrowColumnError::NullValue`] if any active child value is null, or an offset error if
/// offsets are invalid.
pub fn from_list_array<T: ArrowPrimitiveType>(
    array: &ListArray,
) -> Result<Jagged<T::Native>, ArrowColumnError> {
    let prim = downcast_primitive::<T>(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i32(array.offsets())?;
    decode_list_primitive(raw_offsets, prim)
}

/// Converts a non-null Arrow [`LargeListArray`] of primitive elements into a normalized
/// [`Jagged`] column.
///
/// Handles sliced Arrow arrays (`offsets[0] > 0`) cleanly by rebasing returned offsets to start
/// at `0` and copying only the active element range. Nulls outside the active slice are ignored.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array does not match `T`,
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null,
/// [`ArrowColumnError::NullValue`] if any active child value is null, or an offset error if
/// offsets are invalid.
pub fn from_large_list_array<T: ArrowPrimitiveType>(
    array: &LargeListArray,
) -> Result<Jagged<T::Native>, ArrowColumnError> {
    let prim = downcast_primitive::<T>(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i64(array.offsets())?;
    decode_list_primitive(raw_offsets, prim)
}

/// Converts an Arrow [`ListArray`] of nullable primitive elements into a normalized
/// [`Jagged`] column of `Option<T::Native>`.
///
/// Outer list entries must be non-null (a null outer list returns
/// [`ArrowColumnError::NullListEntry`]); null inner elements map to `None`. Sliced Arrow arrays
/// (`offsets[0] > 0`) are rebased to start at `0` with only active elements copied.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array does not match `T`,
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null, or an offset error if
/// offsets are invalid.
pub fn from_list_array_nullable<T: ArrowPrimitiveType>(
    array: &ListArray,
) -> Result<Jagged<Option<T::Native>>, ArrowColumnError> {
    let prim = downcast_primitive::<T>(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i32(array.offsets())?;
    decode_list_primitive_nullable(raw_offsets, prim)
}

/// Converts an Arrow [`LargeListArray`] of nullable primitive elements into a normalized
/// [`Jagged`] column of `Option<T::Native>`.
///
/// Outer list entries must be non-null (a null outer list returns
/// [`ArrowColumnError::NullListEntry`]); null inner elements map to `None`. Sliced Arrow arrays
/// (`offsets[0] > 0`) are rebased to start at `0` with only active elements copied.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array does not match `T`,
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null, or an offset error if
/// offsets are invalid.
pub fn from_large_list_array_nullable<T: ArrowPrimitiveType>(
    array: &LargeListArray,
) -> Result<Jagged<Option<T::Native>>, ArrowColumnError> {
    let prim = downcast_primitive::<T>(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i64(array.offsets())?;
    decode_list_primitive_nullable(raw_offsets, prim)
}

/// Converts a non-null Arrow [`ListArray`] of booleans into a normalized [`Jagged`] column of
/// `bool`.
///
/// Handles sliced Arrow arrays (`offsets[0] > 0`) cleanly by rebasing returned offsets to start
/// at `0` and copying only the active element range.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array is not a [`BooleanArray`],
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null,
/// [`ArrowColumnError::NullValue`] if any active child element is null, or an offset error if
/// offsets are invalid.
pub fn from_list_array_bool(array: &ListArray) -> Result<Jagged<bool>, ArrowColumnError> {
    let bools = downcast_boolean(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i32(array.offsets())?;
    decode_list_bool(raw_offsets, bools)
}

/// Converts a non-null Arrow [`LargeListArray`] of booleans into a normalized [`Jagged`] column
/// of `bool`.
///
/// Handles sliced Arrow arrays (`offsets[0] > 0`) cleanly by rebasing returned offsets to start
/// at `0` and copying only the active element range.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array is not a [`BooleanArray`],
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null,
/// [`ArrowColumnError::NullValue`] if any active child element is null, or an offset error if
/// offsets are invalid.
pub fn from_large_list_array_bool(
    array: &LargeListArray,
) -> Result<Jagged<bool>, ArrowColumnError> {
    let bools = downcast_boolean(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i64(array.offsets())?;
    decode_list_bool(raw_offsets, bools)
}

/// Converts an Arrow [`ListArray`] of nullable booleans into a normalized [`Jagged`] column of
/// `Option<bool>`.
///
/// Outer list entries must be non-null (a null outer list returns
/// [`ArrowColumnError::NullListEntry`]); null inner booleans map to `None`. Sliced Arrow arrays
/// (`offsets[0] > 0`) are rebased to start at `0` with only active elements copied.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array is not a [`BooleanArray`],
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null, or an offset error if
/// offsets are invalid.
pub fn from_list_array_bool_nullable(
    array: &ListArray,
) -> Result<Jagged<Option<bool>>, ArrowColumnError> {
    let bools = downcast_boolean(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i32(array.offsets())?;
    decode_list_bool_nullable(raw_offsets, bools)
}

/// Converts an Arrow [`LargeListArray`] of nullable booleans into a normalized [`Jagged`] column
/// of `Option<bool>`.
///
/// Outer list entries must be non-null (a null outer list returns
/// [`ArrowColumnError::NullListEntry`]); null inner booleans map to `None`. Sliced Arrow arrays
/// (`offsets[0] > 0`) are rebased to start at `0` with only active elements copied.
///
/// # Errors
///
/// Returns [`ArrowColumnError::TypeMismatch`] if the child array is not a [`BooleanArray`],
/// [`ArrowColumnError::NullListEntry`] if any outer event list is null, or an offset error if
/// offsets are invalid.
pub fn from_large_list_array_bool_nullable(
    array: &LargeListArray,
) -> Result<Jagged<Option<bool>>, ArrowColumnError> {
    let bools = downcast_boolean(array.values())?;
    if let Some(event) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullListEntry { event });
    }
    let raw_offsets = offsets_i64(array.offsets())?;
    decode_list_bool_nullable(raw_offsets, bools)
}

/// Borrows the contiguous slice of native values from a [`PrimitiveArray`] with zero copying
/// when `array.null_count() == 0`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::NullValue`] naming the first null index if `array` contains any
/// null elements.
pub fn primitive_values<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
) -> Result<&[T::Native], ArrowColumnError> {
    if let Some(index) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullValue { index });
    }
    Ok(array.values().as_ref())
}

/// Copies a non-null [`PrimitiveArray`] into an owned `Vec<T::Native>`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::NullValue`] naming the first null index if `array` contains any
/// null elements.
pub fn from_primitive_array<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
) -> Result<Vec<T::Native>, ArrowColumnError> {
    Ok(primitive_values(array)?.to_vec())
}

/// Copies a [`PrimitiveArray`] into `Vec<Option<T::Native>>`, mapping null entries to `None`.
pub fn from_primitive_array_nullable<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
) -> Vec<Option<T::Native>> {
    let vals: &[T::Native] = array.values().as_ref();
    match array.nulls() {
        Some(nulls) if nulls.null_count() > 0 => vals
            .iter()
            .enumerate()
            .map(|(i, &v)| nulls.is_valid(i).then_some(v))
            .collect(),
        _ => vals.iter().copied().map(Some).collect(),
    }
}

/// Unpacks a non-null Arrow [`BooleanArray`] into `Vec<bool>`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::NullValue`] naming the first null index if `array` contains any
/// null elements.
pub fn from_boolean_array(array: &BooleanArray) -> Result<Vec<bool>, ArrowColumnError> {
    if let Some(index) = first_null_index(array.nulls()) {
        return Err(ArrowColumnError::NullValue { index });
    }
    Ok(array.values().iter().collect())
}

/// Unpacks an Arrow [`BooleanArray`] into `Vec<Option<bool>>`, mapping null entries to `None`.
pub fn from_boolean_array_nullable(array: &BooleanArray) -> Vec<Option<bool>> {
    match array.nulls() {
        Some(nulls) if nulls.null_count() > 0 => array
            .values()
            .iter()
            .enumerate()
            .map(|(i, v)| nulls.is_valid(i).then_some(v))
            .collect(),
        _ => array.values().iter().map(Some).collect(),
    }
}

fn build_offset_buffer_i32(offsets: &[usize]) -> Result<OffsetBuffer<i32>, ArrowColumnError> {
    let Some(&base) = offsets.first() else {
        return Err(ArrowColumnError::InvalidOffsets {
            reason: "offsets slice is empty (must have at least 1 entry)".to_string(),
        });
    };
    let mut out = Vec::with_capacity(offsets.len());
    let mut prev = 0usize;
    for (index, &offset) in offsets.iter().enumerate() {
        let Some(rebased) = offset.checked_sub(base) else {
            return Err(ArrowColumnError::NonMonotonicOffset {
                event: index.saturating_sub(1),
                start: offsets[index.saturating_sub(1)],
                end: offset,
            });
        };
        if index > 0 && prev > rebased {
            return Err(ArrowColumnError::NonMonotonicOffset {
                event: index - 1,
                start: base + prev,
                end: offset,
            });
        }
        let converted = i32::try_from(rebased)
            .map_err(|_| ArrowColumnError::OffsetOverflow { offset: rebased })?;
        prev = rebased;
        out.push(converted);
    }
    Ok(OffsetBuffer::new(ScalarBuffer::from(out)))
}

fn build_offset_buffer_i64(offsets: &[usize]) -> Result<OffsetBuffer<i64>, ArrowColumnError> {
    let Some(&base) = offsets.first() else {
        return Err(ArrowColumnError::InvalidOffsets {
            reason: "offsets slice is empty (must have at least 1 entry)".to_string(),
        });
    };
    let mut out = Vec::with_capacity(offsets.len());
    let mut prev = 0usize;
    for (index, &offset) in offsets.iter().enumerate() {
        let Some(rebased) = offset.checked_sub(base) else {
            return Err(ArrowColumnError::NonMonotonicOffset {
                event: index.saturating_sub(1),
                start: offsets[index.saturating_sub(1)],
                end: offset,
            });
        };
        if index > 0 && prev > rebased {
            return Err(ArrowColumnError::NonMonotonicOffset {
                event: index - 1,
                start: base + prev,
                end: offset,
            });
        }
        let converted = i64::try_from(rebased)
            .map_err(|_| ArrowColumnError::OffsetOverflow { offset: rebased })?;
        prev = rebased;
        out.push(converted);
    }
    Ok(OffsetBuffer::new(ScalarBuffer::from(out)))
}

/// Converts a slice of primitive values into a non-null Arrow [`PrimitiveArray`].
pub fn to_primitive_array<T: ArrowPrimitiveType>(values: &[T::Native]) -> PrimitiveArray<T> {
    PrimitiveArray::<T>::new(ScalarBuffer::from(values.to_vec()), None)
}

/// Converts a slice of optional primitive values into a nullable Arrow [`PrimitiveArray`].
///
/// Omits the null bitmap (`nulls() == None`) when every entry is `Some`.
pub fn to_primitive_array_nullable<T: ArrowPrimitiveType>(
    values: &[Option<T::Native>],
) -> PrimitiveArray<T> {
    let mut raw = Vec::with_capacity(values.len());
    let mut has_null = false;
    for &item in values {
        match item {
            Some(v) => raw.push(v),
            None => {
                has_null = true;
                raw.push(T::default_value());
            }
        }
    }
    let nulls = has_null.then(|| {
        NullBuffer::new(BooleanBuffer::collect_bool(values.len(), |i| {
            values[i].is_some()
        }))
    });
    PrimitiveArray::<T>::new(ScalarBuffer::from(raw), nulls)
}

/// Packs a slice of `bool` values into a non-null bit-packed Arrow [`BooleanArray`].
pub fn to_boolean_array(values: &[bool]) -> BooleanArray {
    BooleanArray::new(
        BooleanBuffer::collect_bool(values.len(), |i| values[i]),
        None,
    )
}

/// Packs a slice of `Option<bool>` values into a nullable Arrow [`BooleanArray`].
///
/// Omits the null bitmap (`nulls() == None`) when every entry is `Some`.
pub fn to_boolean_array_nullable(values: &[Option<bool>]) -> BooleanArray {
    let bools = BooleanBuffer::collect_bool(values.len(), |i| values[i].unwrap_or(false));
    let has_null = values.iter().any(Option::is_none);
    let nulls = has_null.then(|| {
        NullBuffer::new(BooleanBuffer::collect_bool(values.len(), |i| {
            values[i].is_some()
        }))
    });
    BooleanArray::new(bools, nulls)
}

/// Converts a [`JaggedSlice`] of primitive values into an Arrow [`ListArray`] (`i32` offsets).
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and copying only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i32::MAX`.
pub fn to_list_array<T: ArrowPrimitiveType>(
    slice: JaggedSlice<'_, T::Native>,
) -> Result<ListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i32(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_primitive_array::<T>(slice.active_values()));
    let field = Arc::new(Field::new_list_field(values.data_type().clone(), false));
    ListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

/// Converts a [`JaggedSlice`] of primitive values into an Arrow [`LargeListArray`] (`i64`
/// offsets).
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and copying only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i64::MAX`.
pub fn to_large_list_array<T: ArrowPrimitiveType>(
    slice: JaggedSlice<'_, T::Native>,
) -> Result<LargeListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i64(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_primitive_array::<T>(slice.active_values()));
    let field = Arc::new(Field::new_list_field(values.data_type().clone(), false));
    LargeListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

/// Converts a [`JaggedSlice`] of optional primitive values into an Arrow [`ListArray`] (`i32`
/// offsets) with a nullable element field.
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and copying only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i32::MAX`.
pub fn to_list_array_nullable<T: ArrowPrimitiveType>(
    slice: JaggedSlice<'_, Option<T::Native>>,
) -> Result<ListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i32(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_primitive_array_nullable::<T>(slice.active_values()));
    let field = Arc::new(Field::new_list_field(values.data_type().clone(), true));
    ListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

/// Converts a [`JaggedSlice`] of optional primitive values into an Arrow [`LargeListArray`]
/// (`i64` offsets) with a nullable element field.
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and copying only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i64::MAX`.
pub fn to_large_list_array_nullable<T: ArrowPrimitiveType>(
    slice: JaggedSlice<'_, Option<T::Native>>,
) -> Result<LargeListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i64(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_primitive_array_nullable::<T>(slice.active_values()));
    let field = Arc::new(Field::new_list_field(values.data_type().clone(), true));
    LargeListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

/// Converts a [`JaggedSlice`] of `bool` values into an Arrow [`ListArray`] (`i32` offsets).
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and packing only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i32::MAX`.
pub fn to_list_array_bool(slice: JaggedSlice<'_, bool>) -> Result<ListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i32(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_boolean_array(slice.active_values()));
    let field = Arc::new(Field::new_list_field(DataType::Boolean, false));
    ListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

/// Converts a [`JaggedSlice`] of `bool` values into an Arrow [`LargeListArray`] (`i64` offsets).
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and packing only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i64::MAX`.
pub fn to_large_list_array_bool(
    slice: JaggedSlice<'_, bool>,
) -> Result<LargeListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i64(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_boolean_array(slice.active_values()));
    let field = Arc::new(Field::new_list_field(DataType::Boolean, false));
    LargeListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

/// Converts a [`JaggedSlice`] of `Option<bool>` values into an Arrow [`ListArray`] (`i32`
/// offsets) with a nullable boolean element field.
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and packing only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i32::MAX`.
pub fn to_list_array_bool_nullable(
    slice: JaggedSlice<'_, Option<bool>>,
) -> Result<ListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i32(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_boolean_array_nullable(slice.active_values()));
    let field = Arc::new(Field::new_list_field(DataType::Boolean, true));
    ListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

/// Converts a [`JaggedSlice`] of `Option<bool>` values into an Arrow [`LargeListArray`] (`i64`
/// offsets) with a nullable boolean element field.
///
/// Handles sliced views (`offsets[0] > 0`) cleanly by rebasing output offsets to start at `0`
/// and packing only `slice.active_values()`.
///
/// # Errors
///
/// Returns [`ArrowColumnError::OffsetOverflow`] if the active element count exceeds `i64::MAX`.
pub fn to_large_list_array_bool_nullable(
    slice: JaggedSlice<'_, Option<bool>>,
) -> Result<LargeListArray, ArrowColumnError> {
    let offsets = build_offset_buffer_i64(slice.offsets())?;
    let values: ArrayRef = Arc::new(to_boolean_array_nullable(slice.active_values()));
    let field = Arc::new(Field::new_list_field(DataType::Boolean, true));
    LargeListArray::try_new(field, offsets, values, None).map_err(|err| {
        ArrowColumnError::InvalidOffsets {
            reason: err.to_string(),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::{
        Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type,
        UInt32Type, UInt64Type, UInt8Type,
    };
    use arrow_array::StringArray;

    use crate::lists::filter;
    use crate::reduce::sum;
    use crate::vectors::Particles;

    fn assert_roundtrip_primitive_type<T: ArrowPrimitiveType>(
        offsets: Vec<usize>,
        values: Vec<T::Native>,
    ) where
        T::Native: PartialEq + fmt::Debug,
    {
        let flat = to_primitive_array::<T>(&values);
        let borrowed = primitive_values(&flat).unwrap();
        assert!(std::ptr::eq(borrowed.as_ptr(), flat.values().as_ptr()));
        assert_eq!(borrowed, values.as_slice());
        assert_eq!(from_primitive_array(&flat).unwrap(), values);

        let opt_values: Vec<Option<T::Native>> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| (i % 2 == 0).then_some(v))
            .collect();
        let flat_nullable = to_primitive_array_nullable::<T>(&opt_values);
        assert_eq!(from_primitive_array_nullable(&flat_nullable), opt_values);

        let jagged = Jagged { offsets, values };
        let list = to_list_array::<T>(jagged.as_slice()).unwrap();
        assert!(!list.value_field().is_nullable());
        assert_eq!(from_list_array::<T>(&list).unwrap(), jagged);

        let large_list = to_large_list_array::<T>(jagged.as_slice()).unwrap();
        assert!(!large_list.value_field().is_nullable());
        assert_eq!(from_large_list_array::<T>(&large_list).unwrap(), jagged);

        let jagged_opt = Jagged {
            offsets: jagged.offsets.clone(),
            values: opt_values,
        };
        let list_opt = to_list_array_nullable::<T>(jagged_opt.as_slice()).unwrap();
        assert!(list_opt.value_field().is_nullable());
        assert_eq!(
            from_list_array_nullable::<T>(&list_opt).unwrap(),
            jagged_opt
        );

        let large_list_opt = to_large_list_array_nullable::<T>(jagged_opt.as_slice()).unwrap();
        assert!(large_list_opt.value_field().is_nullable());
        assert_eq!(
            from_large_list_array_nullable::<T>(&large_list_opt).unwrap(),
            jagged_opt
        );
    }

    #[test]
    fn round_trips_all_supported_primitive_types() {
        let offsets = vec![0, 2, 2, 5];
        assert_roundtrip_primitive_type::<Float32Type>(
            offsets.clone(),
            vec![12.5, -0.25, 45.0, 91.1875, 0.0],
        );
        assert_roundtrip_primitive_type::<Float64Type>(
            offsets.clone(),
            vec![125.125, -3.5, 0.0, 91.1876, 1.0e12],
        );
        assert_roundtrip_primitive_type::<Int8Type>(offsets.clone(), vec![-128, -1, 0, 1, 127]);
        assert_roundtrip_primitive_type::<UInt8Type>(offsets.clone(), vec![0, 1, 6, 42, 255]);
        assert_roundtrip_primitive_type::<Int16Type>(
            offsets.clone(),
            vec![-32768, -1, 0, 13, 32767],
        );
        assert_roundtrip_primitive_type::<UInt16Type>(
            offsets.clone(),
            vec![0, 1, 1024, 5000, 65535],
        );
        assert_roundtrip_primitive_type::<Int32Type>(
            offsets.clone(),
            vec![-13, 13, -11, 211, i32::MAX],
        );
        assert_roundtrip_primitive_type::<UInt32Type>(
            offsets.clone(),
            vec![0, 273158, 273302, 1_000_000, u32::MAX],
        );
        assert_roundtrip_primitive_type::<Int64Type>(
            offsets.clone(),
            vec![i64::MIN, -1, 0, 42, i64::MAX],
        );
        assert_roundtrip_primitive_type::<UInt64Type>(
            offsets,
            vec![0, 1, 1 << 40, 1 << 52, u64::MAX],
        );
    }

    #[test]
    fn preserves_nan_bit_patterns_in_float_arrays() {
        let f32_nan = f32::from_bits(0x7fc0_1234);
        let arr32 = to_primitive_array::<Float32Type>(&[1.0, f32_nan, -0.0]);
        let out32 = from_primitive_array(&arr32).unwrap();
        assert_eq!(out32[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(out32[1].to_bits(), f32_nan.to_bits());
        assert_eq!(out32[2].to_bits(), (-0.0_f32).to_bits());

        let f64_nan = f64::from_bits(0x7ff8_0000_0000_5678);
        let arr64 = to_primitive_array::<Float64Type>(&[f64_nan, -0.0]);
        let out64 = from_primitive_array(&arr64).unwrap();
        assert_eq!(out64[0].to_bits(), f64_nan.to_bits());
        assert_eq!(out64[1].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn boolean_flat_jagged_and_sliced_round_trips() {
        // 13 booleans (crosses byte boundary)
        let bools = vec![
            true, false, true, true, false, false, true, false, true, true, false, true, false,
        ];
        let arr = to_boolean_array(&bools);
        assert_eq!(from_boolean_array(&arr).unwrap(), bools);
        assert_eq!(
            from_boolean_array_nullable(&arr),
            bools.iter().copied().map(Some).collect::<Vec<_>>()
        );

        // Non-byte-aligned bit slice
        let sliced_arr = arr.slice(3, 7);
        assert_eq!(from_boolean_array(&sliced_arr).unwrap(), bools[3..10]);

        let opt_bools = vec![
            Some(true),
            None,
            Some(false),
            Some(true),
            None,
            Some(false),
            Some(true),
            Some(false),
            Some(true),
            None,
        ];
        let arr_opt = to_boolean_array_nullable(&opt_bools);
        assert_eq!(from_boolean_array_nullable(&arr_opt), opt_bools);
        assert_eq!(
            from_boolean_array(&arr_opt),
            Err(ArrowColumnError::NullValue { index: 1 })
        );
        // Slice over a null-free subrange [5..9] succeeds in non-nullable decoder
        let clean_slice = arr_opt.slice(5, 4);
        assert_eq!(
            from_boolean_array(&clean_slice).unwrap(),
            vec![false, true, false, true]
        );

        // All-Some nullable omits null bitmap
        let all_some = to_boolean_array_nullable(&[Some(true), Some(false)]);
        assert!(all_some.nulls().is_none());
        assert_eq!(from_boolean_array(&all_some).unwrap(), vec![true, false]);

        // Jagged ListArray & LargeListArray bool + bool_nullable
        let jagged_b = Jagged {
            offsets: vec![0, 3, 3, 7, 13],
            values: bools.clone(),
        };
        let list_b = to_list_array_bool(jagged_b.as_slice()).unwrap();
        assert!(!list_b.value_field().is_nullable());
        assert_eq!(from_list_array_bool(&list_b).unwrap(), jagged_b);

        let large_b = to_large_list_array_bool(jagged_b.as_slice()).unwrap();
        assert!(!large_b.value_field().is_nullable());
        assert_eq!(from_large_list_array_bool(&large_b).unwrap(), jagged_b);

        // Sliced bool ListArray & LargeListArray (offsets[0] == 3)
        let sliced_list_b = list_b.slice(1, 2);
        assert_eq!(offsets_i32(sliced_list_b.offsets()).unwrap(), vec![3, 3, 7]);
        assert_eq!(
            from_list_array_bool(&sliced_list_b).unwrap(),
            Jagged {
                offsets: vec![0, 0, 4],
                values: bools[3..7].to_vec(),
            }
        );

        let sliced_large_b = large_b.slice(1, 2);
        assert_eq!(
            offsets_i64(sliced_large_b.offsets()).unwrap(),
            vec![3, 3, 7]
        );
        assert_eq!(
            from_large_list_array_bool(&sliced_large_b).unwrap(),
            Jagged {
                offsets: vec![0, 0, 4],
                values: bools[3..7].to_vec(),
            }
        );

        let jagged_opt_b = Jagged {
            offsets: vec![0, 2, 5, 5, 10],
            values: opt_bools.clone(),
        };
        let list_opt_b = to_list_array_bool_nullable(jagged_opt_b.as_slice()).unwrap();
        assert!(list_opt_b.value_field().is_nullable());
        assert_eq!(
            from_list_array_bool_nullable(&list_opt_b).unwrap(),
            jagged_opt_b
        );
        let large_opt_b = to_large_list_array_bool_nullable(jagged_opt_b.as_slice()).unwrap();
        assert!(large_opt_b.value_field().is_nullable());
        assert_eq!(
            from_large_list_array_bool_nullable(&large_opt_b).unwrap(),
            jagged_opt_b
        );
        let sliced_large_opt_b = large_opt_b.slice(1, 2);
        assert_eq!(
            from_large_list_array_bool_nullable(&sliced_large_opt_b).unwrap(),
            Jagged {
                offsets: vec![0, 3, 3],
                values: opt_bools[2..5].to_vec(),
            }
        );

        // Sliced JaggedSlice export rebases offsets[0] > 0 to 0
        let rebased_list_b = to_list_array_bool(jagged_b.as_slice().slice_events(2..4)).unwrap();
        assert_eq!(rebased_list_b.offsets().as_ref(), &[0, 4, 10]);
        assert_eq!(rebased_list_b.values().len(), 10);
        assert_eq!(
            from_list_array_bool(&rebased_list_b).unwrap(),
            Jagged {
                offsets: vec![0, 4, 10],
                values: bools[3..13].to_vec(),
            }
        );

        let rebased_large_opt_b =
            to_large_list_array_bool_nullable(jagged_opt_b.as_slice().slice_events(1..3)).unwrap();
        assert_eq!(rebased_large_opt_b.offsets().as_ref(), &[0, 3, 3]);
        assert_eq!(
            from_large_list_array_bool_nullable(&rebased_large_opt_b).unwrap(),
            Jagged {
                offsets: vec![0, 3, 3],
                values: opt_bools[2..5].to_vec(),
            }
        );
    }

    #[test]
    fn sliced_list_and_large_list_rebase_and_ignore_inactive_nulls() {
        // Events:
        //   0: [None, Some(10.0)]  (contains inactive null!)
        //   1: [Some(20.0), Some(30.0)]
        //   2: []
        //   3: [Some(40.0)]
        //   4: None (null outer list, inactive!)
        //   5: [Some(50.0), None] (contains inactive null!)
        let values_i32 = Arc::new(to_primitive_array_nullable::<Float64Type>(&[
            None,
            Some(10.0),
            Some(20.0),
            Some(30.0),
            Some(40.0),
            Some(50.0),
            None,
        ])) as ArrayRef;
        let field = Arc::new(Field::new_list_field(DataType::Float64, true));
        let outer_nulls = Some(NullBuffer::from(vec![true, true, true, true, false, true]));

        let list = ListArray::new(
            field.clone(),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 4, 4, 5, 5, 7])),
            values_i32.clone(),
            outer_nulls.clone(),
        );
        let large_list = LargeListArray::new(
            field,
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i64, 2, 4, 4, 5, 5, 7])),
            values_i32,
            outer_nulls,
        );

        // Full arrays fail because of outer null at event 4.
        assert_eq!(
            from_list_array::<Float64Type>(&list),
            Err(ArrowColumnError::NullListEntry { event: 4 })
        );
        assert_eq!(
            from_list_array_nullable::<Float64Type>(&list),
            Err(ArrowColumnError::NullListEntry { event: 4 })
        );
        assert_eq!(
            from_large_list_array::<Float64Type>(&large_list),
            Err(ArrowColumnError::NullListEntry { event: 4 })
        );
        assert_eq!(
            from_large_list_array_nullable::<Float64Type>(&large_list),
            Err(ArrowColumnError::NullListEntry { event: 4 })
        );

        // Slice events 1..4 -> offsets [2, 4, 4, 5], all valid outer lists and active values!
        let sliced_list = list.slice(1, 3);
        let sliced_large = large_list.slice(1, 3);
        assert_eq!(
            offsets_i32(sliced_list.offsets()).unwrap(),
            vec![2, 4, 4, 5]
        );
        assert_eq!(
            offsets_i64(sliced_large.offsets()).unwrap(),
            vec![2, 4, 4, 5]
        );

        let expected = Jagged {
            offsets: vec![0, 2, 2, 3],
            values: vec![20.0, 30.0, 40.0],
        };
        assert_eq!(
            from_list_array::<Float64Type>(&sliced_list).unwrap(),
            expected
        );
        assert_eq!(
            from_large_list_array::<Float64Type>(&sliced_large).unwrap(),
            expected
        );

        // Slice events 5..6 -> active element [Some(50.0), None] -> NullValue at relative index 1!
        let tail_list = list.slice(5, 1);
        assert_eq!(
            from_list_array::<Float64Type>(&tail_list),
            Err(ArrowColumnError::NullValue { index: 1 })
        );
        assert_eq!(
            from_list_array_nullable::<Float64Type>(&tail_list).unwrap(),
            Jagged {
                offsets: vec![0, 2],
                values: vec![Some(50.0), None],
            }
        );

        let all_some_prim = to_primitive_array_nullable::<Int32Type>(&[Some(1), Some(2)]);
        assert!(all_some_prim.nulls().is_none());
        assert_eq!(from_primitive_array(&all_some_prim).unwrap(), vec![1, 2]);

        let tail_large = large_list.slice(5, 1);
        assert_eq!(
            from_large_list_array::<Float64Type>(&tail_large),
            Err(ArrowColumnError::NullValue { index: 1 })
        );
        assert_eq!(
            from_large_list_array_nullable::<Float64Type>(&tail_large).unwrap(),
            Jagged {
                offsets: vec![0, 2],
                values: vec![Some(50.0), None],
            }
        );

        // Slice events 3..6 -> outer null at original event 4 is now relative event 1!
        let with_outer_null = list.slice(3, 3);
        assert_eq!(
            from_list_array_nullable::<Float64Type>(&with_outer_null),
            Err(ArrowColumnError::NullListEntry { event: 1 })
        );

        // Zero-length slice at the very end (offsets = [7])
        let end_empty_list = list.slice(6, 0);
        let end_empty_large = large_list.slice(6, 0);
        assert_eq!(
            from_list_array::<Float64Type>(&end_empty_list).unwrap(),
            Jagged::default()
        );
        assert_eq!(
            from_large_list_array::<Float64Type>(&end_empty_large).unwrap(),
            Jagged::default()
        );

        // Export sliced JaggedSlice (offsets[0] > 0) back to Arrow ListArray & LargeListArray
        let backing = Jagged {
            offsets: vec![0, 2, 4, 4, 5],
            values: vec![1.0_f64, 2.0, 20.0, 30.0, 40.0],
        };
        let sub_view = backing.as_slice().slice_events(1..4);
        assert_eq!(sub_view.offsets(), &[2, 4, 4, 5]);
        let exported_list = to_list_array::<Float64Type>(sub_view).unwrap();
        assert_eq!(exported_list.offsets().as_ref(), &[0, 2, 2, 3]);
        assert_eq!(exported_list.values().len(), 3);
        assert_eq!(
            from_list_array::<Float64Type>(&exported_list).unwrap(),
            expected
        );

        let exported_large = to_large_list_array::<Float64Type>(sub_view).unwrap();
        assert_eq!(exported_large.offsets().as_ref(), &[0, 2, 2, 3]);
        assert_eq!(exported_large.values().len(), 3);
        assert_eq!(
            from_large_list_array::<Float64Type>(&exported_large).unwrap(),
            expected
        );
    }

    #[test]
    fn empty_arrays_and_all_empty_events() {
        let empty_prim = to_primitive_array::<Int32Type>(&[]);
        assert_eq!(primitive_values(&empty_prim).unwrap(), &[] as &[i32]);
        assert_eq!(
            from_primitive_array(&empty_prim).unwrap(),
            Vec::<i32>::new()
        );
        assert_eq!(
            from_primitive_array_nullable(&empty_prim),
            Vec::<Option<i32>>::new()
        );

        let empty_bool = to_boolean_array(&[]);
        assert_eq!(from_boolean_array(&empty_bool).unwrap(), Vec::<bool>::new());
        assert_eq!(
            from_boolean_array_nullable(&empty_bool),
            Vec::<Option<bool>>::new()
        );

        let zero_events = Jagged::<f32>::default();
        let list_0 = to_list_array::<Float32Type>(zero_events.as_slice()).unwrap();
        assert_eq!(list_0.len(), 0);
        assert_eq!(
            from_list_array::<Float32Type>(&list_0).unwrap(),
            zero_events
        );

        let large_0 = to_large_list_array::<Float32Type>(zero_events.as_slice()).unwrap();
        assert_eq!(large_0.len(), 0);
        assert_eq!(
            from_large_list_array::<Float32Type>(&large_0).unwrap(),
            zero_events
        );

        let three_empty = Jagged::<i16> {
            offsets: vec![0, 0, 0, 0],
            values: vec![],
        };
        let list_3 = to_list_array::<Int16Type>(three_empty.as_slice()).unwrap();
        assert_eq!(list_3.len(), 3);
        assert_eq!(from_list_array::<Int16Type>(&list_3).unwrap(), three_empty);

        let three_empty_bool = Jagged::<bool> {
            offsets: vec![0, 0, 0, 0],
            values: vec![],
        };
        let list_3b = to_list_array_bool(three_empty_bool.as_slice()).unwrap();
        assert_eq!(from_list_array_bool(&list_3b).unwrap(), three_empty_bool);
    }

    #[test]
    fn reports_all_error_variants_and_display_messages() {
        // TypeMismatch on ListArray & LargeListArray (primitive & bool)
        let i32_list = to_list_array::<Int32Type>(
            Jagged {
                offsets: vec![0, 2],
                values: vec![1_i32, 2],
            }
            .as_slice(),
        )
        .unwrap();
        let err = from_list_array::<Float32Type>(&i32_list).unwrap_err();
        assert_eq!(
            err,
            ArrowColumnError::TypeMismatch {
                expected: "Float32".to_string(),
                actual: "Int32".to_string(),
            }
        );
        assert!(err.to_string().contains("Float32"));
        assert!(err.to_string().contains("Int32"));

        assert_eq!(
            from_list_array_bool(&i32_list),
            Err(ArrowColumnError::TypeMismatch {
                expected: "Boolean".to_string(),
                actual: "Int32".to_string(),
            })
        );
        assert_eq!(
            from_list_array_bool_nullable(&i32_list),
            Err(ArrowColumnError::TypeMismatch {
                expected: "Boolean".to_string(),
                actual: "Int32".to_string(),
            })
        );

        let bool_large = to_large_list_array_bool(
            Jagged {
                offsets: vec![0, 1],
                values: vec![true],
            }
            .as_slice(),
        )
        .unwrap();
        assert_eq!(
            from_large_list_array::<UInt8Type>(&bool_large),
            Err(ArrowColumnError::TypeMismatch {
                expected: "UInt8".to_string(),
                actual: "Boolean".to_string(),
            })
        );

        // Non-primitive child array (Utf8)
        let utf8_values: ArrayRef = Arc::new(StringArray::from(vec!["a", "b"]));
        let utf8_list = ListArray::new(
            Arc::new(Field::new_list_field(DataType::Utf8, true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2])),
            utf8_values,
            None,
        );
        assert_eq!(
            from_list_array::<Float64Type>(&utf8_list),
            Err(ArrowColumnError::TypeMismatch {
                expected: "Float64".to_string(),
                actual: "Utf8".to_string(),
            })
        );

        // NullValue on flat primitive & boolean
        let null_prim =
            to_primitive_array_nullable::<Int64Type>(&[Some(1), Some(2), None, Some(4)]);
        let null_err = primitive_values(&null_prim).unwrap_err();
        assert_eq!(null_err, ArrowColumnError::NullValue { index: 2 });
        assert!(null_err.to_string().contains("2"));
        assert_eq!(
            from_primitive_array(&null_prim),
            Err(ArrowColumnError::NullValue { index: 2 })
        );
        // Slicing out the null makes primitive_values succeed zero-copy!
        let clean_prim = null_prim.slice(0, 2);
        assert_eq!(primitive_values(&clean_prim).unwrap(), &[1, 2]);

        // NullListEntry on bool list & bool nullable list
        let null_outer_bool = ListArray::new(
            Arc::new(Field::new_list_field(DataType::Boolean, true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 1, 1])),
            Arc::new(to_boolean_array(&[true])),
            Some(NullBuffer::from(vec![true, false])),
        );
        let nle = from_list_array_bool(&null_outer_bool).unwrap_err();
        assert_eq!(nle, ArrowColumnError::NullListEntry { event: 1 });
        assert!(nle.to_string().contains("event 1"));
        assert_eq!(
            from_list_array_bool_nullable(&null_outer_bool),
            Err(ArrowColumnError::NullListEntry { event: 1 })
        );

        // Offset helper validation: empty, negative, non-monotonic, out-of-bounds
        let empty_err = convert_offsets_i32_slice(&[]).unwrap_err();
        assert!(matches!(empty_err, ArrowColumnError::InvalidOffsets { .. }));
        assert!(empty_err.to_string().contains("empty"));
        assert!(matches!(
            convert_offsets_i64_slice(&[]),
            Err(ArrowColumnError::InvalidOffsets { .. })
        ));

        let neg32 = convert_offsets_i32_slice(&[0, -3, 2]).unwrap_err();
        assert_eq!(
            neg32,
            ArrowColumnError::NegativeOffset {
                index: 1,
                value: -3
            }
        );
        assert!(neg32.to_string().contains("-3"));

        let neg64 = convert_offsets_i64_slice(&[-1, 0]).unwrap_err();
        assert_eq!(
            neg64,
            ArrowColumnError::NegativeOffset {
                index: 0,
                value: -1
            }
        );

        let nonmono32 = convert_offsets_i32_slice(&[0, 5, 3]).unwrap_err();
        assert_eq!(
            nonmono32,
            ArrowColumnError::NonMonotonicOffset {
                event: 1,
                start: 5,
                end: 3
            }
        );
        assert!(nonmono32.to_string().contains("5 > end 3"));

        let nonmono64 = convert_offsets_i64_slice(&[2, 7, 4]).unwrap_err();
        assert_eq!(
            nonmono64,
            ArrowColumnError::NonMonotonicOffset {
                event: 1,
                start: 7,
                end: 4
            }
        );

        assert!(matches!(
            rebase_and_bounds(vec![0, 5], 3),
            Err(ArrowColumnError::InvalidOffsets { .. })
        ));

        // OffsetOverflow for i32 (and i64 on 64-bit platforms)
        let too_large_i32 = (i32::MAX as usize).saturating_add(1);
        let ovf32 = build_offset_buffer_i32(&[0, too_large_i32]).unwrap_err();
        assert_eq!(
            ovf32,
            ArrowColumnError::OffsetOverflow {
                offset: too_large_i32
            }
        );
        assert!(ovf32.to_string().contains("overflows"));

        // Rebased huge base succeeds in build_offset_buffer_i32 because span is small!
        let rebased_ok = build_offset_buffer_i32(&[usize::MAX - 5, usize::MAX - 2]).unwrap();
        assert_eq!(rebased_ok.as_ref(), &[0_i32, 3]);

        #[cfg(target_pointer_width = "64")]
        {
            let too_large_i64 = (i64::MAX as usize) + 1;
            let ovf64 = build_offset_buffer_i64(&[0, too_large_i64]).unwrap_err();
            assert_eq!(
                ovf64,
                ArrowColumnError::OffsetOverflow {
                    offset: too_large_i64
                }
            );
        }

        // Verify std::error::Error trait object compatibility
        let boxed: Box<dyn std::error::Error> = Box::new(ovf32);
        assert!(!boxed.to_string().is_empty());
    }

    #[test]
    fn round_trip_with_particles_reduce_sum_and_lists_filter() {
        // 3 events of NanoAOD-like f32 jets + boolean pass mask
        let offsets = vec![0, 2, 2, 5];
        let pt_src = Jagged {
            offsets: offsets.clone(),
            values: vec![45.0_f32, 25.0, 60.0, 15.0, 80.0],
        };
        let eta_src = Jagged {
            offsets: offsets.clone(),
            values: vec![0.5_f32, -0.8, 1.2, 0.0, -1.1],
        };
        let phi_src = Jagged {
            offsets: offsets.clone(),
            values: vec![0.2_f32, 2.8, -0.5, 1.0, 2.5],
        };
        let mass_src = Jagged {
            offsets: offsets.clone(),
            values: vec![5.0_f32, 4.0, 8.0, 3.0, 10.0],
        };
        let mask_src = Jagged {
            offsets,
            values: vec![true, false, true, false, true],
        };

        // Export to Arrow ListArray / LargeListArray
        let pt_arrow = to_list_array::<Float32Type>(pt_src.as_slice()).unwrap();
        let eta_arrow = to_list_array::<Float32Type>(eta_src.as_slice()).unwrap();
        let phi_arrow = to_large_list_array::<Float32Type>(phi_src.as_slice()).unwrap();
        let mass_arrow = to_large_list_array::<Float32Type>(mass_src.as_slice()).unwrap();
        let mask_arrow = to_list_array_bool(mask_src.as_slice()).unwrap();

        // Decode back from Arrow and run Particles + reduce::sum + lists::filter
        let pt = from_list_array::<Float32Type>(&pt_arrow).unwrap();
        let eta = from_list_array::<Float32Type>(&eta_arrow).unwrap();
        let phi = from_large_list_array::<Float32Type>(&phi_arrow).unwrap();
        let mass = from_large_list_array::<Float32Type>(&mass_arrow).unwrap();
        let mask = from_list_array_bool(&mask_arrow).unwrap();

        // Zero-copy sum directly from Arrow buffers via offsets_i32 + primitive_values
        let raw_off = offsets_i32(pt_arrow.offsets()).unwrap();
        let raw_vals = primitive_values(pt_arrow.values().as_primitive::<Float32Type>()).unwrap();
        let ht_zero_copy = sum(&raw_off, raw_vals);
        assert_eq!(ht_zero_copy, vec![70.0, 0.0, 155.0]);

        // Zero-copy sum on a sliced Arrow ListArray (offsets[0] > 0)
        let pt_sliced = pt_arrow.slice(1, 2);
        let sliced_off = offsets_i32(pt_sliced.offsets()).unwrap();
        let sliced_vals =
            primitive_values(pt_sliced.values().as_primitive::<Float32Type>()).unwrap();
        assert_eq!(sum(&sliced_off, sliced_vals), vec![0.0, 155.0]);

        // Particles kinematics & dijet invariant masses
        let jets = Particles::new(
            &pt.offsets,
            &pt.values,
            &eta.values,
            &phi.values,
            Some(&mass.values),
        );
        assert_eq!(jets.ht(), ht_zero_copy);
        let pair_m = jets.pair_masses();
        let pair_m_arrow = to_list_array::<Float64Type>(pair_m.as_slice()).unwrap();
        let pair_m_rt = from_list_array::<Float64Type>(&pair_m_arrow).unwrap();
        assert_eq!(pair_m_rt, pair_m);
        assert_eq!(pair_m_rt.offsets, vec![0, 1, 1, 4]);
        assert!(pair_m_rt.values.iter().all(|&m| m > 0.0 && m.is_finite()));

        // lists::filter using Arrow-decoded boolean mask, then export filtered pT back to Arrow
        let selected_pt = filter(&pt.offsets, &pt.values, &mask.values);
        assert_eq!(selected_pt.offsets, vec![0, 1, 1, 3]);
        assert_eq!(selected_pt.values, vec![45.0_f32, 60.0, 80.0]);
        let selected_arrow = to_large_list_array::<Float32Type>(selected_pt.as_slice()).unwrap();
        assert_eq!(
            from_large_list_array::<Float32Type>(&selected_arrow).unwrap(),
            selected_pt
        );
    }
}
