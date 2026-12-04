#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]
//!
//! ## Notes on the implementation
//!
//! All functions operate directly on plain slices and offsets with zero default dependencies,
//! so formulas can be checked in isolation. Floating-point arithmetic is carried out in 64 bits
//! using vendored IEEE-754 `libm 0.2.16` transcendental kernels so results are bit-for-bit
//! identical across platforms. Where a column is stored in 32 bits, inputs are widened
//! losslessly to `f64` in registers; a chain of 32-bit operations in NumPy can differ in the
//! last digits. No operation between two lists allocates a table of pairs: it walks candidates
//! and keeps only its answer.

mod math;

pub mod analysis;
pub mod angles;
#[cfg(feature = "arrow")]
pub mod arrow;
pub mod bits;
pub mod hist;
pub mod lists;
pub mod reduce;
#[cfg(feature = "root")]
pub mod root;
pub mod tables;
pub mod vectors;

/// Convenient re-exports of the core layout helpers, traits, views, plans, kinematics,
/// matching types, and analysis bookkeeping structs.
///
/// ```
/// use hep_columns::prelude::*;
///
/// let offsets = counts_to_offsets(&[2u32, 0, 1]);
/// let pt = [45.0_f32, 30.0, 60.0];
/// let view = JaggedSlice::new(&offsets, &pt);
/// assert_eq!(view.counts(), [2, 0, 1]);
/// assert_eq!(view.sum(), [75.0, 0.0, 60.0]);
/// ```
pub mod prelude {
    pub use crate::analysis::{CutflowStep, LumiMask, PackedSelection, WeightStats, Weights};
    pub use crate::tables::{Directions, Match};
    pub use crate::vectors::{Momentum, OwnedParticles, Particles, Transverse};
    pub use crate::{
        counts, counts_to_offsets, events, members, BitInt, CartesianPairs, Float, IndexValue,
        Jagged, JaggedSlice, LayoutError, Order, Pairs, Selection, Triplets,
    };
}

use std::fmt;
use std::ops::{Index, Range};

mod private {
    pub trait Sealed {}
}

/// Floating-point input scalar widened losslessly to `f64` in registers.
///
/// Implemented for `f64` and `f32` so 32-bit CMS NanoAOD branches can be passed
/// directly without allocating a `Vec<f64>` copy.
pub trait Float: Copy + Send + Sync + private::Sealed {
    /// Losslessly converts this value to `f64`.
    fn to_f64(self) -> f64;
}

impl private::Sealed for f64 {}
impl Float for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

impl private::Sealed for f32 {}
impl Float for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

/// Event-local index or non-negative count input.
///
/// Negative signed values (such as NanoAOD's `-1` unmatched sentinel) and `None`
/// map to `None`.
pub trait IndexValue: Copy + Send + Sync + private::Sealed {
    /// Converts this value into a non-negative `usize` index, or `None` if negative,
    /// missing, or outside `usize` range.
    fn to_local_index(self) -> Option<usize>;
}

impl private::Sealed for usize {}
impl IndexValue for usize {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        Some(self)
    }
}

impl private::Sealed for u64 {}
impl IndexValue for u64 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl private::Sealed for u32 {}
impl IndexValue for u32 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl private::Sealed for u16 {}
impl IndexValue for u16 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        Some(self as usize)
    }
}

impl private::Sealed for u8 {}
impl IndexValue for u8 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        Some(self as usize)
    }
}

impl private::Sealed for i8 {}
impl IndexValue for i8 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl private::Sealed for i16 {}
impl IndexValue for i16 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl private::Sealed for i32 {}
impl IndexValue for i32 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl private::Sealed for i64 {}
impl IndexValue for i64 {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl private::Sealed for isize {}
impl IndexValue for isize {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl private::Sealed for Option<usize> {}
impl IndexValue for Option<usize> {
    #[inline(always)]
    fn to_local_index(self) -> Option<usize> {
        self
    }
}

/// Signed or unsigned integer type supporting bitmask and bitfield operations.
///
/// Implemented for `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, and `i64`.
pub trait BitInt: Copy + Eq + Send + Sync + private::Sealed {
    /// Width of this integer type in bits (`8`, `16`, `32`, or `64`).
    const BITS: u32;
    /// `true` for signed integer types, `false` for unsigned integer types.
    const SIGNED: bool;

    /// Bitwise AND (`self & mask`).
    fn bit_and(self, mask: Self) -> Self;
    /// Bitwise OR (`self | mask`).
    fn bit_or(self, mask: Self) -> Self;
    /// Bitwise XOR (`self ^ mask`).
    fn bit_xor(self, mask: Self) -> Self;
    /// Bitwise NOT (`!self`).
    fn bit_not(self) -> Self;
    /// Logical left shift by `places`, returning `0` when `places >= Self::BITS`.
    fn shl_clamped(self, places: u32) -> Self;
    /// Right shift by `places` (arithmetic for signed types, logical for unsigned),
    /// clamping to `0` (or `-1` for negative signed values) when `places >= Self::BITS`.
    fn shr_clamped(self, places: u32) -> Self;
    /// Zero-extends the raw two's-complement bit representation of `self` to `u64`.
    fn to_u64_bits(self) -> u64;
    /// Returns `true` if `self == 0`.
    fn is_zero(self) -> bool;
    /// Returns the integer value `1`.
    fn one() -> Self;
}

macro_rules! impl_bit_int_unsigned {
    ($($t:ty),*) => {
        $(
            impl BitInt for $t {
                const BITS: u32 = <$t>::BITS;
                const SIGNED: bool = false;

                #[inline(always)]
                fn bit_and(self, mask: Self) -> Self {
                    self & mask
                }

                #[inline(always)]
                fn bit_or(self, mask: Self) -> Self {
                    self | mask
                }

                #[inline(always)]
                fn bit_xor(self, mask: Self) -> Self {
                    self ^ mask
                }

                #[inline(always)]
                fn bit_not(self) -> Self {
                    !self
                }

                #[inline(always)]
                fn shl_clamped(self, places: u32) -> Self {
                    if places >= Self::BITS {
                        0
                    } else {
                        self << places
                    }
                }

                #[inline(always)]
                fn shr_clamped(self, places: u32) -> Self {
                    if places >= Self::BITS {
                        0
                    } else {
                        self >> places
                    }
                }

                #[inline(always)]
                fn to_u64_bits(self) -> u64 {
                    self as u64
                }

                #[inline(always)]
                fn is_zero(self) -> bool {
                    self == 0
                }

                #[inline(always)]
                fn one() -> Self {
                    1
                }
            }
        )*
    };
}

macro_rules! impl_bit_int_signed {
    ($(($s:ty, $u:ty)),*) => {
        $(
            impl BitInt for $s {
                const BITS: u32 = <$s>::BITS;
                const SIGNED: bool = true;

                #[inline(always)]
                fn bit_and(self, mask: Self) -> Self {
                    self & mask
                }

                #[inline(always)]
                fn bit_or(self, mask: Self) -> Self {
                    self | mask
                }

                #[inline(always)]
                fn bit_xor(self, mask: Self) -> Self {
                    self ^ mask
                }

                #[inline(always)]
                fn bit_not(self) -> Self {
                    !self
                }

                #[inline(always)]
                fn shl_clamped(self, places: u32) -> Self {
                    if places >= Self::BITS {
                        0
                    } else {
                        self.wrapping_shl(places)
                    }
                }

                #[inline(always)]
                fn shr_clamped(self, places: u32) -> Self {
                    if places >= Self::BITS {
                        if self < 0 { -1 } else { 0 }
                    } else {
                        self >> places
                    }
                }

                #[inline(always)]
                fn to_u64_bits(self) -> u64 {
                    (self as $u) as u64
                }

                #[inline(always)]
                fn is_zero(self) -> bool {
                    self == 0
                }

                #[inline(always)]
                fn one() -> Self {
                    1
                }
            }
        )*
    };
}

impl_bit_int_unsigned!(u8, u16, u32, u64);
impl_bit_int_signed!((i8, u8), (i16, u16), (i32, u32), (i64, u64));

/// Error returned when jagged offsets or column lengths violate layout invariants.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// The `offsets` slice is empty; it must contain at least one entry (`events + 1`).
    EmptyOffsets,
    /// An event's start offset exceeds its end offset (`offsets[event] > offsets[event + 1]`).
    NonMonotonicOffset {
        /// Zero-based event index where monotonicity failed.
        event: usize,
        /// Start offset `offsets[event]`.
        start: usize,
        /// End offset `offsets[event + 1]`.
        end: usize,
    },
    /// The final offset exceeds the length of the values slice.
    OffsetOutOfBounds {
        /// Out-of-bounds offset value.
        offset: usize,
        /// Length of the values slice.
        len: usize,
    },
    /// Two columns cover different numbers of events.
    EventCountMismatch {
        /// Number of events in the left (or first) column.
        left: usize,
        /// Number of events in the right (or second) column.
        right: usize,
    },
    /// A companion column has a different length than expected.
    ColumnLengthMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyOffsets => write!(f, "offsets slice is empty (must have at least 1 entry)"),
            Self::NonMonotonicOffset { event, start, end } => write!(
                f,
                "non-monotonic offsets at event {event}: start {start} > end {end}"
            ),
            Self::OffsetOutOfBounds { offset, len } => {
                write!(f, "offset {offset} exceeds values length {len}")
            }
            Self::EventCountMismatch { left, right } => {
                write!(
                    f,
                    "event count mismatch: left has {left}, right has {right}"
                )
            }
            Self::ColumnLengthMismatch { expected, actual } => write!(
                f,
                "column length mismatch: expected {expected}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

/// The number of events a jagged array's offsets describe.
pub fn events(offsets: &[usize]) -> usize {
    offsets.len().saturating_sub(1)
}

/// The members of one event's list, as positions into the values.
pub fn members(offsets: &[usize], event: usize) -> Range<usize> {
    offsets[event]..offsets[event + 1]
}

/// The number of members in each event's list, from the offsets alone.
///
/// Reproduces `ak.num(x, axis=1)`.
pub fn counts(offsets: &[usize]) -> Vec<usize> {
    offsets
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]))
        .collect()
}

/// Builds `offsets` (length `counts.len() + 1`, starting at `0`) from per-event counts
/// such as NanoAOD's `nJet` or `nMuon` branch.
///
/// Negative signed values or `None` are treated as `0`.
pub fn counts_to_offsets<I: IndexValue>(counts: &[I]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut total = 0usize;
    offsets.push(0);
    for &count in counts {
        let n = count.to_local_index().unwrap_or(0);
        total = total
            .checked_add(n)
            .expect("counts_to_offsets: total element count overflowed usize");
        offsets.push(total);
    }
    offsets
}

/// Validates that `offsets` is non-empty, monotonically non-decreasing, and bounded by `values_len`.
///
/// Supports sliced Awkward `ListOffsetArray`s whose first offset is greater than `0`.
pub fn validate_offsets(offsets: &[usize], values_len: usize) -> Result<(), LayoutError> {
    if offsets.is_empty() {
        return Err(LayoutError::EmptyOffsets);
    }
    for (event, pair) in offsets.windows(2).enumerate() {
        if pair[0] > pair[1] {
            return Err(LayoutError::NonMonotonicOffset {
                event,
                start: pair[0],
                end: pair[1],
            });
        }
    }
    let last = *offsets.last().unwrap();
    if last > values_len {
        return Err(LayoutError::OffsetOutOfBounds {
            offset: last,
            len: values_len,
        });
    }
    Ok(())
}

/// Returns `offsets` rebased to start at `0`, or `vec![0]` if `offsets` is empty.
pub(crate) fn normalize_offsets(offsets: &[usize]) -> Vec<usize> {
    let Some(&base) = offsets.first() else {
        return vec![0];
    };
    offsets
        .iter()
        .map(|&o| {
            o.checked_sub(base)
                .expect("offsets must be monotonically non-decreasing")
        })
        .collect()
}

/// Returns the active value range `[offsets[0]..offsets[last]]`, or `0..0` for empty `offsets`.
#[inline]
fn active_range(offsets: &[usize]) -> Range<usize> {
    match (offsets.first(), offsets.last()) {
        (Some(&start), Some(&end)) => start..end,
        _ => 0..0,
    }
}

/// A list-per-event result: `offsets` with one more entry than events, and the values of
/// every list laid end to end.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Jagged<T> {
    /// Event boundaries into `values`, length `events + 1`, starting at `0`.
    pub offsets: Vec<usize>,
    /// Flat values of all events laid end to end.
    pub values: Vec<T>,
}

impl<T> Default for Jagged<T> {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl<T> Jagged<T> {
    /// Borrows this owned jagged array as a validated [`JaggedSlice`].
    ///
    /// # Panics
    ///
    /// Panics if `offsets` is empty, non-monotonic, or out of bounds of `values`.
    pub fn as_slice(&self) -> JaggedSlice<'_, T> {
        JaggedSlice::new(&self.offsets, &self.values)
    }

    /// Number of events in this jagged array.
    pub fn events(&self) -> usize {
        events(&self.offsets)
    }

    /// Total number of active elements across all events.
    pub fn len(&self) -> usize {
        let range = active_range(&self.offsets);
        range.end.saturating_sub(range.start)
    }

    /// Returns `true` if there are no active elements across any event.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the slice of values belonging to `event`.
    pub fn event(&self, event: usize) -> &[T] {
        &self.values[members(&self.offsets, event)]
    }

    /// Iterates over each event's slice of values.
    pub fn iter_events(&self) -> impl ExactSizeIterator<Item = &[T]> + DoubleEndedIterator {
        (0..self.events()).map(|event| self.event(event))
    }

    /// Applies `f` to every active element, preserving event boundaries in a normalized [`Jagged`].
    pub fn map<U>(&self, mut f: impl FnMut(T) -> U) -> Jagged<U>
    where
        T: Copy,
    {
        let offsets = normalize_offsets(&self.offsets);
        let range = active_range(&self.offsets);
        let values = self.values[range].iter().copied().map(&mut f).collect();
        Jagged { offsets, values }
    }
}

impl<T> Index<usize> for Jagged<T> {
    type Output = [T];

    fn index(&self, event: usize) -> &Self::Output {
        self.event(event)
    }
}

/// Zero-copy validated borrowed view over a jagged `(offsets, values)` column.
///
/// Supports sliced Awkward `ListOffsetArray`s where `offsets[0] > 0`.
#[derive(Debug)]
pub struct JaggedSlice<'a, T> {
    offsets: &'a [usize],
    values: &'a [T],
}

impl<T> Clone for JaggedSlice<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for JaggedSlice<'_, T> {}

impl<T: PartialEq> PartialEq for JaggedSlice<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.events() == other.events() && self.iter_events().eq(other.iter_events())
    }
}

impl<T: Eq> Eq for JaggedSlice<'_, T> {}

impl<'a, T> JaggedSlice<'a, T> {
    /// Validates `offsets` against `values.len()` and constructs a [`JaggedSlice`].
    pub fn try_new(offsets: &'a [usize], values: &'a [T]) -> Result<Self, LayoutError> {
        validate_offsets(offsets, values.len())?;
        Ok(Self { offsets, values })
    }

    /// Constructs a validated [`JaggedSlice`], panicking with a [`LayoutError`] message if invalid.
    pub fn new(offsets: &'a [usize], values: &'a [T]) -> Self {
        Self::try_new(offsets, values)
            .unwrap_or_else(|err| panic!("invalid JaggedSlice layout: {err}"))
    }

    /// Number of events in this view.
    #[inline]
    pub fn events(self) -> usize {
        events(self.offsets)
    }

    /// Number of active elements across all events (`offsets.last() - offsets[0]`).
    #[inline]
    pub fn len(self) -> usize {
        *self.offsets.last().unwrap() - self.offsets[0]
    }

    /// Returns `true` if there are no active elements in this view.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the underlying `offsets` slice.
    #[inline]
    pub fn offsets(self) -> &'a [usize] {
        self.offsets
    }

    /// Returns the full backing `values` slice indexed by [`Self::offsets`].
    #[inline]
    pub fn values(self) -> &'a [T] {
        self.values
    }

    /// Returns the contiguous slice of active values covered by `offsets[0]..offsets[last]`.
    #[inline]
    pub fn active_values(self) -> &'a [T] {
        let start = self.offsets[0];
        let end = *self.offsets.last().unwrap();
        &self.values[start..end]
    }

    /// Returns the slice of values belonging to `event`.
    #[inline]
    pub fn event(self, event: usize) -> &'a [T] {
        &self.values[members(self.offsets, event)]
    }

    /// Iterates over each event's slice of values.
    pub fn iter_events(self) -> impl ExactSizeIterator<Item = &'a [T]> + DoubleEndedIterator {
        (0..self.events()).map(move |event| self.event(event))
    }

    /// Zero-copy sub-view covering `range` of events.
    ///
    /// # Panics
    ///
    /// Panics if `range.start > range.end` or `range.end > self.events()`.
    pub fn slice_events(self, range: Range<usize>) -> Self {
        assert!(
            range.start <= range.end && range.end <= self.events(),
            "event range {}..{} out of bounds for {} events",
            range.start,
            range.end,
            self.events()
        );
        Self {
            offsets: &self.offsets[range.start..=range.end],
            values: self.values,
        }
    }

    /// Returns the number of elements in each event (`ak.num`).
    pub fn counts(self) -> Vec<usize> {
        counts(self.offsets)
    }

    /// Applies `f` to every active element, producing a normalized [`Jagged`].
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Jagged<U>
    where
        T: Copy,
    {
        Jagged {
            offsets: normalize_offsets(self.offsets),
            values: self.active_values().iter().copied().map(&mut f).collect(),
        }
    }
}

/// Reusable multi-column gather and compaction plan.
///
/// Stores output event `offsets` together with the `global_indices` into the source
/// collection's flat value slices, so filtering a multi-field object (such as `Jet`
/// `pt`, `eta`, `phi`, `mass`, and `btag`) computes offsets once and applies cleanly
/// across every branch.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Selection {
    /// Event boundaries into `global_indices`, length `events + 1`, starting at `0`.
    pub offsets: Vec<usize>,
    /// Global positions into the source collection's flat value slices.
    pub global_indices: Vec<usize>,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            global_indices: Vec::new(),
        }
    }
}

impl Selection {
    /// Number of events in this selection.
    pub fn events(&self) -> usize {
        events(&self.offsets)
    }

    /// Number of selected elements across all events.
    pub fn len(&self) -> usize {
        let range = active_range(&self.offsets);
        range.end.saturating_sub(range.start)
    }

    /// Returns `true` if no elements are selected.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Gathers values from a source flat column into a normalized [`Jagged`] result.
    pub fn apply<T: Copy>(&self, values: &[T]) -> Jagged<T> {
        Jagged {
            offsets: normalize_offsets(&self.offsets),
            values: self.apply_flat(values),
        }
    }

    /// Gathers values from a source flat column into a flat `Vec<T>` without cloning offsets.
    pub fn apply_flat<T: Copy>(&self, values: &[T]) -> Vec<T> {
        let range = active_range(&self.offsets);
        self.global_indices[range]
            .iter()
            .map(|&index| values[index])
            .collect()
    }
}

/// Typed per-event local permutation plan (e.g. produced by sorting).
///
/// Each entry in `local_indices` is an event-local index (`0..event_len`), preventing
/// accidental indexing of global flat slices with local indices.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Order {
    /// Event boundaries into `local_indices`, length `events + 1`, starting at `0`.
    pub offsets: Vec<usize>,
    /// Event-local positions (`0..event_len`) in the desired order.
    pub local_indices: Vec<usize>,
}

impl Default for Order {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            local_indices: Vec::new(),
        }
    }
}

impl Order {
    /// Number of events in this ordering.
    pub fn events(&self) -> usize {
        events(&self.offsets)
    }

    /// Total number of ordered positions across all events.
    pub fn len(&self) -> usize {
        let range = active_range(&self.offsets);
        range.end.saturating_sub(range.start)
    }

    /// Returns `true` if there are no ordered positions.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reorders every event of `src` according to this local index plan.
    ///
    /// # Panics
    ///
    /// Panics if `self.events() != src.events()` or if any local index is out of bounds
    /// for its event.
    pub fn apply<T: Copy>(&self, src: JaggedSlice<'_, T>) -> Jagged<T> {
        assert_eq!(
            self.events(),
            src.events(),
            "Order::apply: event count mismatch ({} vs {})",
            self.events(),
            src.events()
        );
        let mut out = Vec::with_capacity(self.len());
        for event in 0..self.events() {
            let slice = src.event(event);
            for k in members(&self.offsets, event) {
                out.push(slice[self.local_indices[k]]);
            }
        }
        Jagged {
            offsets: normalize_offsets(&self.offsets),
            values: out,
        }
    }
}

/// Symmetric index table of unordered pairs within each event (`ak.combinations(x, 2)`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pairs {
    /// Event boundaries into `first` and `second`, length `events + 1`, starting at `0`.
    pub offsets: Vec<usize>,
    /// Global position of the first member of each pair.
    pub first: Vec<usize>,
    /// Global position of the second member of each pair.
    pub second: Vec<usize>,
}

impl Default for Pairs {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            first: Vec::new(),
            second: Vec::new(),
        }
    }
}

impl Pairs {
    /// Number of events covered by these pairs.
    pub fn events(&self) -> usize {
        events(&self.offsets)
    }

    /// Total number of pairs across all events.
    pub fn len(&self) -> usize {
        let range = active_range(&self.offsets);
        range.end.saturating_sub(range.start)
    }

    /// Returns `true` if there are no pairs in any event.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keeps only pairs for which `keep(first_idx, second_idx)` returns `true`.
    pub fn filter(&self, mut keep: impl FnMut(usize, usize) -> bool) -> Self {
        assert_eq!(
            self.first.len(),
            self.second.len(),
            "Pairs::filter: first ({}) and second ({}) length mismatch",
            self.first.len(),
            self.second.len()
        );
        let n_events = self.events();
        let mut offsets = Vec::with_capacity(n_events + 1);
        let mut first = Vec::new();
        let mut second = Vec::new();
        offsets.push(0);
        for event in 0..n_events {
            for k in members(&self.offsets, event) {
                let (a, b) = (self.first[k], self.second[k]);
                if keep(a, b) {
                    first.push(a);
                    second.push(b);
                }
            }
            offsets.push(first.len());
        }
        Self {
            offsets,
            first,
            second,
        }
    }
}

/// Symmetric index table of unordered triplets within each event (`ak.combinations(x, 3)`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Triplets {
    /// Event boundaries into `first`, `second`, and `third`, length `events + 1`, starting at `0`.
    pub offsets: Vec<usize>,
    /// Global position of the first member of each triplet.
    pub first: Vec<usize>,
    /// Global position of the second member of each triplet.
    pub second: Vec<usize>,
    /// Global position of the third member of each triplet.
    pub third: Vec<usize>,
}

impl Default for Triplets {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            first: Vec::new(),
            second: Vec::new(),
            third: Vec::new(),
        }
    }
}

impl Triplets {
    /// Number of events covered by these triplets.
    pub fn events(&self) -> usize {
        events(&self.offsets)
    }

    /// Total number of triplets across all events.
    pub fn len(&self) -> usize {
        let range = active_range(&self.offsets);
        range.end.saturating_sub(range.start)
    }

    /// Returns `true` if there are no triplets in any event.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keeps only triplets for which `keep(first_idx, second_idx, third_idx)` returns `true`.
    pub fn filter(&self, mut keep: impl FnMut(usize, usize, usize) -> bool) -> Self {
        assert!(
            self.first.len() == self.second.len() && self.second.len() == self.third.len(),
            "Triplets::filter: index column length mismatch ({}, {}, {})",
            self.first.len(),
            self.second.len(),
            self.third.len()
        );
        let n_events = self.events();
        let mut offsets = Vec::with_capacity(n_events + 1);
        let mut first = Vec::new();
        let mut second = Vec::new();
        let mut third = Vec::new();
        offsets.push(0);
        for event in 0..n_events {
            for k in members(&self.offsets, event) {
                let (a, b, c) = (self.first[k], self.second[k], self.third[k]);
                if keep(a, b, c) {
                    first.push(a);
                    second.push(b);
                    third.push(c);
                }
            }
            offsets.push(first.len());
        }
        Self {
            offsets,
            first,
            second,
            third,
        }
    }
}

/// Index table of cross-collection Cartesian pairs within each event (`ak.cartesian([a, b])`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CartesianPairs {
    /// Event boundaries into `left` and `right`, length `events + 1`, starting at `0`.
    pub offsets: Vec<usize>,
    /// Global position into the left collection.
    pub left: Vec<usize>,
    /// Global position into the right collection.
    pub right: Vec<usize>,
}

impl Default for CartesianPairs {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            left: Vec::new(),
            right: Vec::new(),
        }
    }
}

impl CartesianPairs {
    /// Number of events covered by these Cartesian pairs.
    pub fn events(&self) -> usize {
        events(&self.offsets)
    }

    /// Total number of Cartesian pairs across all events.
    pub fn len(&self) -> usize {
        let range = active_range(&self.offsets);
        range.end.saturating_sub(range.start)
    }

    /// Returns `true` if there are no Cartesian pairs in any event.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keeps only pairs for which `keep(left_idx, right_idx)` returns `true`.
    pub fn filter(&self, mut keep: impl FnMut(usize, usize) -> bool) -> Self {
        assert_eq!(
            self.left.len(),
            self.right.len(),
            "CartesianPairs::filter: left ({}) and right ({}) length mismatch",
            self.left.len(),
            self.right.len()
        );
        let n_events = self.events();
        let mut offsets = Vec::with_capacity(n_events + 1);
        let mut left = Vec::new();
        let mut right = Vec::new();
        offsets.push(0);
        for event in 0..n_events {
            for k in members(&self.offsets, event) {
                let (l, r) = (self.left[k], self.right[k]);
                if keep(l, r) {
                    left.push(l);
                    right.push(r);
                }
            }
            offsets.push(left.len());
        }
        Self {
            offsets,
            left,
            right,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every public function and method across every public module is named in the README.
    #[test]
    fn the_readme_names_every_public_function() {
        let readme = include_str!("../README.md");
        let sources = [
            include_str!("lib.rs"),
            include_str!("angles.rs"),
            include_str!("bits.rs"),
            include_str!("lists.rs"),
            include_str!("reduce.rs"),
            include_str!("tables.rs"),
            include_str!("vectors.rs"),
            include_str!("analysis.rs"),
            include_str!("arrow.rs"),
            include_str!("hist.rs"),
            include_str!("root.rs"),
        ];
        let mut named = 0;
        for source in sources {
            let public_section = source.split("#[cfg(test)]").next().unwrap_or(source);
            for line in public_section.lines() {
                let Some(rest) = line.trim_start().strip_prefix("pub fn ") else {
                    continue;
                };
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                let forms = [
                    format!("`{name}"),
                    format!(".{name}("),
                    format!("::{name}("),
                ];
                assert!(
                    forms.iter().any(|form| readme.contains(form.as_str())),
                    "the README does not name {name}"
                );
                named += 1;
            }
        }
        assert!(named >= 300, "only {named} public functions found");
    }

    #[test]
    fn offset_helpers_and_validation() {
        assert_eq!(counts(&[]), Vec::<usize>::new());
        assert_eq!(counts(&[0]), Vec::<usize>::new());
        assert_eq!(counts(&[0, 3, 3, 5]), [3, 0, 2]);
        assert_eq!(counts(&[2, 5, 5, 7]), [3, 0, 2]);

        assert_eq!(counts_to_offsets(&[3, 0, 2]), [0, 3, 3, 5]);
        assert_eq!(counts_to_offsets(&[3u32, 0, 2]), [0, 3, 3, 5]);
        assert_eq!(counts_to_offsets(&[3u64, 0, 2]), [0, 3, 3, 5]);
        assert_eq!(counts_to_offsets(&[-1i32, 2, -5, 1]), [0, 0, 2, 2, 3]);
        assert_eq!(counts_to_offsets(&[Some(2), None, Some(1)]), [0, 2, 2, 3]);

        assert_eq!(validate_offsets(&[], 0), Err(LayoutError::EmptyOffsets));
        assert_eq!(
            validate_offsets(&[0, 3, 2], 5),
            Err(LayoutError::NonMonotonicOffset {
                event: 1,
                start: 3,
                end: 2
            })
        );
        assert_eq!(
            validate_offsets(&[0, 3, 6], 5),
            Err(LayoutError::OffsetOutOfBounds { offset: 6, len: 5 })
        );
        assert_eq!(validate_offsets(&[2, 5, 5, 7], 7), Ok(()));
        assert_eq!(normalize_offsets(&[]), [0]);
        assert_eq!(normalize_offsets(&[2, 5, 5, 7]), [0, 3, 3, 5]);
    }

    #[test]
    fn jagged_and_jagged_slice_including_nonzero_base() {
        let empty = Jagged::<f64>::default();
        assert_eq!(empty.offsets, [0]);
        assert_eq!(empty.events(), 0);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());

        let j = Jagged {
            offsets: vec![0, 3, 3, 5],
            values: vec![10, 20, 30, 40, 50],
        };
        assert_eq!(j.events(), 3);
        assert_eq!(j.len(), 5);
        assert!(!j.is_empty());
        assert_eq!(j.event(0), [10, 20, 30]);
        assert_eq!(&j[2], [40, 50]);
        assert_eq!(j.map(|x| x * 2).values, [20, 40, 60, 80, 100]);

        let view = j.as_slice();
        let sub = view.slice_events(1..3);
        assert_eq!(sub.offsets(), [3, 3, 5]);
        assert_eq!(sub.values(), [10, 20, 30, 40, 50]);
        assert_eq!(sub.active_values(), [40, 50]);
        assert_eq!(sub.events(), 2);
        assert_eq!(sub.len(), 2);
        assert_eq!(sub.counts(), [0, 2]);
        assert_eq!(sub.event(0), &[] as &[i32]);
        assert_eq!(sub.event(1), [40, 50]);

        let normalized = Jagged {
            offsets: vec![0, 0, 2],
            values: vec![40, 50],
        };
        assert_eq!(sub, normalized.as_slice());

        let mapped = sub.map(|x| x + 1);
        assert_eq!(mapped.offsets, [0, 0, 2]);
        assert_eq!(mapped.values, [41, 51]);
    }

    #[test]
    fn typed_plans_apply_and_filter() {
        let sel = Selection {
            offsets: vec![0, 2, 2, 3],
            global_indices: vec![0, 2, 4],
        };
        assert_eq!(sel.events(), 3);
        assert_eq!(sel.len(), 3);
        assert!(!sel.is_empty());
        let src = [10, 20, 30, 40, 50];
        assert_eq!(sel.apply_flat(&src), [10, 30, 50]);
        let gathered = sel.apply(&src);
        assert_eq!(gathered.offsets, [0, 2, 2, 3]);
        assert_eq!(gathered.values, [10, 30, 50]);

        // Order applies cleanly even on a sliced JaggedSlice with offsets[0] > 0.
        let backing_off = [0, 2, 5];
        let backing_val = [99, 98, 30, 10, 20];
        let sliced = JaggedSlice::new(&backing_off, &backing_val).slice_events(1..2);
        let ord = Order {
            offsets: vec![0, 3],
            local_indices: vec![1, 2, 0],
        };
        assert_eq!(ord.events(), 1);
        assert_eq!(ord.len(), 3);
        let reordered = ord.apply(sliced);
        assert_eq!(reordered.offsets, [0, 3]);
        assert_eq!(reordered.values, [10, 20, 30]);

        let pairs = Pairs {
            offsets: vec![0, 3, 3, 4],
            first: vec![0, 0, 1, 3],
            second: vec![1, 2, 2, 4],
        };
        let filtered_pairs = pairs.filter(|a, b| a + b >= 3);
        assert_eq!(filtered_pairs.offsets, [0, 1, 1, 2]);
        assert_eq!(filtered_pairs.first, [1, 3]);
        assert_eq!(filtered_pairs.second, [2, 4]);

        let triplets = Triplets {
            offsets: vec![0, 2, 2],
            first: vec![0, 0],
            second: vec![1, 1],
            third: vec![2, 3],
        };
        let filtered_triplets = triplets.filter(|a, b, c| a + b + c > 3);
        assert_eq!(filtered_triplets.offsets, [0, 1, 1]);
        assert_eq!(filtered_triplets.third, [3]);

        let cart = CartesianPairs {
            offsets: vec![0, 2, 3],
            left: vec![0, 0, 1],
            right: vec![0, 1, 2],
        };
        let filtered_cart = cart.filter(|l, r| l != r);
        assert_eq!(filtered_cart.offsets, [0, 1, 2]);
        assert_eq!(filtered_cart.left, [0, 1]);
        assert_eq!(filtered_cart.right, [1, 2]);
    }

    #[test]
    fn sealed_traits_float_index_bitint() {
        assert_eq!(Float::to_f64(1.5_f32), 1.5_f64);
        assert_eq!(Float::to_f64(2.5_f64), 2.5_f64);

        assert_eq!((-1_i16).to_local_index(), None);
        assert_eq!(3_i16.to_local_index(), Some(3));
        assert_eq!(5_u8.to_local_index(), Some(5));
        assert_eq!(None::<usize>.to_local_index(), None);
        assert_eq!(Some(7_usize).to_local_index(), Some(7));

        fn bit_meta<T: BitInt>() -> (u32, bool) {
            (T::BITS, T::SIGNED)
        }
        assert_eq!(bit_meta::<u8>(), (8, false));
        assert_eq!(bit_meta::<u16>(), (16, false));
        assert_eq!(bit_meta::<u32>(), (32, false));
        assert_eq!(bit_meta::<u64>(), (64, false));
        assert_eq!(bit_meta::<i8>(), (8, true));
        assert_eq!(bit_meta::<i16>(), (16, true));
        assert_eq!(bit_meta::<i32>(), (32, true));
        assert_eq!(bit_meta::<i64>(), (64, true));
        assert_eq!((-1_i16).to_u64_bits(), 0xffff);
        assert_eq!((-1_i8).shr_clamped(8), -1);
        assert_eq!(1_i8.shr_clamped(8), 0);
        assert_eq!(0xff_u8.shr_clamped(8), 0);
        assert_eq!(1_u16.shl_clamped(16), 0);
        assert_eq!(0b1010_u8.bit_and(0b1100), 0b1000);
        assert_eq!(0b1010_u8.bit_or(0b0101), 0b1111);
        assert_eq!(0b1010_u8.bit_xor(0b1100), 0b0110);
        assert_eq!(0_u8.bit_not(), 0xff);
        assert!(0_i32.is_zero());
        assert_eq!(i64::one(), 1);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn core_types_implement_serde() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
        assert_serde::<Jagged<f64>>();
        assert_serde::<Selection>();
        assert_serde::<Order>();
        assert_serde::<Pairs>();
        assert_serde::<Triplets>();
        assert_serde::<CartesianPairs>();
        assert_serde::<vectors::Momentum>();
    }
}
