//! Column operations on plain arrays, written to be read.
//!
//! Lifted from Rapidity `kernels/` on 2026-10-12, where the expression evaluator's fixture
//! compares every operation with Python (`tests/definition.rs`, 143 expressions).
//!
//! Each function here is the Rust form of one NumPy, Awkward Array or Coffea call, and
//! says which in its first line. The functions know nothing of `.rvr` files, expressions or
//! any program: they take slices of numbers and give back vectors of numbers, so a physicist
//! can check a formula without reading anything else.
//!
//! Two layouts are used:
//!
//! - **One value per event**, a plain slice. A formula on such values is written as a
//!   function of one event's numbers, and the caller maps it over the slice.
//! - **A list per event**, a jagged array held as two plain slices: `offsets`, with one more
//!   entry than there are events, and `values`. Event `e` owns
//!   `values[offsets[e]..offsets[e + 1]]`. This is the layout Awkward's `ListOffsetArray`
//!   and the `.rvr` format both use, so no conversion is needed either way.
//!
//! Everything is computed in 64 bits. Where a column is stored in 32 bits, the caller rounds
//! the result once at the end; a chain of 32-bit operations in NumPy can differ from that in
//! the last digit, and the tests allow for it. Nothing here allocates a table of pairs:
//! an operation between two lists walks them and keeps only its answer.
//!
//! No loop here is a loop over the analysis: each one is the "for every event" or "for
//! every member" that a columnar call hides, written out once.
//!
//! Checked against NumPy 2.5.1, Awkward Array 2.12.0, coffea 2026.7.0 and vector 1.8.1, all
//! BSD-3-Clause. Their behaviour was learned from their documentation and by running them; no
//! source text of theirs is copied here.

pub mod angles;
pub mod bits;
pub mod lists;
pub mod tables;
pub mod vectors;

/// A list-per-event result: `offsets` with one more entry than events, and the values of
/// every list laid end to end.
#[derive(Clone, Debug, PartialEq)]
pub struct Jagged<T> {
    pub offsets: Vec<usize>,
    pub values: Vec<T>,
}

/// The number of events a jagged array's offsets describe.
pub fn events(offsets: &[usize]) -> usize {
    offsets.len().saturating_sub(1)
}

/// The members of one event's list, as positions into the values.
pub fn members(offsets: &[usize], event: usize) -> std::ops::Range<usize> {
    offsets[event]..offsets[event + 1]
}

/// The README's examples, compiled and run as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
