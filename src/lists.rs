//! Operations within and across jagged event lists: filtering, selection plans, padding,
//! missing-value handling, sorting, fused gathering, concatenation, combinatorics, and
//! `GenPart` genealogy.

use crate::{
    events, members, normalize_offsets, validate_offsets, CartesianPairs, Float, IndexValue,
    Jagged, JaggedSlice, Order, Pairs, Selection, Triplets,
};
use std::cmp::Ordering;

/// Validates that a non-empty `offsets` slice is monotonically non-decreasing.
#[inline]
fn check_monotonic(offsets: &[usize], context: &str) {
    if !offsets.is_empty() {
        validate_offsets(offsets, usize::MAX)
            .unwrap_or_else(|err| panic!("{context}: invalid offsets: {err}"));
    }
}

/// Validates that a non-empty `offsets` slice is monotonically non-decreasing and bounded
/// by `values_len`.
#[inline]
fn check_offsets(offsets: &[usize], values_len: usize, context: &str) {
    if !offsets.is_empty() {
        validate_offsets(offsets, values_len)
            .unwrap_or_else(|err| panic!("{context}: invalid offsets: {err}"));
    }
}

#[inline(always)]
fn compare_asc<T: PartialOrd + Copy>(a: T, b: T) -> Ordering {
    match a.partial_cmp(&b) {
        Some(ord) => ord,
        None => {
            let a_nan = a.partial_cmp(&a).is_none();
            let b_nan = b.partial_cmp(&b).is_none();
            match (a_nan, b_nan) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => Ordering::Equal,
            }
        }
    }
}

#[inline(always)]
fn compare_desc<T: PartialOrd + Copy>(a: T, b: T) -> Ordering {
    match b.partial_cmp(&a) {
        Some(ord) => ord,
        None => {
            let a_nan = a.partial_cmp(&a).is_none();
            let b_nan = b.partial_cmp(&b).is_none();
            match (a_nan, b_nan) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => Ordering::Equal,
            }
        }
    }
}

/// Order two numbers for a sort, with NaN before everything whichever way the sort runs, as
/// Awkward's sort places it (observed with awkward 2.12.0; NumPy would put it last). Whole
/// numbers are compared as whole numbers, so two large ones a float could not tell apart
/// stay in their true order.
pub(crate) fn compare<T: PartialOrd + Copy>(a: T, b: T, descending: bool) -> Ordering {
    if descending {
        compare_desc(a, b)
    } else {
        compare_asc(a, b)
    }
}

#[inline]
fn comb2(n: usize) -> u128 {
    let n = n as u128;
    if n < 2 {
        0
    } else if n & 1 == 0 {
        (n / 2) * (n - 1)
    } else {
        n * ((n - 1) / 2)
    }
}

#[inline]
fn comb3(n: usize) -> u128 {
    if n < 3 {
        return 0;
    }
    // Among three consecutive integers, at least one is divisible by 2 and one by 3.
    let mut a = n as u128;
    let mut b = (n - 1) as u128;
    let mut c = (n - 2) as u128;
    if a & 1 == 0 {
        a /= 2;
    } else {
        b /= 2;
    }
    if a.is_multiple_of(3) {
        a /= 3;
    } else if b.is_multiple_of(3) {
        b /= 3;
    } else {
        c /= 3;
    }
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .expect("lists::triplet_count: triplet count overflowed u128")
}

#[inline]
fn comb_pair_of_pairs(n: usize) -> u128 {
    if n < 4 {
        return 0;
    }
    // 3 * C(n, 4) = n * (n - 1) * (n - 2) * (n - 3) / 8.
    // Among four consecutive integers, one is divisible by 4 and a distinct one by 2.
    let mut factors = [n as u128, (n - 1) as u128, (n - 2) as u128, (n - 3) as u128];
    let mut div4 = false;
    let mut div2 = false;
    for f in &mut factors {
        if !div4 && (*f & 3) == 0 {
            *f /= 4;
            div4 = true;
        } else if !div2 && (*f & 1) == 0 {
            *f /= 2;
            div2 = true;
        }
    }
    factors
        .into_iter()
        .try_fold(1u128, |acc, f| acc.checked_mul(f))
        .expect("lists::disjoint_pair_of_pairs: count overflowed u128")
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn comb_k_u128(n: usize, k: usize) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 1..=k {
        let num = (n - k + i) as u128;
        let den = i as u128;
        let g = gcd_u128(acc, den);
        acc /= g;
        let rem_den = den / g;
        acc = acc.checked_mul(num / rem_den)?;
    }
    Some(acc)
}

// ============================================================================
// Core internal helpers, indexing, joining, and pairing
// ============================================================================

/// For each event, the position within its list of the least member (or the greatest),
/// counting from 0; `None` for an empty list. Ties go to the first. The scan starts from
/// the first member and moves to any later one that compares less (or greater), so a NaN
/// first member is never replaced and a later NaN never chosen, as Awkward's scan does.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0`.
///
/// Reproduces `ak.argmin(x, axis=1)` and `ak.argmax(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.argmin.html>
pub(crate) fn extreme_at<T: PartialOrd + Copy>(
    offsets: &[usize],
    values: &[T],
    greatest: bool,
) -> Vec<Option<usize>> {
    check_offsets(offsets, values.len(), "lists::extreme_at");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    if greatest {
        for event in 0..n_events {
            let slice = &values[members(offsets, event)];
            let Some(&first) = slice.first() else {
                out.push(None);
                continue;
            };
            let mut best_idx = 0usize;
            let mut best_val = first;
            for (i, &val) in slice.iter().enumerate().skip(1) {
                if val > best_val {
                    best_val = val;
                    best_idx = i;
                }
            }
            out.push(Some(best_idx));
        }
    } else {
        for event in 0..n_events {
            let slice = &values[members(offsets, event)];
            let Some(&first) = slice.first() else {
                out.push(None);
                continue;
            };
            let mut best_idx = 0usize;
            let mut best_val = first;
            for (i, &val) in slice.iter().enumerate().skip(1) {
                if val < best_val {
                    best_val = val;
                    best_idx = i;
                }
            }
            out.push(Some(best_idx));
        }
    }
    out
}

/// For each event, the positions of its members in ascending order of value (or
/// descending), counting from 0. Equal members keep their original order, and NaN comes
/// first either way.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0` and always returns normalized
/// `offsets` starting at `0` (`vec![0]` for empty `&[]`).
///
/// Reproduces `ak.argsort(x, axis=1)`, which is stable, and `ascending=False` (note the
/// opposite boolean polarity: `descending = true` corresponds to `ascending = False`).
/// Unlike NumPy 2.5 (`NaN` last), `NaN` is placed first in both directions to match Awkward.
/// <https://awkward-array.org/doc/main/reference/generated/ak.argsort.html>
pub(crate) fn order<T: PartialOrd + Copy>(
    offsets: &[usize],
    values: &[T],
    descending: bool,
) -> Jagged<usize> {
    check_offsets(offsets, values.len(), "lists::order");
    let n_events = events(offsets);
    let out_offsets = normalize_offsets(offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out = Vec::with_capacity(total);
    let mut scratch: Vec<(T, usize)> = Vec::new();
    if descending {
        for event in 0..n_events {
            let slice = &values[members(offsets, event)];
            match slice.len() {
                0 => {}
                1 => out.push(0),
                _ => {
                    scratch.clear();
                    for (local, &val) in slice.iter().enumerate() {
                        scratch.push((val, local));
                    }
                    scratch.sort_by(|a, b| compare_desc(a.0, b.0));
                    out.extend(scratch.iter().map(|&(_, local)| local));
                }
            }
        }
    } else {
        for event in 0..n_events {
            let slice = &values[members(offsets, event)];
            match slice.len() {
                0 => {}
                1 => out.push(0),
                _ => {
                    scratch.clear();
                    for (local, &val) in slice.iter().enumerate() {
                        scratch.push((val, local));
                    }
                    scratch.sort_by(|a, b| compare_asc(a.0, b.0));
                    out.extend(scratch.iter().map(|&(_, local)| local));
                }
            }
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out,
    }
}

/// For each event, resolves each event-local position in `positions` to a global position
/// into the target collection's flat values slice; returns `None` where a position is
/// negative, `None`, or past the end of that event's list.
///
/// Accepts native NanoAOD index slices (`i16`, `i32`, `i64`, `usize`, `Option<usize>`, etc.)
/// via [`IndexValue`]. Supports sliced `ListOffsetArray`s with `offsets[0] > 0` or
/// `position_offsets[0] > 0`, and always returns normalized `offsets` starting at `0`
/// (`vec![0]` for empty `&[]`).
///
/// Reproduces `x[index]` with a jagged `index` for positions that exist. Awkward counts a
/// negative position from the end of the list; here it means "no member", so that the `-1`
/// sentinel of NanoAOD cross-references or an unmatched match passes straight through.
/// <https://awkward-array.org/doc/main/user-guide/how-to-filter-jagged.html>
///
/// # Panics
///
/// Panics if `events(offsets) != events(position_offsets)`, if either offset slice is
/// non-monotonic, or if `position_offsets` exceeds `positions.len()`.
pub fn take_indices<I: IndexValue>(
    offsets: &[usize],
    position_offsets: &[usize],
    positions: &[I],
) -> Jagged<Option<usize>> {
    assert_eq!(
        events(offsets),
        events(position_offsets),
        "lists::take_indices: event count mismatch ({} vs {})",
        events(offsets),
        events(position_offsets)
    );
    check_monotonic(offsets, "lists::take_indices (offsets)");
    check_offsets(
        position_offsets,
        positions.len(),
        "lists::take_indices (position_offsets)",
    );
    let out_offsets = normalize_offsets(position_offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out = Vec::with_capacity(total);
    for event in 0..events(position_offsets) {
        let list = members(offsets, event);
        let list_len = list.len();
        let list_start = list.start;
        for &raw in &positions[members(position_offsets, event)] {
            out.push(
                raw.to_local_index()
                    .filter(|&p| p < list_len)
                    .map(|p| list_start + p),
            );
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out,
    }
}

/// For each event, the members of several lists one after another, in the order the lists are
/// given; `None` when the lists do not cover the same number of events. Each list is its
/// offsets and values.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0` and always returns normalized
/// `offsets` starting at `0`.
///
/// Reproduces `ak.concatenate(lists, axis=1)`, which refuses mismatched event counts too.
/// <https://awkward-array.org/doc/main/reference/generated/ak.concatenate.html>
///
/// # Panics
///
/// Panics if any input's non-empty `offsets` slice is non-monotonic or exceeds its `values`
/// slice length.
pub fn join<T: Copy>(lists: &[(&[usize], &[T])]) -> Option<Jagged<T>> {
    let count = lists.first().map_or(0, |(offsets, _)| events(offsets));
    if lists.iter().any(|(offsets, _)| events(offsets) != count) {
        return None;
    }
    let mut total = 0usize;
    for &(offsets, values) in lists {
        if !offsets.is_empty() {
            check_offsets(offsets, values.len(), "lists::join");
            let held = *offsets.last().unwrap() - offsets[0];
            total = total
                .checked_add(held)
                .expect("lists::join: total element count overflowed usize");
        }
    }
    let mut joined = Jagged {
        offsets: Vec::with_capacity(count + 1),
        values: Vec::with_capacity(total),
    };
    joined.offsets.push(0);
    for event in 0..count {
        for &(offsets, values) in lists {
            joined
                .values
                .extend_from_slice(&values[members(offsets, event)]);
        }
        joined.offsets.push(joined.values.len());
    }
    Some(joined)
}

/// Every unordered pair of distinct members within each event, as a symmetric [`Pairs`] table
/// of global positions into `values`: `(0, 1), (0, 2), …, (1, 2), …`. A list of fewer than
/// two members has no pairs.
///
/// Preallocates all buffers from [`pair_count`]. Supports `offsets[0] > 0` (emitting global
/// positions in `offsets[event]..offsets[event + 1]` and normalized `Pairs::offsets` starting
/// at `0`).
///
/// Reproduces `ak.combinations(x, 2)` in lexicographic Awkward order.
/// <https://awkward-array.org/doc/main/reference/generated/ak.combinations.html>
pub fn pairs(offsets: &[usize]) -> Pairs {
    let total = pair_count(offsets);
    let n_events = events(offsets);
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut first = Vec::with_capacity(total);
    let mut second = Vec::with_capacity(total);
    out_offsets.push(0);
    for event in 0..n_events {
        let list = members(offsets, event);
        for a in list.clone() {
            for b in (a + 1)..list.end {
                first.push(a);
                second.push(b);
            }
        }
        out_offsets.push(first.len());
    }
    Pairs {
        offsets: out_offsets,
        first,
        second,
    }
}

/// How many pairs [`pairs`] would make, from the offsets alone:
/// `n * (n - 1) / 2` per event, summed using overflow-safe arithmetic.
///
/// Reproduces `ak.sum(ak.num(ak.combinations(x, 2)))`.
pub fn pair_count(offsets: &[usize]) -> usize {
    check_monotonic(offsets, "lists::pair_count");
    let mut total: u128 = 0;
    for event in 0..events(offsets) {
        let n = members(offsets, event).len();
        total = total
            .checked_add(comb2(n))
            .expect("lists::pair_count: total pair count overflowed u128");
    }
    usize::try_from(total).expect("lists::pair_count: total pair count overflowed usize")
}

// ============================================================================
// Filtering & compaction
// ============================================================================

/// Builds a reusable multi-column [`Selection`] plan keeping elements where `mask` is `true`.
///
/// `mask` must have one entry per active element (`offsets.last() - offsets[0]`), aligned
/// with `values[offsets[0]..offsets.last()]` (which equals `slice.len()` for a
/// [`JaggedSlice`], including sliced views with `offsets[0] > 0`). Returned
/// `Selection::global_indices` stores global positions (`offsets[0] + i`) into the backing
/// `values` slice, and `Selection::offsets` is normalized to start at `0`.
///
/// Reproduces the index selection underlying Awkward jagged boolean masking `x[mask]`,
/// factored out so multiple parallel branches (`pt`, `eta`, `phi`, `mass`, `btag`) share one
/// compaction pass.
/// <https://awkward-array.org/doc/main/user-guide/how-to-filter-jagged.html>
///
/// # Panics
///
/// Panics if `offsets` is non-monotonic or `mask.len()` does not match the active element count.
pub fn select_mask(offsets: &[usize], mask: &[bool]) -> Selection {
    if offsets.is_empty() {
        assert!(
            mask.is_empty(),
            "lists::select_mask: mask length ({}) must equal active element count (0)",
            mask.len()
        );
        return Selection::default();
    }
    check_monotonic(offsets, "lists::select_mask");
    let base = offsets[0];
    let held = *offsets.last().unwrap() - base;
    assert_eq!(
        mask.len(),
        held,
        "lists::select_mask: mask length ({}) must equal active element count ({})",
        mask.len(),
        held
    );
    let n_events = events(offsets);
    let kept = mask.iter().filter(|&&keep| keep).count();
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut global_indices = Vec::with_capacity(kept);
    out_offsets.push(0);
    for event in 0..n_events {
        let start = offsets[event];
        let end = offsets[event + 1];
        for (i, &keep) in mask[(start - base)..(end - base)].iter().enumerate() {
            if keep {
                global_indices.push(start + i);
            }
        }
        out_offsets.push(global_indices.len());
    }
    Selection {
        offsets: out_offsets,
        global_indices,
    }
}

/// Builds a reusable multi-column [`Selection`] plan keeping entire events where
/// `event_mask[event]` is `true` and dropping events where it is `false`.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0`; `Selection::global_indices`
/// stores global positions into the backing `values` slice and `Selection::offsets` starts
/// at `0`.
///
/// Reproduces the index selection underlying Awkward event-level masking `x[event_mask]`.
/// <https://awkward-array.org/doc/main/user-guide/how-to-filter.html>
///
/// # Panics
///
/// Panics if `offsets` is non-monotonic or `event_mask.len() != events(offsets)`.
pub fn select_events(offsets: &[usize], event_mask: &[bool]) -> Selection {
    check_monotonic(offsets, "lists::select_events");
    let n_events = events(offsets);
    assert_eq!(
        event_mask.len(),
        n_events,
        "lists::select_events: event_mask length ({}) must equal event count ({})",
        event_mask.len(),
        n_events
    );
    let mut kept_events = 0usize;
    let mut kept_elems = 0usize;
    for (event, &keep) in event_mask.iter().enumerate() {
        if keep {
            kept_events += 1;
            kept_elems += offsets[event + 1] - offsets[event];
        }
    }
    let mut out_offsets = Vec::with_capacity(kept_events + 1);
    let mut global_indices = Vec::with_capacity(kept_elems);
    out_offsets.push(0);
    for (event, &keep) in event_mask.iter().enumerate() {
        if keep {
            global_indices.extend(offsets[event]..offsets[event + 1]);
            out_offsets.push(global_indices.len());
        }
    }
    Selection {
        offsets: out_offsets,
        global_indices,
    }
}

/// Filters elements of each event's list using a per-element boolean `mask`, shrinking each
/// event's list to only the elements where `mask` is `true`.
///
/// `mask` has one entry per active element (`offsets.last() - offsets[0]`), aligned with
/// `values[offsets[0]..offsets.last()]`. Output `offsets` are normalized to start at `0`.
///
/// Reproduces Awkward jagged boolean filtering `x[mask]`.
/// <https://awkward-array.org/doc/main/user-guide/how-to-filter-jagged.html>
///
/// # Panics
///
/// Panics if `offsets` is non-monotonic or exceeds `values.len()`, or if `mask.len()` does
/// not equal the active element count.
pub fn filter<T: Copy>(offsets: &[usize], values: &[T], mask: &[bool]) -> Jagged<T> {
    if offsets.is_empty() {
        assert!(
            mask.is_empty(),
            "lists::filter: mask length ({}) must equal active element count (0)",
            mask.len()
        );
        return Jagged::default();
    }
    check_offsets(offsets, values.len(), "lists::filter");
    let base = offsets[0];
    let held = *offsets.last().unwrap() - base;
    assert_eq!(
        mask.len(),
        held,
        "lists::filter: mask length ({}) must equal active element count ({})",
        mask.len(),
        held
    );
    let n_events = events(offsets);
    let kept = mask.iter().filter(|&&keep| keep).count();
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut out_values = Vec::with_capacity(kept);
    out_offsets.push(0);
    for event in 0..n_events {
        let start = offsets[event];
        let end = offsets[event + 1];
        for (&val, &keep) in values[start..end]
            .iter()
            .zip(&mask[(start - base)..(end - base)])
        {
            if keep {
                out_values.push(val);
            }
        }
        out_offsets.push(out_values.len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Filters entire events using a per-event boolean `event_mask`, keeping only events where
/// `event_mask[event]` is `true`.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0` and always returns normalized
/// `offsets` starting at `0`.
///
/// Reproduces Awkward event-level boolean filtering `x[event_mask]`.
/// <https://awkward-array.org/doc/main/user-guide/how-to-filter.html>
///
/// # Panics
///
/// Panics if `offsets` is non-monotonic or exceeds `values.len()`, or if
/// `event_mask.len() != events(offsets)`.
pub fn filter_events<T: Copy>(offsets: &[usize], values: &[T], event_mask: &[bool]) -> Jagged<T> {
    check_offsets(offsets, values.len(), "lists::filter_events");
    let n_events = events(offsets);
    assert_eq!(
        event_mask.len(),
        n_events,
        "lists::filter_events: event_mask length ({}) must equal event count ({})",
        event_mask.len(),
        n_events
    );
    let mut kept_events = 0usize;
    let mut kept_elems = 0usize;
    for (event, &keep) in event_mask.iter().enumerate() {
        if keep {
            kept_events += 1;
            kept_elems += offsets[event + 1] - offsets[event];
        }
    }
    let mut out_offsets = Vec::with_capacity(kept_events + 1);
    let mut out_values = Vec::with_capacity(kept_elems);
    out_offsets.push(0);
    for (event, &keep) in event_mask.iter().enumerate() {
        if keep {
            out_values.extend_from_slice(&values[members(offsets, event)]);
            out_offsets.push(out_values.len());
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Keeps at most the first `max_len` elements of every event's list.
///
/// Events shorter than `max_len` are kept as-is; `max_len == 0` produces empty lists for all
/// events. Supports `offsets[0] > 0` and returns normalized `offsets` starting at `0`.
///
/// Reproduces Awkward prefix slicing `x[:, :max_len]` (e.g., `jets[:, :4]`).
pub fn slice_prefix<T: Copy>(offsets: &[usize], values: &[T], max_len: usize) -> Jagged<T> {
    check_offsets(offsets, values.len(), "lists::slice_prefix");
    let n_events = events(offsets);
    let total: usize = (0..n_events)
        .map(|event| members(offsets, event).len().min(max_len))
        .sum();
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut out_values = Vec::with_capacity(total);
    out_offsets.push(0);
    for event in 0..n_events {
        let range = members(offsets, event);
        let take_n = range.len().min(max_len);
        out_values.extend_from_slice(&values[range.start..(range.start + take_n)]);
        out_offsets.push(out_values.len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Returns the first element of each event's list, or `None` if the event's list is empty.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0`.
///
/// Reproduces `ak.firsts(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.firsts.html>
pub fn firsts<T: Copy>(offsets: &[usize], values: &[T]) -> Vec<Option<T>> {
    nth(offsets, values, 0)
}

/// Returns the 0-based `k`-th element of each event's list, or `None` if the event has
/// `k` or fewer elements.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0`.
///
/// Reproduces `ak.pad_none(x, k + 1, axis=1)[:, k]`.
pub fn nth<T: Copy>(offsets: &[usize], values: &[T], k: usize) -> Vec<Option<T>> {
    check_offsets(offsets, values.len(), "lists::nth");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        out.push(values[members(offsets, event)].get(k).copied());
    }
    out
}

/// Pads every event's list to at least `target` elements with trailing `None` values,
/// optionally clipping lists longer than `target` when `clip` is `true`.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0` and returns normalized `offsets`
/// starting at `0`.
///
/// Reproduces `ak.pad_none(x, target, axis=1, clip=clip)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.pad_none.html>
pub fn pad_none<T: Copy>(
    offsets: &[usize],
    values: &[T],
    target: usize,
    clip: bool,
) -> Jagged<Option<T>> {
    check_offsets(offsets, values.len(), "lists::pad_none");
    let n_events = events(offsets);
    let total: usize = (0..n_events)
        .map(|event| {
            let len = members(offsets, event).len();
            if clip {
                target
            } else {
                len.max(target)
            }
        })
        .try_fold(0usize, |acc, n| acc.checked_add(n))
        .expect("lists::pad_none: total padded length overflowed usize");
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut out_values = Vec::with_capacity(total);
    out_offsets.push(0);
    for event in 0..n_events {
        let slice = &values[members(offsets, event)];
        let kept = if clip {
            slice.len().min(target)
        } else {
            slice.len()
        };
        out_values.extend(slice[..kept].iter().copied().map(Some));
        if kept < target {
            out_values.resize(out_values.len() + (target - kept), None);
        }
        out_offsets.push(out_values.len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

// ============================================================================
// Missing values & elementwise operations
// ============================================================================

/// Removes all `None` elements from each event's list, preserving event boundaries in a
/// normalized [`Jagged`] result.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0`.
///
/// Reproduces `ak.drop_none(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.drop_none.html>
pub fn drop_none<T: Copy>(offsets: &[usize], values: &[Option<T>]) -> Jagged<T> {
    check_offsets(offsets, values.len(), "lists::drop_none");
    let n_events = events(offsets);
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut out_values = Vec::new();
    out_offsets.push(0);
    for event in 0..n_events {
        for opt in &values[members(offsets, event)] {
            if let Some(val) = *opt {
                out_values.push(val);
            }
        }
        out_offsets.push(out_values.len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Replaces every `None` in `values` with `fill`.
///
/// Reproduces `ak.fill_none(values, fill)` on a 1D option column.
/// <https://awkward-array.org/doc/main/reference/generated/ak.fill_none.html>
pub fn fill_none<T: Copy>(values: &[Option<T>], fill: T) -> Vec<T> {
    values.iter().map(|opt| opt.unwrap_or(fill)).collect()
}

/// Elementwise conditional selection: chooses `if_true[i]` when `cond[i]` is `true` and
/// `if_false[i]` otherwise.
///
/// Does not propagate `NaN` from the unselected branch.
///
/// Reproduces `np.where(cond, if_true, if_false)` / `ak.where(cond, if_true, if_false)`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.where.html>
///
/// # Panics
///
/// Panics if `cond`, `if_true`, and `if_false` do not all have the same length.
pub fn where_slice<T: Copy>(cond: &[bool], if_true: &[T], if_false: &[T]) -> Vec<T> {
    assert!(
        cond.len() == if_true.len() && cond.len() == if_false.len(),
        "lists::where_slice: length mismatch (cond={}, if_true={}, if_false={})",
        cond.len(),
        if_true.len(),
        if_false.len()
    );
    let mut out = Vec::with_capacity(cond.len());
    for ((&c, &t), &f) in cond.iter().zip(if_true).zip(if_false) {
        out.push(if c { t } else { f });
    }
    out
}

/// Clamps every value into `[min, max]` in `f64` without panicking.
///
/// Matches `np.clip(values, min, max)` (unlike Rust's [`f64::clamp`], which panics on `NaN`
/// or `min > max`):
/// - If `min.is_nan() || max.is_nan()`, every output element is `NaN`.
/// - `NaN` entries in `values` always remain `NaN` (including when `min > max`).
/// - If `min > max`, non-`NaN` entries clamp to `max` (`minimum(maximum(x, min), max)`).
/// - Signed `-0.0` is preserved when `min <= 0.0 <= max`.
///
/// Accepts `&[f32]` or `&[f64]` via [`Float`], widening losslessly to `f64` in registers.
/// <https://numpy.org/doc/stable/reference/generated/numpy.clip.html>
pub fn clip_slice<F: Float>(values: &[F], min: f64, max: f64) -> Vec<f64> {
    if min.is_nan() || max.is_nan() {
        return vec![f64::NAN; values.len()];
    }
    if min > max {
        return values
            .iter()
            .map(|&raw| {
                let x = raw.to_f64();
                if x.is_nan() {
                    f64::NAN
                } else {
                    max
                }
            })
            .collect();
    }
    values
        .iter()
        .map(|&raw| {
            let x = raw.to_f64();
            if x.is_nan() {
                f64::NAN
            } else if x < min {
                min
            } else if x > max {
                max
            } else {
                x
            }
        })
        .collect()
}

/// Replaces `NaN`, `+inf`, and `-inf` with `nan`, `posinf`, and `neginf` respectively,
/// leaving finite values (including `-0.0`) unchanged in `f64`.
///
/// Accepts `&[f32]` or `&[f64]` via [`Float`].
///
/// Reproduces `np.nan_to_num(values, nan=nan, posinf=posinf, neginf=neginf)` and
/// `ak.nan_to_num`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.nan_to_num.html>
pub fn nan_to_num<F: Float>(values: &[F], nan: f64, posinf: f64, neginf: f64) -> Vec<f64> {
    values
        .iter()
        .map(|&raw| {
            let x = raw.to_f64();
            if x.is_nan() {
                nan
            } else if x == f64::INFINITY {
                posinf
            } else if x == f64::NEG_INFINITY {
                neginf
            } else {
                x
            }
        })
        .collect()
}

// ============================================================================
// Structure & broadcasting
// ============================================================================

/// Returns 0-based event-local indices `[0, 1, ..., len - 1]` for every event's list.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0` and always returns normalized
/// `offsets` starting at `0`.
///
/// Reproduces `ak.local_index(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.local_index.html>
pub fn local_index(offsets: &[usize]) -> Jagged<usize> {
    check_monotonic(offsets, "lists::local_index");
    let out_offsets = normalize_offsets(offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out_values = Vec::with_capacity(total);
    for event in 0..events(offsets) {
        out_values.extend(0..members(offsets, event).len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Broadcasts one scalar per event across every element of that event's list.
///
/// Supports sliced `ListOffsetArray`s with `offsets[0] > 0` and returns normalized `offsets`
/// starting at `0`.
///
/// Reproduces `ak.broadcast_arrays(event_values, x)[0]`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.broadcast_arrays.html>
///
/// # Panics
///
/// Panics if `offsets` is non-monotonic or `event_values.len() != events(offsets)`.
pub fn broadcast_event<T: Copy>(offsets: &[usize], event_values: &[T]) -> Jagged<T> {
    check_monotonic(offsets, "lists::broadcast_event");
    let n_events = events(offsets);
    assert_eq!(
        event_values.len(),
        n_events,
        "lists::broadcast_event: event_values length ({}) must equal event count ({})",
        event_values.len(),
        n_events
    );
    let out_offsets = normalize_offsets(offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out_values = Vec::with_capacity(total);
    for (event, &val) in event_values.iter().enumerate() {
        let len = members(offsets, event).len();
        out_values.resize(out_values.len() + len, val);
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Flattens one level of jagged structure by returning the active elements
/// `values[offsets[0]..offsets.last()]` as a flat `Vec<T>`.
///
/// For empty `offsets` (`&[]`), returns an empty `Vec`.
///
/// Reproduces `ak.flatten(x, axis=1)` on non-option `ListOffsetArray`s.
/// <https://awkward-array.org/doc/main/reference/generated/ak.flatten.html>
pub fn flatten<T: Copy>(offsets: &[usize], values: &[T]) -> Vec<T> {
    if offsets.is_empty() {
        return Vec::new();
    }
    check_offsets(offsets, values.len(), "lists::flatten");
    let start = offsets[0];
    let end = *offsets.last().unwrap();
    values[start..end].to_vec()
}

/// Stacks multiple jagged chunks vertically (along the event axis), returning a single
/// normalized [`Jagged`] array.
///
/// Each chunk may independently have `offsets[0] > 0`, zero events (`&[0]` or `&[]`), or
/// arbitrary list lengths.
///
/// Reproduces `ak.concatenate(chunks, axis=0)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.concatenate.html>
///
/// # Panics
///
/// Panics if any chunk's non-empty `offsets` slice is non-monotonic or exceeds its `values`
/// length.
pub fn concat_events<T: Copy>(chunks: &[(&[usize], &[T])]) -> Jagged<T> {
    let mut total_events = 0usize;
    let mut total_values = 0usize;
    for &(offsets, values) in chunks {
        if !offsets.is_empty() {
            check_offsets(offsets, values.len(), "lists::concat_events");
            total_events = total_events
                .checked_add(events(offsets))
                .expect("lists::concat_events: total event count overflowed usize");
            let held = *offsets.last().unwrap() - offsets[0];
            total_values = total_values
                .checked_add(held)
                .expect("lists::concat_events: total element count overflowed usize");
        }
    }
    let mut out_offsets = Vec::with_capacity(total_events + 1);
    let mut out_values = Vec::with_capacity(total_values);
    out_offsets.push(0);
    for &(offsets, values) in chunks {
        if offsets.is_empty() {
            continue;
        }
        let base = offsets[0];
        let end = *offsets.last().unwrap();
        let shift = out_values.len();
        out_values.extend_from_slice(&values[base..end]);
        for &o in &offsets[1..] {
            out_offsets.push(shift + (o - base));
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Computes the lengths of consecutive runs of equal elements within each event's list.
///
/// Uses [`PartialEq`], so IEEE `NaN != NaN` produces a run of length `1` per `NaN`, matching
/// `ak.run_lengths` (observed with Awkward 2.12.0). Supports `offsets[0] > 0` and returns
/// normalized `offsets` starting at `0`.
///
/// Reproduces `ak.run_lengths(x)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.run_lengths.html>
pub fn run_lengths<T: PartialEq>(offsets: &[usize], values: &[T]) -> Jagged<usize> {
    check_offsets(offsets, values.len(), "lists::run_lengths");
    let n_events = events(offsets);
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut out_values = Vec::new();
    out_offsets.push(0);
    for event in 0..n_events {
        let slice = &values[members(offsets, event)];
        if !slice.is_empty() {
            let mut run = 1usize;
            for pair in slice.windows(2) {
                if pair[0] == pair[1] {
                    run += 1;
                } else {
                    out_values.push(run);
                    run = 1;
                }
            }
            out_values.push(run);
        }
        out_offsets.push(out_values.len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

// ============================================================================
// Sorting & fused 1-pass gathering
// ============================================================================

/// Returns a typed per-event local permutation [`Order`] sorting each event in ascending
/// order (stable, `NaN` placed first).
///
/// Supports `offsets[0] > 0` and normalizes output `offsets` to start at `0`.
///
/// Reproduces `ak.argsort(x, axis=1, ascending=True, stable=True)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.argsort.html>
pub fn argsort_asc<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Order {
    let ord = order(offsets, values, false);
    Order {
        offsets: ord.offsets,
        local_indices: ord.values,
    }
}

/// Returns a typed per-event local permutation [`Order`] sorting each event in descending
/// order (stable, `NaN` placed first).
///
/// Supports `offsets[0] > 0` and normalizes output `offsets` to start at `0`.
///
/// Reproduces `ak.argsort(x, axis=1, ascending=False, stable=True)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.argsort.html>
pub fn argsort_desc<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Order {
    let ord = order(offsets, values, true);
    Order {
        offsets: ord.offsets,
        local_indices: ord.values,
    }
}

/// Sorts each event's list of values in ascending order (stable, `NaN` placed first).
///
/// Supports `offsets[0] > 0` and normalizes output `offsets` to start at `0`.
///
/// Reproduces `ak.sort(x, axis=1, ascending=True, stable=True)` (unlike NumPy 2.5, which
/// places `NaN` last).
/// <https://awkward-array.org/doc/main/reference/generated/ak.sort.html>
pub fn sort_asc<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Jagged<T> {
    if offsets.is_empty() {
        return Jagged::default();
    }
    check_offsets(offsets, values.len(), "lists::sort_asc");
    let out_offsets = normalize_offsets(offsets);
    let mut out_values = values[offsets[0]..*offsets.last().unwrap()].to_vec();
    for event in 0..events(&out_offsets) {
        out_values[members(&out_offsets, event)].sort_by(|a, b| compare_asc(*a, *b));
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Sorts each event's list of values in descending order (stable, `NaN` placed first).
///
/// Supports `offsets[0] > 0` and normalizes output `offsets` to start at `0`.
///
/// Reproduces `ak.sort(x, axis=1, ascending=False, stable=True)` (unlike NumPy 2.5, which
/// places `NaN` last).
/// <https://awkward-array.org/doc/main/reference/generated/ak.sort.html>
pub fn sort_desc<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Jagged<T> {
    if offsets.is_empty() {
        return Jagged::default();
    }
    check_offsets(offsets, values.len(), "lists::sort_desc");
    let out_offsets = normalize_offsets(offsets);
    let mut out_values = values[offsets[0]..*offsets.last().unwrap()].to_vec();
    for event in 0..events(&out_offsets) {
        out_values[members(&out_offsets, event)].sort_by(|a, b| compare_desc(*a, *b));
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// Reorders every event's list according to a typed local permutation plan [`Order`].
///
/// Supports `offsets[0] > 0` and returns normalized `offsets` starting at `0`.
///
/// Reproduces `values[order]` for an `ak.argsort` result.
///
/// # Panics
///
/// Panics if `offsets` is non-monotonic or exceeds `values.len()`, if
/// `events(offsets) != order.events()`, or if any local index in `order` is out of bounds for
/// its event.
pub fn permute<T: Copy>(offsets: &[usize], values: &[T], order: &Order) -> Jagged<T> {
    if offsets.is_empty() {
        assert_eq!(
            order.events(),
            0,
            "lists::permute: event count mismatch (0 vs {})",
            order.events()
        );
        return Jagged::default();
    }
    let slice = JaggedSlice::new(offsets, values);
    order.apply(slice)
}

/// Fused single-pass gather of values at event-local `positions`, returning `None` where a
/// position is negative, `None`, or past the end of that event's list.
///
/// Eliminates the intermediate `Jagged<Option<usize>>` allocation of [`take_indices`] and directly
/// accepts NanoAOD `i16`/`i32`/`i64`/`u8`/`u16`/`u32`/`usize`/`Option<usize>` index slices
/// via [`IndexValue`]. Supports `offsets[0] > 0` and `pos_offsets[0] > 0`.
///
/// Reproduces `values[ak.mask(positions, (positions >= 0) & (positions < ak.num(values)))]`
/// (deliberately mapping negative indices such as NanoAOD `-1` sentinels to `None` rather
/// than wrapping from the end of the list).
///
/// # Panics
///
/// Panics if `events(offsets) != events(pos_offsets)` or if either offset slice is invalid.
pub fn take_values<T: Copy, I: IndexValue>(
    offsets: &[usize],
    values: &[T],
    pos_offsets: &[usize],
    positions: &[I],
) -> Jagged<Option<T>> {
    assert_eq!(
        events(offsets),
        events(pos_offsets),
        "lists::take_values: event count mismatch ({} vs {})",
        events(offsets),
        events(pos_offsets)
    );
    check_offsets(offsets, values.len(), "lists::take_values (values)");
    check_offsets(
        pos_offsets,
        positions.len(),
        "lists::take_values (positions)",
    );
    let out_offsets = normalize_offsets(pos_offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out = Vec::with_capacity(total);
    for event in 0..events(pos_offsets) {
        let slice = &values[members(offsets, event)];
        for &raw in &positions[members(pos_offsets, event)] {
            out.push(raw.to_local_index().and_then(|idx| slice.get(idx).copied()));
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out,
    }
}

/// Fused single-pass gather of values at event-local `positions`, substituting `fill` where a
/// position is negative, `None`, or past the end of that event's list.
///
/// Ideal for NanoAOD cross-references such as `Muon_jetIdx -> Jet_btag` (with `fill = -1.0`)
/// or `GenPart_genPartIdxMother -> GenPart_pdgId` (with `fill = 0`). Accepts any
/// [`IndexValue`] slice and supports `offsets[0] > 0` / `pos_offsets[0] > 0`.
///
/// Reproduces `ak.fill_none(values[ak.mask(positions, positions >= 0)], fill)` (with
/// out-of-bounds indices also mapped to `fill` instead of raising `IndexError`).
///
/// # Panics
///
/// Panics if `events(offsets) != events(pos_offsets)` or if either offset slice is invalid.
pub fn take_values_or<T: Copy, I: IndexValue>(
    offsets: &[usize],
    values: &[T],
    pos_offsets: &[usize],
    positions: &[I],
    fill: T,
) -> Jagged<T> {
    assert_eq!(
        events(offsets),
        events(pos_offsets),
        "lists::take_values_or: event count mismatch ({} vs {})",
        events(offsets),
        events(pos_offsets)
    );
    check_offsets(offsets, values.len(), "lists::take_values_or (values)");
    check_offsets(
        pos_offsets,
        positions.len(),
        "lists::take_values_or (positions)",
    );
    let out_offsets = normalize_offsets(pos_offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out = Vec::with_capacity(total);
    for event in 0..events(pos_offsets) {
        let slice = &values[members(offsets, event)];
        for &raw in &positions[members(pos_offsets, event)] {
            let val = raw
                .to_local_index()
                .and_then(|idx| slice.get(idx).copied())
                .unwrap_or(fill);
            out.push(val);
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out,
    }
}

/// Gathers at most one element per event using a per-event local index slice, returning
/// `None` where the index is negative, `None`, or past the end of that event's list.
///
/// Directly consumes the `Vec<Option<usize>>` output of [`crate::reduce::argmin`],
/// [`crate::reduce::argmax`], [`crate::reduce::nan_argmin`], and
/// [`crate::reduce::nan_argmax`], as well as integer index slices via [`IndexValue`].
/// Supports `offsets[0] > 0`.
///
/// Reproduces `ak.firsts(values[ak.singletons(per_event_idx)])` (with negative and
/// out-of-bounds indices yielding `None`).
///
/// # Panics
///
/// Panics if `per_event_idx.len() != events(offsets)` or if `offsets` is invalid.
pub fn take_one<T: Copy, I: IndexValue>(
    offsets: &[usize],
    values: &[T],
    per_event_idx: &[I],
) -> Vec<Option<T>> {
    check_offsets(offsets, values.len(), "lists::take_one");
    let n_events = events(offsets);
    assert_eq!(
        per_event_idx.len(),
        n_events,
        "lists::take_one: per_event_idx length ({}) must equal event count ({})",
        per_event_idx.len(),
        n_events
    );
    let mut out = Vec::with_capacity(n_events);
    for (event, &raw) in per_event_idx.iter().enumerate() {
        let slice = &values[members(offsets, event)];
        out.push(raw.to_local_index().and_then(|idx| slice.get(idx).copied()));
    }
    out
}

// ============================================================================
// Combinatorics
// ============================================================================

/// How many unordered triplets [`triplets`] would make, from the offsets alone:
/// `n * (n - 1) * (n - 2) / 6` per event, summed using overflow-safe arithmetic.
///
/// Reproduces `ak.sum(ak.num(ak.combinations(x, 3)))`.
pub fn triplet_count(offsets: &[usize]) -> usize {
    check_monotonic(offsets, "lists::triplet_count");
    let mut total: u128 = 0;
    for event in 0..events(offsets) {
        let n = members(offsets, event).len();
        total = total
            .checked_add(comb3(n))
            .expect("lists::triplet_count: total triplet count overflowed u128");
    }
    usize::try_from(total).expect("lists::triplet_count: total triplet count overflowed usize")
}

/// Every unordered triplet of distinct members within each event, as a preallocated
/// [`Triplets`] table of global positions into `values` (`a < b < c` in lexicographic order).
///
/// Supports `offsets[0] > 0` and normalizes `Triplets::offsets` to start at `0`.
///
/// Reproduces `ak.combinations(x, 3)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.combinations.html>
pub fn triplets(offsets: &[usize]) -> Triplets {
    let total = triplet_count(offsets);
    let n_events = events(offsets);
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut first = Vec::with_capacity(total);
    let mut second = Vec::with_capacity(total);
    let mut third = Vec::with_capacity(total);
    out_offsets.push(0);
    for event in 0..n_events {
        let list = members(offsets, event);
        for a in list.clone() {
            for b in (a + 1)..list.end {
                for c in (b + 1)..list.end {
                    first.push(a);
                    second.push(b);
                    third.push(c);
                }
            }
        }
        out_offsets.push(first.len());
    }
    Triplets {
        offsets: out_offsets,
        first,
        second,
        third,
    }
}

/// Every unordered `k`-combination of distinct members within each event, in lexicographic
/// Awkward order, as global positions into `values`.
///
/// For `k == 0`, emits one empty combination `vec![]` per event (`C(n, 0) = 1`, matching
/// Python's `itertools.combinations`; note that Awkward 2.12's `ak.combinations(x, 0)` raises
/// `ValueError`). For `k >= 1`, reproduces `ak.combinations(x, k)`. For `k == 2` and `k == 3`,
/// prefer [`pairs`] and [`triplets`] to avoid per-tuple `Vec` allocations.
///
/// Supports `offsets[0] > 0` and returns normalized `offsets` starting at `0`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.combinations.html>
pub fn combinations(offsets: &[usize], k: usize) -> Jagged<Vec<usize>> {
    check_monotonic(offsets, "lists::combinations");
    let n_events = events(offsets);
    let mut total_u128: u128 = 0;
    for event in 0..n_events {
        let n = members(offsets, event).len();
        let c = comb_k_u128(n, k).expect("lists::combinations: combination count overflowed u128");
        total_u128 = total_u128
            .checked_add(c)
            .expect("lists::combinations: total combination count overflowed u128");
    }
    let total = usize::try_from(total_u128)
        .expect("lists::combinations: total combination count overflowed usize");
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut out_values = Vec::with_capacity(total);
    out_offsets.push(0);

    if k == 0 {
        for _ in 0..n_events {
            out_values.push(Vec::new());
            out_offsets.push(out_values.len());
        }
        return Jagged {
            offsets: out_offsets,
            values: out_values,
        };
    }

    let mut combo = vec![0usize; k];
    for event in 0..n_events {
        let range = members(offsets, event);
        let n = range.len();
        if n >= k {
            let start = range.start;
            let end = range.end;
            for (i, slot) in combo.iter_mut().enumerate() {
                *slot = start + i;
            }
            loop {
                out_values.push(combo.clone());
                let mut pivot = k;
                while pivot > 0 {
                    pivot -= 1;
                    if combo[pivot] < end - k + pivot {
                        combo[pivot] += 1;
                        for j in (pivot + 1)..k {
                            combo[j] = combo[j - 1] + 1;
                        }
                        break;
                    }
                    if pivot == 0 {
                        pivot = usize::MAX;
                        break;
                    }
                }
                if pivot == usize::MAX {
                    break;
                }
            }
        }
        out_offsets.push(out_values.len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// How many cross-collection pairs [`cartesian`] would make: `sum_e (|A_e| * |B_e|)`.
///
/// Reproduces `ak.sum(ak.num(ak.cartesian([a, b], axis=1)))`.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if either offset slice is
/// non-monotonic, or if the total count overflows `usize`.
pub fn cartesian_count(a_offsets: &[usize], b_offsets: &[usize]) -> usize {
    assert_eq!(
        events(a_offsets),
        events(b_offsets),
        "lists::cartesian_count: event count mismatch ({} vs {})",
        events(a_offsets),
        events(b_offsets)
    );
    check_monotonic(a_offsets, "lists::cartesian_count (a_offsets)");
    check_monotonic(b_offsets, "lists::cartesian_count (b_offsets)");
    let mut total: u128 = 0;
    for event in 0..events(a_offsets) {
        let na = members(a_offsets, event).len() as u128;
        let nb = members(b_offsets, event).len() as u128;
        total = total
            .checked_add(na * nb)
            .expect("lists::cartesian_count: total pair count overflowed u128");
    }
    usize::try_from(total).expect("lists::cartesian_count: total pair count overflowed usize")
}

/// Cross-collection Cartesian product within each event, returning a preallocated
/// [`CartesianPairs`] table of global positions into collections A and B in row-major order.
///
/// Supports `a_offsets[0] > 0` and `b_offsets[0] > 0`, returning normalized `offsets`
/// starting at `0`.
///
/// Reproduces `ak.cartesian([a, b], axis=1, nested=False)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.cartesian.html>
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)` or if either offset slice is
/// non-monotonic.
pub fn cartesian(a_offsets: &[usize], b_offsets: &[usize]) -> CartesianPairs {
    let total = cartesian_count(a_offsets, b_offsets);
    let n_events = events(a_offsets);
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut left = Vec::with_capacity(total);
    let mut right = Vec::with_capacity(total);
    out_offsets.push(0);
    for event in 0..n_events {
        let a_range = members(a_offsets, event);
        let b_range = members(b_offsets, event);
        for a in a_range {
            for b in b_range.clone() {
                left.push(a);
                right.push(b);
            }
        }
        out_offsets.push(left.len());
    }
    CartesianPairs {
        offsets: out_offsets,
        left,
        right,
    }
}

/// Every unordered disjoint pair of unordered pairs `([a, b], [c, d])` within each event,
/// satisfying `a < b`, `c < d`, `a < c`, and `{a, b} ∩ {c, d} = ∅`, using global positions
/// into `values`.
///
/// For an event of length `n`, yields `3 * C(n, 4) = n(n - 1)(n - 2)(n - 3) / 8` distinct
/// 4-body pairings (`0` for `n < 4`, `3` for `n == 4`, `15` for `n == 5`), matching the
/// exact `H -> ZZ -> 4l` and `HH -> 4b` pairing topology without double-counting swapped
/// pairs.
///
/// Supports `offsets[0] > 0` and returns normalized `offsets` starting at `0`.
pub fn disjoint_pair_of_pairs(offsets: &[usize]) -> Jagged<([usize; 2], [usize; 2])> {
    check_monotonic(offsets, "lists::disjoint_pair_of_pairs");
    let n_events = events(offsets);
    let mut total_u128: u128 = 0;
    for event in 0..n_events {
        let n = members(offsets, event).len();
        total_u128 = total_u128
            .checked_add(comb_pair_of_pairs(n))
            .expect("lists::disjoint_pair_of_pairs: total count overflowed u128");
    }
    let total = usize::try_from(total_u128)
        .expect("lists::disjoint_pair_of_pairs: total count overflowed usize");
    let mut out_offsets = Vec::with_capacity(n_events + 1);
    let mut out_values = Vec::with_capacity(total);
    out_offsets.push(0);
    for event in 0..n_events {
        let range = members(offsets, event);
        let start = range.start;
        let end = range.end;
        for a in start..end {
            for b in (a + 1)..end {
                for c in (a + 1)..end {
                    if c == b {
                        continue;
                    }
                    for d in (c + 1)..end {
                        if d == b {
                            continue;
                        }
                        out_values.push(([a, b], [c, d]));
                    }
                }
            }
        }
        out_offsets.push(out_values.len());
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

// ============================================================================
// Native GenPart genealogy (cycle-guarded)
// ============================================================================

/// For each generator particle in an event, walks `mother_idx` while the mother has the same
/// signed `pdg_id` and returns the **event-local** index of the first ancestor with a
/// different `pdg_id`, or `None` if no such ancestor exists.
///
/// Guarded against malformed cycles (self-loops or multi-node cycles) by capping traversal at
/// `event_len` steps, and safely treats negative indices (NanoAOD `-1` root sentinel), `None`,
/// and out-of-bounds indices as terminating the walk. Supports `offsets[0] > 0` and accepts
/// native `i16`/`i32`/`i64`/`usize`/`Option<usize>` mother columns via [`IndexValue`].
///
/// Reproduces Coffea's `GenParticle.distinctParent` index lookup without Numba.
/// <https://coffeateam.github.io/coffea/api/coffea.nanoevents.methods.nanoaod.GenParticle.html>
pub fn distinct_parent<I: IndexValue>(
    offsets: &[usize],
    mother_idx: &[I],
    pdg_id: &[i32],
) -> Jagged<Option<usize>> {
    check_offsets(
        offsets,
        mother_idx.len(),
        "lists::distinct_parent (mother_idx)",
    );
    check_offsets(offsets, pdg_id.len(), "lists::distinct_parent (pdg_id)");
    let out_offsets = normalize_offsets(offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out_values = Vec::with_capacity(total);
    for event in 0..events(offsets) {
        let range = members(offsets, event);
        let mothers = &mother_idx[range.clone()];
        let pdgs = &pdg_id[range];
        let n = mothers.len();
        for i in 0..n {
            let own_pdg = pdgs[i];
            let mut cur = mothers[i].to_local_index();
            let mut steps = 0usize;
            let mut found = None;
            while let Some(m) = cur {
                if m >= n || steps >= n {
                    break;
                }
                if pdgs[m] != own_pdg {
                    found = Some(m);
                    break;
                }
                cur = mothers[m].to_local_index();
                steps += 1;
            }
            out_values.push(found);
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// For each generator particle in an event, walks its `mother_idx` chain (strict ancestors,
/// starting from its direct mother) and returns `true` if any ancestor has `pdg_id` matching
/// `target_pdg` (comparing `|pdg_id| == |target_pdg|` when `abs_pdg` is `true`, or exact
/// signed equality when `abs_pdg` is `false`).
///
/// Guarded against cycles by capping traversal at `event_len` steps; negative, `None`, or
/// out-of-bounds mother indices terminate the walk cleanly. Uses `unsigned_abs()` so
/// `i32::MIN` never panics. Supports `offsets[0] > 0`.
///
/// Replaces iterative `GenPart` ancestor-tagging loops in CMS analyses (e.g., checking
/// whether a lepton originates from a `W`/`Z`/`tau`/`b` decay).
pub fn has_ancestor<I: IndexValue>(
    offsets: &[usize],
    mother_idx: &[I],
    pdg_id: &[i32],
    target_pdg: i32,
    abs_pdg: bool,
) -> Jagged<bool> {
    check_offsets(
        offsets,
        mother_idx.len(),
        "lists::has_ancestor (mother_idx)",
    );
    check_offsets(offsets, pdg_id.len(), "lists::has_ancestor (pdg_id)");
    let out_offsets = normalize_offsets(offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out_values = Vec::with_capacity(total);
    let target_abs = target_pdg.unsigned_abs();
    for event in 0..events(offsets) {
        let range = members(offsets, event);
        let mothers = &mother_idx[range.clone()];
        let pdgs = &pdg_id[range];
        let n = mothers.len();
        for i in 0..n {
            let mut cur = mothers[i].to_local_index();
            let mut steps = 0usize;
            let mut matched = false;
            while let Some(m) = cur {
                if m >= n || steps >= n {
                    break;
                }
                let hit = if abs_pdg {
                    pdgs[m].unsigned_abs() == target_abs
                } else {
                    pdgs[m] == target_pdg
                };
                if hit {
                    matched = true;
                    break;
                }
                cur = mothers[m].to_local_index();
                steps += 1;
            }
            out_values.push(matched);
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

/// For each particle in an event, collects the **event-local** indices (in ascending order)
/// of all particles whose direct `mother_idx` points to it.
///
/// Negative (`-1`), `None`, and out-of-bounds mother indices are safely ignored. Supports
/// `offsets[0] > 0` and returns normalized `offsets` starting at `0`.
///
/// Reproduces Coffea's `GenParticle.children` local index lists.
/// <https://coffeateam.github.io/coffea/api/coffea.nanoevents.methods.nanoaod.GenParticle.html>
pub fn children<I: IndexValue>(offsets: &[usize], mother_idx: &[I]) -> Jagged<Vec<usize>> {
    check_offsets(offsets, mother_idx.len(), "lists::children");
    let out_offsets = normalize_offsets(offsets);
    let total = *out_offsets.last().unwrap_or(&0);
    let mut out_values: Vec<Vec<usize>> = Vec::with_capacity(total);
    for event in 0..events(offsets) {
        let mothers = &mother_idx[members(offsets, event)];
        let n = mothers.len();
        let base_out = out_values.len();
        out_values.resize_with(base_out + n, Vec::new);
        for (child_local, &mom) in mothers.iter().enumerate() {
            if let Some(m) = mom.to_local_index() {
                if m < n {
                    out_values[base_out + m].push(child_local);
                }
            }
        }
    }
    Jagged {
        offsets: out_offsets,
        values: out_values,
    }
}

// ============================================================================
// Fluent JaggedSlice<'a, T> methods
// ============================================================================

impl<'a, T> JaggedSlice<'a, T> {
    /// Filters elements within each event using a boolean `mask` of length `self.len()`,
    /// aligned with `self.active_values()`.
    ///
    /// Delegates to [`filter`]. Reproduces `x[mask]`.
    pub fn filter(self, mask: &[bool]) -> Jagged<T>
    where
        T: Copy,
    {
        filter(self.offsets(), self.values(), mask)
    }

    /// Keeps entire events where `event_mask[event]` is `true`.
    ///
    /// Delegates to [`filter_events`]. Reproduces `x[event_mask]`.
    pub fn filter_events(self, event_mask: &[bool]) -> Jagged<T>
    where
        T: Copy,
    {
        filter_events(self.offsets(), self.values(), event_mask)
    }

    /// Keeps at most the first `max_len` elements of every event's list.
    ///
    /// Delegates to [`slice_prefix`]. Reproduces `x[:, :max_len]`.
    pub fn slice_prefix(self, max_len: usize) -> Jagged<T>
    where
        T: Copy,
    {
        slice_prefix(self.offsets(), self.values(), max_len)
    }

    /// Returns the first element of each event, or `None` if empty.
    ///
    /// Delegates to [`firsts`]. Reproduces `ak.firsts(x, axis=1)`.
    pub fn firsts(self) -> Vec<Option<T>>
    where
        T: Copy,
    {
        firsts(self.offsets(), self.values())
    }

    /// Returns the 0-based `k`-th element of each event, or `None` if out of range.
    ///
    /// Delegates to [`nth`].
    pub fn nth(self, k: usize) -> Vec<Option<T>>
    where
        T: Copy,
    {
        nth(self.offsets(), self.values(), k)
    }

    /// Pads every event's list to at least `target` elements with `None`, optionally clipping
    /// longer lists when `clip` is `true`.
    ///
    /// Delegates to [`pad_none`]. Reproduces `ak.pad_none(x, target, axis=1, clip=clip)`.
    pub fn pad_none(self, target: usize, clip: bool) -> Jagged<Option<T>>
    where
        T: Copy,
    {
        pad_none(self.offsets(), self.values(), target, clip)
    }

    /// Applies a reusable [`Selection`] plan against this view's backing values slice.
    ///
    /// Delegates to [`Selection::apply`].
    pub fn apply(self, selection: &Selection) -> Jagged<T>
    where
        T: Copy,
    {
        selection.apply(self.values())
    }

    /// Reorders each event according to a typed local permutation [`Order`].
    ///
    /// Delegates to [`Order::apply`].
    pub fn permute(self, order: &Order) -> Jagged<T>
    where
        T: Copy,
    {
        order.apply(self)
    }

    /// Fused single-pass gather at jagged event-local `indices`, mapping negative, `None`, or
    /// out-of-bounds indices to `None`.
    ///
    /// Delegates to [`take_values`].
    pub fn take_values<I: IndexValue>(self, indices: JaggedSlice<'_, I>) -> Jagged<Option<T>>
    where
        T: Copy,
    {
        take_values(
            self.offsets(),
            self.values(),
            indices.offsets(),
            indices.values(),
        )
    }

    /// Fused single-pass gather at jagged event-local `indices`, substituting `fill` for
    /// negative, `None`, or out-of-bounds indices.
    ///
    /// Delegates to [`take_values_or`].
    pub fn take_values_or<I: IndexValue>(self, indices: JaggedSlice<'_, I>, fill: T) -> Jagged<T>
    where
        T: Copy,
    {
        take_values_or(
            self.offsets(),
            self.values(),
            indices.offsets(),
            indices.values(),
            fill,
        )
    }

    /// Gathers one element per event using a per-event local index slice (such as `argmin` /
    /// `argmax` output).
    ///
    /// Delegates to [`take_one`].
    pub fn take_one<I: IndexValue>(self, per_event_idx: &[I]) -> Vec<Option<T>>
    where
        T: Copy,
    {
        take_one(self.offsets(), self.values(), per_event_idx)
    }

    /// Returns a typed ascending sort permutation [`Order`] (stable, `NaN` first).
    ///
    /// Delegates to [`argsort_asc`].
    pub fn argsort_asc(self) -> Order
    where
        T: PartialOrd + Copy,
    {
        argsort_asc(self.offsets(), self.values())
    }

    /// Returns a typed descending sort permutation [`Order`] (stable, `NaN` first).
    ///
    /// Delegates to [`argsort_desc`].
    pub fn argsort_desc(self) -> Order
    where
        T: PartialOrd + Copy,
    {
        argsort_desc(self.offsets(), self.values())
    }

    /// Sorts every event's list in ascending order (stable, `NaN` first).
    ///
    /// Delegates to [`sort_asc`].
    pub fn sort_asc(self) -> Jagged<T>
    where
        T: PartialOrd + Copy,
    {
        sort_asc(self.offsets(), self.values())
    }

    /// Sorts every event's list in descending order (stable, `NaN` first).
    ///
    /// Delegates to [`sort_desc`].
    pub fn sort_desc(self) -> Jagged<T>
    where
        T: PartialOrd + Copy,
    {
        sort_desc(self.offsets(), self.values())
    }

    /// Returns all unordered pairs within each event as a symmetric [`Pairs`] table of global
    /// indices into `self.values()`.
    ///
    /// Delegates to [`pairs`].
    pub fn pairs(self) -> Pairs {
        pairs(self.offsets())
    }

    /// Returns all unordered triplets within each event as a [`Triplets`] table of global
    /// indices into `self.values()`.
    ///
    /// Delegates to [`triplets`].
    pub fn triplets(self) -> Triplets {
        triplets(self.offsets())
    }

    /// Returns 0-based event-local indices for each event's list.
    ///
    /// Delegates to [`local_index`].
    pub fn local_index(self) -> Jagged<usize> {
        local_index(self.offsets())
    }

    /// Returns the lengths of consecutive equal runs within each event's list.
    ///
    /// Delegates to [`run_lengths`].
    pub fn run_lengths(self) -> Jagged<usize>
    where
        T: PartialEq,
    {
        run_lengths(self.offsets(), self.values())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_lays_each_events_lists_one_after_another() {
        // ak.concatenate([[[1, 2], [], [3]], [[9], [8], []]], axis=1) is [[1, 2, 9], [8], [3]].
        let joined = join(&[(&[0, 2, 2, 3], &[1, 2, 3]), (&[0, 1, 2, 2], &[9, 8])]).unwrap();
        assert_eq!(joined.offsets, [0, 3, 4, 5]);
        assert_eq!(joined.values, [1, 2, 9, 8, 3]);
        assert_eq!(join::<f64>(&[]).unwrap().offsets, [0]);
        assert_eq!(join::<f64>(&[(&[], &[])]).unwrap().offsets, [0]);
        // Lists over different numbers of events, which ak.concatenate refuses.
        assert_eq!(join(&[(&[0, 1, 2], &[1.0, 2.0]), (&[0, 1], &[3.0])]), None);

        // Non-zero offsets[0] inputs normalize to 0 cleanly.
        let sliced = join(&[
            (&[2, 4, 4, 5], &[99, 98, 1, 2, 3]),
            (&[1, 2, 3, 3], &[77, 9, 8]),
        ])
        .unwrap();
        assert_eq!(sliced.offsets, [0, 3, 4, 5]);
        assert_eq!(sliced.values, [1, 2, 9, 8, 3]);
    }

    #[test]
    #[should_panic(expected = "non-monotonic offsets")]
    fn join_rejects_non_monotonic_offsets_without_underflow() {
        let _ = join(&[(&[0, 5, 2], &[1, 2, 3, 4, 5])]);
    }

    const OFFSETS: [usize; 5] = [0, 3, 4, 4, 7];
    const VALUES: [f64; 7] = [3.0, f64::NAN, 1.0, f64::NAN, 2.0, 2.0, 1.0];

    /// The values awkward 2.12.0 gave for these lists, recorded on 2026-10-12.
    #[test]
    fn the_least_and_greatest_members_are_found_as_awkward_finds_them() {
        assert_eq!(
            extreme_at(&OFFSETS, &VALUES, false),
            [Some(2), Some(0), None, Some(2)]
        );
        assert_eq!(
            extreme_at(&OFFSETS, &VALUES, true),
            [Some(0), Some(0), None, Some(0)]
        );
        // Leading NaN followed by finite values stays at 0 (Awkward parity).
        let lead_nan = [f64::NAN, 1.0, 5.0];
        assert_eq!(extreme_at(&[0, 3], &lead_nan, false), [Some(0)]);
        assert_eq!(extreme_at(&[0, 3], &lead_nan, true), [Some(0)]);
        // Non-zero offsets[0] and empty offsets.
        let sliced_off = [3, 4, 4, 7];
        assert_eq!(
            extreme_at(&sliced_off, &VALUES, false),
            [Some(0), None, Some(2)]
        );
        assert_eq!(
            extreme_at(&sliced_off, &VALUES, true),
            [Some(0), None, Some(0)]
        );
        assert_eq!(extreme_at::<f64>(&[], &[], false), []);
    }

    #[test]
    fn ordering_is_stable_and_puts_nan_first_either_way() {
        let up = order(&OFFSETS, &VALUES, false);
        assert_eq!(up.values, [1, 2, 0, 0, 2, 0, 1]);
        let down = order(&OFFSETS, &VALUES, true);
        assert_eq!(down.values, [1, 0, 2, 0, 0, 1, 2]);
        assert_eq!(up.offsets, OFFSETS);

        // Multiple NaNs preserve relative order; ties preserve relative order.
        let multi = [2.0, f64::NAN, 2.0, f64::NAN, 1.0];
        assert_eq!(order(&[0, 5], &multi, false).values, [1, 3, 4, 0, 2]);
        assert_eq!(order(&[0, 5], &multi, true).values, [1, 3, 0, 2, 4]);

        // B1 fix: non-zero offsets[0] rebases output offsets to 0.
        let sliced = order(&[3, 4, 4, 7], &VALUES, false);
        assert_eq!(sliced.offsets, [0, 1, 1, 4]);
        assert_eq!(sliced.values, [0, 2, 0, 1]);
        assert_eq!(sliced.event(2), [2, 0, 1]);

        // B4 fix: empty &[] normalizes to vec![0].
        let empty = order::<f64>(&[], &[], false);
        assert_eq!(empty.offsets, [0]);
        assert!(empty.values.is_empty());
    }

    #[test]
    fn whole_numbers_too_large_for_a_float_keep_their_order() {
        // 2^53 and 2^53 + 1 are the same number as 64-bit floats.
        let big = 1_i64 << 53;
        let values = [big, big + 1];
        assert_eq!(extreme_at(&[0, 2], &values, true), [Some(1)]);
        assert_eq!(order(&[0, 2], &values, true).values, [1, 0]);
        assert_eq!(sort_desc(&[0, 2], &values).values, [big + 1, big]);
    }

    #[test]
    fn positions_past_the_end_or_negative_take_nothing() {
        let taken = take_indices(&[0, 3, 4, 4], &[0, 2, 4, 4], &[2_i64, 0, 0, -1]);
        assert_eq!(taken.values, [Some(2), Some(0), Some(3), None]);
        assert_eq!(taken.offsets, [0, 2, 4, 4]);
        assert_eq!(take_indices(&[0, 1], &[0, 1], &[1_i64]).values, [None]);

        // Generic IndexValue support: i16, i32, usize, Option<usize>.
        assert_eq!(
            take_indices(&[0, 3, 4, 4], &[0, 2, 4, 4], &[2_i16, 0, 0, -1]).values,
            [Some(2), Some(0), Some(3), None]
        );
        assert_eq!(
            take_indices(&[0, 3, 4, 4], &[0, 2, 4, 4], &[2_i32, 0, 0, -1]).values,
            [Some(2), Some(0), Some(3), None]
        );
        assert_eq!(
            take_indices(&[0, 3, 4], &[0, 2, 3], &[2_usize, 5, 0]).values,
            [Some(2), None, Some(3)]
        );
        assert_eq!(
            take_indices(&[0, 3, 4], &[0, 2, 3], &[Some(2), None, Some(0)]).values,
            [Some(2), None, Some(3)]
        );

        // Non-zero offsets[0] on both data and positions.
        let sliced = take_indices(&[2, 5, 6], &[1, 3, 4], &[99_i16, 2, -1, 0]);
        assert_eq!(sliced.offsets, [0, 2, 3]);
        assert_eq!(sliced.values, [Some(4), None, Some(5)]);

        // Empty &[] normalizes to vec![0].
        let empty = take_indices::<i64>(&[], &[], &[]);
        assert_eq!(empty.offsets, [0]);
        assert!(empty.values.is_empty());
    }

    #[test]
    #[should_panic(expected = "event count mismatch")]
    fn take_indices_rejects_mismatched_event_counts() {
        let _ = take_indices(&[0, 2, 4], &[0, 1], &[0_i64]);
    }

    #[test]
    fn every_pair_is_listed_once_in_awkward_order() {
        let p = pairs(&[0, 4, 5, 5, 7]);
        assert_eq!(p.offsets, [0, 6, 6, 6, 7]);
        assert_eq!(p.first, [0, 0, 0, 1, 1, 2, 5]);
        assert_eq!(p.second, [1, 2, 3, 2, 3, 3, 6]);
        assert_eq!(pair_count(&[0, 4, 5, 5, 7]), 7);

        // Non-zero base and empty offsets.
        let p_sliced = pairs(&[2, 5, 5, 7]);
        assert_eq!(p_sliced.offsets, [0, 3, 3, 4]);
        assert_eq!(p_sliced.first, [2, 2, 3, 5]);
        assert_eq!(p_sliced.second, [3, 4, 4, 6]);
        assert_eq!(pair_count(&[2, 5, 5, 7]), 4);
        assert_eq!(pair_count(&[]), 0);
        assert_eq!(pairs(&[]), Pairs::default());

        // n = 65_537 would overflow 32-bit n*(n-1) before /2; even-factor-first stays exact.
        assert_eq!(pair_count(&[0, 65_537]), 2_147_516_416);
        assert_eq!(comb2(65_537), 2_147_516_416);
    }

    #[test]
    fn filtering_and_selection_plans_including_nonzero_base() {
        let off = [0, 3, 3, 5];
        let pt = [10.0, 50.0, 25.0, 40.0, 15.0];
        let eta = [0.1, 0.2, 0.3, 0.4, 0.5];
        let mask = [false, true, true, true, false];

        let sel = select_mask(&off, &mask);
        assert_eq!(sel.offsets, [0, 2, 2, 3]);
        assert_eq!(sel.global_indices, [1, 2, 3]);
        assert_eq!(sel.apply(&pt).values, [50.0, 25.0, 40.0]);
        assert_eq!(sel.apply(&eta).values, [0.2, 0.3, 0.4]);

        let filt = filter(&off, &pt, &mask);
        assert_eq!(filt, sel.apply(&pt));

        // Sliced view with offsets[0] > 0: mask aligns with active elements!
        let view = JaggedSlice::new(&off, &pt).slice_events(1..3); // offsets = [3, 3, 5], active = [40.0, 15.0]
        let sub_mask = [true, false];
        let sub_sel = select_mask(view.offsets(), &sub_mask);
        assert_eq!(sub_sel.offsets, [0, 0, 1]);
        assert_eq!(sub_sel.global_indices, [3]);
        assert_eq!(view.apply(&sub_sel).values, [40.0]);
        assert_eq!(view.filter(&sub_mask), view.apply(&sub_sel));

        // Event filtering & select_events on sliced view.
        let ev_sel = select_events(view.offsets(), &[false, true]);
        assert_eq!(ev_sel.offsets, [0, 2]);
        assert_eq!(ev_sel.global_indices, [3, 4]);
        assert_eq!(view.apply(&ev_sel).values, [40.0, 15.0]);
        assert_eq!(view.filter_events(&[false, true]).values, [40.0, 15.0]);

        // Empty offsets.
        assert_eq!(select_mask(&[], &[]), Selection::default());
        assert_eq!(select_events(&[], &[]), Selection::default());
        assert_eq!(filter::<f64>(&[], &[], &[]), Jagged::default());
        assert_eq!(filter_events::<f64>(&[], &[], &[]), Jagged::default());
    }

    #[test]
    fn prefix_firsts_nth_and_pad_none() {
        let off = [1, 5, 5, 7];
        let vals = [999, 10, 20, 30, 40, 50, 60];

        let pref = slice_prefix(&off, &vals, 2);
        assert_eq!(pref.offsets, [0, 2, 2, 4]);
        assert_eq!(pref.values, [10, 20, 50, 60]);
        assert_eq!(slice_prefix(&off, &vals, 0).offsets, [0, 0, 0, 0]);
        assert!(slice_prefix(&off, &vals, 0).values.is_empty());

        assert_eq!(firsts(&off, &vals), [Some(10), None, Some(50)]);
        assert_eq!(nth(&off, &vals, 1), [Some(20), None, Some(60)]);
        assert_eq!(nth(&off, &vals, 3), [Some(40), None, None]);
        assert_eq!(nth(&off, &vals, 4), [None, None, None]);

        let padded_no_clip = pad_none(&off, &vals, 3, false);
        assert_eq!(padded_no_clip.offsets, [0, 4, 7, 10]);
        assert_eq!(
            padded_no_clip.values,
            [
                Some(10),
                Some(20),
                Some(30),
                Some(40),
                None,
                None,
                None,
                Some(50),
                Some(60),
                None
            ]
        );

        let padded_clip = pad_none(&off, &vals, 2, true);
        assert_eq!(padded_clip.offsets, [0, 2, 4, 6]);
        assert_eq!(
            padded_clip.values,
            [Some(10), Some(20), None, None, Some(50), Some(60)]
        );
    }

    #[test]
    fn missing_values_and_elementwise_ops() {
        let off = [1, 4, 4, 6];
        let opts = [Some(99), Some(1), None, Some(2), None, Some(3)];
        let dropped = drop_none(&off, &opts);
        assert_eq!(dropped.offsets, [0, 2, 2, 3]);
        assert_eq!(dropped.values, [1, 2, 3]);
        assert_eq!(fill_none(&opts[1..], -1), [1, -1, 2, -1, 3]);

        // where_slice does not propagate NaN from unselected branch.
        let picked = where_slice(
            &[true, false, true],
            &[1.0, f64::NAN, 3.0],
            &[f64::NAN, 2.0, 4.0],
        );
        assert_eq!(picked, [1.0, 2.0, 3.0]);

        // clip_slice: NumPy parity (non-panicking on min > max & NaN bounds, preserves -0.0).
        let clipped_f32 = clip_slice(&[-2.0_f32, -0.0, 0.5, 3.0, f32::NAN], -1.0, 1.0);
        assert_eq!(clipped_f32[0], -1.0);
        assert!(clipped_f32[1] == 0.0 && clipped_f32[1].is_sign_negative());
        assert_eq!(clipped_f32[2], 0.5);
        assert_eq!(clipped_f32[3], 1.0);
        assert!(clipped_f32[4].is_nan());

        let inverted = clip_slice(&[f64::NAN, 0.0, 5.0], 3.0, 1.0);
        assert!(inverted[0].is_nan());
        assert_eq!(inverted[1], 1.0);
        assert_eq!(inverted[2], 1.0);

        let nan_bound = clip_slice(&[0.0, 5.0], f64::NAN, 1.0);
        assert!(nan_bound.iter().all(|v| v.is_nan()));
        let nan_bound2 = clip_slice(&[0.0, 5.0], 0.0, f64::NAN);
        assert!(nan_bound2.iter().all(|v| v.is_nan()));

        // nan_to_num preserves finite values including -0.0.
        let cleaned = nan_to_num(
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0_f32, 2.5],
            0.0,
            999.0,
            -999.0,
        );
        assert_eq!(cleaned[0], 0.0);
        assert_eq!(cleaned[1], 999.0);
        assert_eq!(cleaned[2], -999.0);
        assert!(cleaned[3] == 0.0 && cleaned[3].is_sign_negative());
        assert_eq!(cleaned[4], 2.5);
    }

    #[test]
    fn structure_broadcast_concat_and_run_lengths() {
        let off = [2, 5, 5, 7];
        let loc = local_index(&off);
        assert_eq!(loc.offsets, [0, 3, 3, 5]);
        assert_eq!(loc.values, [0, 1, 2, 0, 1]);

        let bc = broadcast_event(&off, &[100, 200, 300]);
        assert_eq!(bc.offsets, [0, 3, 3, 5]);
        assert_eq!(bc.values, [100, 100, 100, 300, 300]);

        let backing = [9, 8, 10, 20, 30, 40, 50, 7];
        assert_eq!(flatten(&off, &backing), [10, 20, 30, 40, 50]);
        assert_eq!(flatten::<i32>(&[], &[]), [0i32; 0]);

        let cat = concat_events(&[
            (&[0, 2, 2], &[1, 2]),
            (&[], &[]),
            (&[2, 5], &[99, 98, 30, 40, 50]),
        ]);
        assert_eq!(cat.offsets, [0, 2, 2, 5]);
        assert_eq!(cat.values, [1, 2, 30, 40, 50]);
        assert_eq!(concat_events::<i32>(&[]), Jagged::default());

        let runs = run_lengths(&[0, 5, 5], &[1.0, 1.0, f64::NAN, f64::NAN, 2.0]);
        assert_eq!(runs.offsets, [0, 4, 4]);
        assert_eq!(runs.values, [2, 1, 1, 1]);
    }

    #[test]
    fn sorting_permuting_and_fused_gathering() {
        let off = [2, 5, 5, 7];
        let pt = [99.0_f32, 98.0, 20.0, f32::NAN, 50.0, 10.0, 30.0];
        let id = [99, 98, 1, 2, 3, 4, 5];

        let ord_desc = argsort_desc(&off, &pt);
        assert_eq!(ord_desc.offsets, [0, 3, 3, 5]);
        assert_eq!(ord_desc.local_indices, [1, 2, 0, 1, 0]);

        let perm_id = permute(&off, &id, &ord_desc);
        assert_eq!(perm_id.offsets, [0, 3, 3, 5]);
        assert_eq!(perm_id.values, [2, 3, 1, 5, 4]);

        let sorted_asc = sort_asc(&off, &pt);
        assert_eq!(sorted_asc.offsets, [0, 3, 3, 5]);
        assert!(sorted_asc.values[0].is_nan());
        assert_eq!(sorted_asc.values[1..], [20.0, 50.0, 10.0, 30.0]);

        let sorted_desc = sort_desc(&off, &pt);
        assert!(sorted_desc.values[0].is_nan());
        assert_eq!(sorted_desc.values[1..], [50.0, 20.0, 30.0, 10.0]);

        // Fused take_values & take_values_or with i16 NanoAOD -1 sentinels & non-zero base.
        let pos_off = [1, 4, 4, 6];
        let pos_i16 = [99_i16, 2, -1, 9, 1, 0];
        let tv = take_values(&off, &id, &pos_off, &pos_i16);
        assert_eq!(tv.offsets, [0, 3, 3, 5]);
        assert_eq!(tv.values, [Some(3), None, None, Some(5), Some(4)]);

        let tvo = take_values_or(&off, &id, &pos_off, &pos_i16, -999);
        assert_eq!(tvo.offsets, [0, 3, 3, 5]);
        assert_eq!(tvo.values, [3, -999, -999, 5, 4]);

        // take_one directly consumes extreme_at / argmax output.
        let best_idx = extreme_at(&off, &id, true); // [Some(2), None, Some(1)]
        assert_eq!(take_one(&off, &id, &best_idx), [Some(3), None, Some(5)]);
        assert_eq!(take_one(&off, &id, &[-1_i16, 0, 5]), [None, None, None]);
    }

    #[test]
    fn combinatorics_triplets_k_cartesian_and_disjoint_4body() {
        // Triplets on sliced offsets [1, 5, 7, 10] -> event lens [4, 2, 3].
        let off = [1, 5, 7, 10];
        assert_eq!(triplet_count(&off), 5);
        let t = triplets(&off);
        assert_eq!(t.offsets, [0, 4, 4, 5]);
        assert_eq!(t.first, [1, 1, 1, 2, 7]);
        assert_eq!(t.second, [2, 2, 3, 3, 8]);
        assert_eq!(t.third, [3, 4, 4, 4, 9]);

        // Overflow-safe triplet_count: n = 3_000_000 would overflow u64 in n*(n-1)*(n-2).
        assert_eq!(comb3(3_000_000), 4_499_995_500_001_000_000);

        // General k-combinations including k=0, k=1, k=2, k=3, k>n.
        let c0 = combinations(&[0, 2, 2, 3], 0);
        assert_eq!(c0.offsets, [0, 1, 2, 3]);
        assert_eq!(c0.values, vec![Vec::<usize>::new(), vec![], vec![]]);
        assert_eq!(combinations(&[], 0), Jagged::default());

        let c1 = combinations(&[2, 5, 5], 1);
        assert_eq!(c1.offsets, [0, 3, 3]);
        assert_eq!(c1.values, vec![vec![2], vec![3], vec![4]]);

        let c3 = combinations(&off, 3);
        assert_eq!(c3.offsets, t.offsets);
        let expected_c3: Vec<Vec<usize>> = (0..t.len())
            .map(|k| vec![t.first[k], t.second[k], t.third[k]])
            .collect();
        assert_eq!(c3.values, expected_c3);
        assert!(combinations(&off, 5).values.is_empty());

        // Cartesian product with non-zero bases on both sides.
        let a_off = [1, 3, 3, 4];
        let b_off = [2, 5, 6, 8];
        assert_eq!(cartesian_count(&a_off, &b_off), 8);
        let cart = cartesian(&a_off, &b_off);
        assert_eq!(cart.offsets, [0, 6, 6, 8]);
        assert_eq!(cart.left, [1, 1, 1, 2, 2, 2, 3, 3]);
        assert_eq!(cart.right, [2, 3, 4, 2, 3, 4, 6, 7]);

        // Disjoint 4-body pair of pairs: H -> 4l / HH -> 4b.
        let d4 = disjoint_pair_of_pairs(&[1, 5, 8, 13, 19]); // lens [4, 3, 5, 6] -> counts [3, 0, 15, 45]
        assert_eq!(d4.offsets, [0, 3, 3, 18, 63]);
        assert_eq!(
            d4.event(0),
            [([1, 2], [3, 4]), ([1, 3], [2, 4]), ([1, 4], [2, 3])]
        );
        assert!(d4.event(1).is_empty());
        assert_eq!(d4.event(2).len(), 15);
        assert_eq!(d4.event(3).len(), 45);
        for &([a, b], [c, d]) in d4.event(2) {
            assert!(a < b && c < d && a < c);
            assert!(a != c && a != d && b != c && b != d);
            assert!((8..13).contains(&a) && (8..13).contains(&d));
        }
        // Verify uniqueness of all 45 4-body pairings for n = 6.
        let mut uniq = d4.event(3).to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 45);
        assert_eq!(disjoint_pair_of_pairs(&[]), Jagged::default());
    }

    #[test]
    fn genpart_genealogy_including_cycles_and_nonzero_base() {
        // Event 0 (offset 1..6, len 5):
        //   0: Z (23, mom -1)
        //   1: mu- (13, mom 0)
        //   2: mu- copy (13, mom 1)
        //   3: mu- copy (13, mom 2)
        //   4: e+ (-11, mom 0)
        // Event 1 (offset 6..9, len 3): cyclic + self-loop + OOB mother!
        //   0: self-loop (13, mom 0)
        //   1: 2-cycle (15, mom 2)
        //   2: 2-cycle (15, mom 1)
        // Event 2 (offset 9..11, len 2):
        //   0: W- (-24, mom 99 [OOB])
        //   1: mu- (13, mom 0)
        let off = [1, 6, 9, 11];
        let mom: [i16; 11] = [
            99, // padding before offsets[0]
            -1, 0, 1, 2, 0, // event 0
            0, 2, 1, // event 1 (cycles!)
            99, 0, // event 2 (OOB mother)
        ];
        let pdg: [i32; 11] = [
            0, // padding
            23, 13, 13, 13, -11, // event 0
            13, 15, 15, // event 1
            -24, 13, // event 2
        ];

        let dp = distinct_parent(&off, &mom, &pdg);
        assert_eq!(dp.offsets, [0, 5, 8, 10]);
        assert_eq!(dp.event(0), [None, Some(0), Some(0), Some(0), Some(0)]);
        assert_eq!(dp.event(1), [None, None, None]);
        assert_eq!(dp.event(2), [None, Some(0)]);

        let from_z = has_ancestor(&off, &mom, &pdg, 23, false);
        assert_eq!(from_z.event(0), [false, true, true, true, true]);
        assert_eq!(from_z.event(1), [false, false, false]);
        assert_eq!(from_z.event(2), [false, false]);

        let from_w_abs = has_ancestor(&off, &mom, &pdg, 24, true);
        assert_eq!(from_w_abs.event(2), [false, true]);
        let from_w_signed = has_ancestor(&off, &mom, &pdg, 24, false);
        assert_eq!(from_w_signed.event(2), [false, false]);
        // i32::MIN target with abs_pdg=true does not panic.
        let _ = has_ancestor(&off, &mom, &pdg, i32::MIN, true);

        let ch = children(&off, &mom);
        assert_eq!(ch.offsets, [0, 5, 8, 10]);
        assert_eq!(ch.event(0)[0], [1, 4]);
        assert_eq!(ch.event(0)[1], [2]);
        assert_eq!(ch.event(0)[2], [3]);
        assert!(ch.event(0)[3].is_empty());
        assert!(ch.event(0)[4].is_empty());
        assert_eq!(ch.event(1)[0], [0]);
        assert_eq!(ch.event(1)[1], [2]);
        assert_eq!(ch.event(1)[2], [1]);
        assert_eq!(ch.event(2)[0], [1]);
        assert!(ch.event(2)[1].is_empty());
    }

    #[test]
    fn jagged_slice_fluent_methods() {
        let off = [0, 3, 3, 5];
        let vals = [30.0_f64, 10.0, 20.0, 5.0, 5.0];
        let view = JaggedSlice::new(&off, &vals);

        assert_eq!(view.firsts(), [Some(30.0), None, Some(5.0)]);
        assert_eq!(view.nth(2), [Some(20.0), None, None]);
        assert_eq!(view.slice_prefix(1).values, [30.0, 5.0]);
        assert_eq!(view.pad_none(2, true).offsets, [0, 2, 4, 6]);
        assert_eq!(view.local_index().values, [0, 1, 2, 0, 1]);
        assert_eq!(view.run_lengths().values, [1, 1, 1, 2]);
        assert_eq!(view.pairs().len(), 4);
        assert_eq!(view.triplets().len(), 1);

        let asc = view.argsort_asc();
        assert_eq!(view.permute(&asc).values, [10.0, 20.0, 30.0, 5.0, 5.0]);
        assert_eq!(view.sort_asc().values, [10.0, 20.0, 30.0, 5.0, 5.0]);
        assert_eq!(view.sort_desc().values, [30.0, 20.0, 10.0, 5.0, 5.0]);
        let desc = view.argsort_desc();
        assert_eq!(view.permute(&desc), view.sort_desc());

        let idx_off = [0, 2, 2, 3];
        let idx_val = [2_i32, -1, 0];
        let idx_view = JaggedSlice::new(&idx_off, &idx_val);
        assert_eq!(
            view.take_values(idx_view).values,
            [Some(20.0), None, Some(5.0)]
        );
        assert_eq!(
            view.take_values_or(idx_view, -1.0).values,
            [20.0, -1.0, 5.0]
        );
        assert_eq!(
            view.take_one(&[Some(1), None, Some(0)]),
            [Some(10.0), None, Some(5.0)]
        );
    }

    #[test]
    fn empty_and_zero_event_nonzero_base_offsets_normalize_cleanly() {
        let z_off = [5usize];
        let backing = [1.0_f64; 5];
        assert_eq!(order(&z_off, &backing, false), Jagged::default());
        assert_eq!(sort_asc(&z_off, &backing), Jagged::default());
        assert_eq!(sort_desc(&z_off, &backing), Jagged::default());
        assert_eq!(argsort_asc(&z_off, &backing), Order::default());
        assert_eq!(argsort_desc(&z_off, &backing), Order::default());
        assert_eq!(
            permute(&z_off, &backing, &Order::default()),
            Jagged::default()
        );
        assert_eq!(
            permute::<f64>(&[], &[], &Order::default()),
            Jagged::default()
        );
        assert_eq!(select_mask(&z_off, &[]), Selection::default());
        assert_eq!(select_events(&z_off, &[]), Selection::default());
        assert_eq!(filter(&z_off, &backing, &[]), Jagged::default());
        assert_eq!(filter_events(&z_off, &backing, &[]), Jagged::default());
        assert_eq!(slice_prefix(&z_off, &backing, 3), Jagged::default());
        assert!(firsts(&z_off, &backing).is_empty());
        assert!(nth(&z_off, &backing, 0).is_empty());
        assert_eq!(pad_none(&z_off, &backing, 2, true), Jagged::default());
        assert_eq!(local_index(&z_off), Jagged::default());
        assert_eq!(broadcast_event::<f64>(&z_off, &[]), Jagged::default());
        assert!(flatten(&z_off, &backing).is_empty());
        assert_eq!(run_lengths(&z_off, &backing), Jagged::default());
        assert_eq!(pairs(&z_off), Pairs::default());
        assert_eq!(triplets(&z_off), Triplets::default());
        assert_eq!(cartesian(&z_off, &z_off), CartesianPairs::default());
        assert_eq!(combinations(&z_off, 0), Jagged::default());
        assert_eq!(combinations(&z_off, 2), Jagged::default());
        assert_eq!(disjoint_pair_of_pairs(&z_off), Jagged::default());
        assert_eq!(
            take_indices(&z_off, &z_off, &[-1_i16; 5]),
            Jagged::default()
        );
        assert_eq!(
            take_values(&z_off, &backing, &z_off, &[-1_i16; 5]),
            Jagged::default()
        );
        assert_eq!(
            take_values_or(&z_off, &backing, &z_off, &[-1_i16; 5], 0.0),
            Jagged::default()
        );
        assert!(take_one(&z_off, &backing, &[] as &[Option<usize>]).is_empty());
        assert_eq!(
            distinct_parent(&z_off, &[-1_i32; 5], &[0_i32; 5]),
            Jagged::default()
        );
        assert_eq!(
            has_ancestor(&z_off, &[-1_i32; 5], &[0_i32; 5], 24, true),
            Jagged::default()
        );
        assert_eq!(children(&z_off, &[-1_i32; 5]), Jagged::default());
    }

    #[test]
    #[should_panic(expected = "mask length")]
    fn select_mask_rejects_wrong_mask_length() {
        let _ = select_mask(&[2, 5, 7], &[true, false]);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn where_slice_rejects_mismatched_lengths() {
        let _ = where_slice(&[true, false], &[1, 2], &[3]);
    }
}
