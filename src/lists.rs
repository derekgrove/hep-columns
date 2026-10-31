//! Operations within each event's list: which member is least or greatest, the members in
//! order, members taken by position, and every pair of members.

use crate::{events, members, Jagged};
use std::cmp::Ordering;

/// Order two numbers for a sort, with NaN before everything whichever way the sort runs, as
/// Awkward's sort places it (observed with awkward 2.12.0; NumPy would put it last). Whole
/// numbers are compared as whole numbers, so two large ones a float could not tell apart
/// stay in their true order.
pub(crate) fn compare<T: PartialOrd + Copy>(a: T, b: T, descending: bool) -> Ordering {
    // Only NaN has no order against itself.
    let is_nan = |x: T| x.partial_cmp(&x).is_none();
    match (is_nan(a), is_nan(b)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        _ if descending => b.partial_cmp(&a).unwrap_or(Ordering::Equal),
        _ => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// For each event, the position within its list of the least member (or the greatest),
/// counting from 0; `None` for an empty list. Ties go to the first. The scan starts from
/// the first member and moves to any later one that compares less (or greater), so a NaN
/// first member is never replaced and a later NaN never chosen, as Awkward's scan does.
///
/// Reproduces `ak.argmin(x, axis=1)` and `ak.argmax(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.argmin.html>
pub fn extreme_at<T: PartialOrd + Copy>(
    offsets: &[usize],
    values: &[T],
    greatest: bool,
) -> Vec<Option<usize>> {
    (0..events(offsets))
        .map(|event| {
            let list = members(offsets, event);
            let start = list.start;
            let better = |candidate: T, best: T| {
                if greatest {
                    candidate > best
                } else {
                    candidate < best
                }
            };
            let mut best: Option<usize> = None;
            for at in list {
                if best.is_none_or(|held| better(values[at], values[held])) {
                    best = Some(at);
                }
            }
            best.map(|at| at - start)
        })
        .collect()
}

/// For each event, the positions of its members in ascending order of value (or
/// descending), counting from 0. Equal members keep their original order, and NaN comes
/// first either way.
///
/// Reproduces `ak.argsort(x, axis=1)`, which is stable, and `ascending=False`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.argsort.html>
pub fn order<T: PartialOrd + Copy>(
    offsets: &[usize],
    values: &[T],
    descending: bool,
) -> Jagged<usize> {
    let mut out = Vec::with_capacity(values.len());
    for event in 0..events(offsets) {
        let list = members(offsets, event);
        let start = list.start;
        let mut positions: Vec<usize> = list.collect();
        // A stable sort, so that two members with the same value stay in the order they came.
        positions.sort_by(|a, b| compare(values[*a], values[*b], descending));
        out.extend(positions.into_iter().map(|at| at - start));
    }
    Jagged {
        offsets: offsets.to_vec(),
        values: out,
    }
}

/// For each event, the member at each of a list of positions, as a position into `values`;
/// `None` where a position is negative or past the end of that event's list.
///
/// Reproduces `x[index]` with a jagged `index` for positions that exist. Awkward counts a
/// negative position from the end of the list; here it means "no member", so that the -1
/// of an unmatched `nearest_index` can be taken straight through.
/// <https://awkward-array.org/doc/main/user-guide/how-to-filter-jagged.html>
pub fn take(
    offsets: &[usize],
    position_offsets: &[usize],
    positions: &[i64],
) -> Jagged<Option<usize>> {
    let mut out = Vec::with_capacity(positions.len());
    for event in 0..events(position_offsets) {
        let list = members(offsets, event);
        for at in members(position_offsets, event) {
            let wanted = usize::try_from(positions[at]).ok();
            out.push(wanted.filter(|p| *p < list.len()).map(|p| list.start + p));
        }
    }
    Jagged {
        offsets: position_offsets.to_vec(),
        values: out,
    }
}

/// For each event, the members of several lists one after another, in the order the lists are
/// given; `None` when the lists do not cover the same number of events. Each list is its offsets
/// and values.
///
/// Reproduces `ak.concatenate(lists, axis=1)`, which refuses such lists too.
/// <https://awkward-array.org/doc/main/reference/generated/ak.concatenate.html>
pub fn join<T: Copy>(lists: &[(&[usize], &[T])]) -> Option<Jagged<T>> {
    let count = lists.first().map_or(0, |(offsets, _)| events(offsets));
    if lists.iter().any(|(offsets, _)| events(offsets) != count) {
        return None;
    }
    let held = |offsets: &[usize]| offsets.last().unwrap_or(&0) - offsets.first().unwrap_or(&0);
    let mut joined = Jagged {
        offsets: Vec::with_capacity(count + 1),
        values: Vec::with_capacity(lists.iter().map(|(offsets, _)| held(offsets)).sum()),
    };
    joined.offsets.push(0);
    for event in 0..count {
        for (offsets, values) in lists {
            joined
                .values
                .extend_from_slice(&values[members(offsets, event)]);
        }
        joined.offsets.push(joined.values.len());
    }
    Some(joined)
}

/// Every pair of distinct members of each event's list, each pair once, as two positions
/// into the values: (0,1), (0,2), …, (1,2), …. A list of fewer than two members has no pairs.
///
/// Reproduces `ak.combinations(x, 2)`, whose `fields=["a", "b"]` are the two returned lists.
/// <https://awkward-array.org/doc/main/reference/generated/ak.combinations.html>
pub fn pairs(offsets: &[usize]) -> (Jagged<usize>, Vec<usize>) {
    let mut pair_offsets = vec![0];
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for event in 0..events(offsets) {
        let list = members(offsets, event);
        for a in list.clone() {
            for b in a + 1..list.end {
                first.push(a);
                second.push(b);
            }
        }
        pair_offsets.push(first.len());
    }
    (
        Jagged {
            offsets: pair_offsets,
            values: first,
        },
        second,
    )
}

/// How many pairs `pairs` would make, from the offsets alone: n(n-1)/2 per event, summed.
pub fn pair_count(offsets: &[usize]) -> usize {
    (0..events(offsets))
        .map(|event| members(offsets, event).len())
        .map(|n| n * n.saturating_sub(1) / 2)
        .sum()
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
        // Lists over different numbers of events, which ak.concatenate refuses.
        assert_eq!(join(&[(&[0, 1, 2], &[1.0, 2.0]), (&[0, 1], &[3.0])]), None);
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
    }

    #[test]
    fn ordering_is_stable_and_puts_nan_first_either_way() {
        let up = order(&OFFSETS, &VALUES, false);
        assert_eq!(up.values, [1, 2, 0, 0, 2, 0, 1]);
        let down = order(&OFFSETS, &VALUES, true);
        assert_eq!(down.values, [1, 0, 2, 0, 0, 1, 2]);
        assert_eq!(up.offsets, OFFSETS);
    }

    #[test]
    fn whole_numbers_too_large_for_a_float_keep_their_order() {
        // 2^53 and 2^53 + 1 are the same number as 64-bit floats.
        let big = 1_i64 << 53;
        let values = [big, big + 1];
        assert_eq!(extreme_at(&[0, 2], &values, true), [Some(1)]);
        assert_eq!(order(&[0, 2], &values, true).values, [1, 0]);
    }

    #[test]
    fn positions_past_the_end_or_negative_take_nothing() {
        let taken = take(&[0, 3, 4, 4], &[0, 2, 4, 4], &[2, 0, 0, -1]);
        assert_eq!(taken.values, [Some(2), Some(0), Some(3), None]);
        assert_eq!(taken.offsets, [0, 2, 4, 4]);
        assert_eq!(take(&[0, 1], &[0, 1], &[1]).values, [None]);
    }

    #[test]
    fn every_pair_is_listed_once_in_awkward_order() {
        let (first, second) = pairs(&[0, 4, 5, 5, 7]);
        assert_eq!(first.offsets, [0, 6, 6, 6, 7]);
        assert_eq!(first.values, [0, 0, 0, 1, 1, 2, 5]);
        assert_eq!(second, [1, 2, 3, 2, 3, 3, 6]);
        assert_eq!(pair_count(&[0, 4, 5, 5, 7]), 7);
    }
}
