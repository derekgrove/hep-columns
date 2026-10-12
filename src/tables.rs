//! Each member of one list against every member of another list of the same event: the
//! nearest, the farthest, and the ones after them. No table of distances is kept; each
//! member's distances are ranked and all but the answer are dropped.

use crate::angles::delta_r;
use crate::lists::compare;
use crate::{events, members};

/// For each member of list A, the member of list B in the same event that is `rank`-th
/// nearest in delta R (rank 0 the nearest, 1 the second nearest), or `rank`-th farthest
/// with `farthest`; as that member's position in B counting from 0, and the distance. `None`
/// where B has no such member. Ties keep B's order. A distance that is NaN, from a NaN eta
/// or phi on either side, is no distance: that member of B is passed over.
///
/// Reproduces, for rank 0, coffea's `a.nearest(b, return_metric=True)`, which is
/// `ak.argmin` over `a.metric_table(b)`; the other ranks are `ak.argsort` over that table.
/// They differ from this only on NaN: `argmin` also passes a NaN over unless it comes first,
/// and `argsort` puts every NaN first.
/// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.LorentzVector.html>
#[allow(clippy::too_many_arguments)]
pub fn ranked_by_distance(
    a_offsets: &[usize],
    a_eta: &[f64],
    a_phi: &[f64],
    b_offsets: &[usize],
    b_eta: &[f64],
    b_phi: &[f64],
    rank: usize,
    farthest: bool,
) -> Vec<Option<(usize, f64)>> {
    let mut out = Vec::with_capacity(a_eta.len());
    let mut distances: Vec<(usize, f64)> = Vec::new();
    for event in 0..events(a_offsets) {
        let others = members(b_offsets, event);
        for a in members(a_offsets, event) {
            // Every distance from this member to the other list, then sorted; a short list,
            // one per member of B, so sorting it is cheap and reads plainly.
            distances.clear();
            for b in others.clone() {
                let distance = delta_r(a_eta[a], a_phi[a], b_eta[b], b_phi[b]);
                if !distance.is_nan() {
                    distances.push((b - others.start, distance));
                }
            }
            distances.sort_by(|x, y| compare(x.1, y.1, farthest));
            out.push(distances.get(rank).copied());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_second_nearest_and_farthest_are_found_for_each_member() {
        // One event: two jets at eta 0 and 1; three muons at eta 0.1, 0.5 and 5.
        let (a_offsets, a_eta, a_phi) = ([0, 2], [0.0, 1.0], [0.0, 0.0]);
        let (b_offsets, b_eta, b_phi) = ([0, 3], [0.1, 0.5, 5.0], [0.0, 0.0, 0.0]);
        let ranked = |rank, farthest| {
            ranked_by_distance(
                &a_offsets, &a_eta, &a_phi, &b_offsets, &b_eta, &b_phi, rank, farthest,
            )
        };
        let at = |found: Vec<Option<(usize, f64)>>| {
            found
                .into_iter()
                .map(|f| f.map(|(b, _)| b))
                .collect::<Vec<_>>()
        };
        assert_eq!(at(ranked(0, false)), [Some(0), Some(1)]);
        assert_eq!(at(ranked(1, false)), [Some(1), Some(0)]);
        assert_eq!(at(ranked(0, true)), [Some(2), Some(2)]);
        assert_eq!(at(ranked(1, true)), [Some(1), Some(0)]);
        assert_eq!(at(ranked(3, false)), [None, None]);
        let nearest = ranked(0, false);
        assert!((nearest[0].unwrap().1 - 0.1).abs() < 1e-12);
    }

    #[test]
    fn a_member_with_no_direction_is_passed_over() {
        // The first muon has no eta; the jet's nearest is the second, and there is no third.
        let ranked = |rank| {
            ranked_by_distance(
                &[0, 1],
                &[0.0],
                &[0.0],
                &[0, 2],
                &[f64::NAN, 0.5],
                &[0.0, 0.0],
                rank,
                false,
            )
        };
        assert_eq!(ranked(0), [Some((1, 0.5))]);
        assert_eq!(ranked(1), [None]);
    }

    #[test]
    fn an_event_with_no_others_has_no_nearest() {
        let found = ranked_by_distance(
            &[0, 1, 2],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0, 0, 1],
            &[0.0],
            &[0.0],
            0,
            false,
        );
        assert_eq!(found[0], None);
        assert_eq!(found[1], Some((0, 0.0)));
    }
}
