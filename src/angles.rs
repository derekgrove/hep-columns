//! Angular separations between two directions, as a detector measures them.

use std::f64::consts::{PI, TAU};

/// The difference in azimuth `a - b`, wrapped into [-pi, pi]: the remainder is exact, but adding
/// a whole turn to a tiny negative one rounds to the turn itself, which gives +pi.
///
/// Reproduces coffea's `a.delta_phi(b)`, which is `(a - b + pi) % (2 pi) - pi` with Python's
/// remainder; that remainder is never negative for a positive divisor, which is what wraps
/// the answer. <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.PolarTwoVector.html>
pub fn delta_phi(a: f64, b: f64) -> f64 {
    // Shift by pi so the wrap lands on a whole turn, wrap, then shift back.
    (a - b + PI).rem_euclid(TAU) - PI
}

/// The separation in the eta-phi plane: the square root of (delta eta)^2 + (delta phi)^2.
///
/// Reproduces coffea's `a.delta_r(b)`, the square root of its `delta_r2`.
/// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.LorentzVector.html>
pub fn delta_r(eta_a: f64, phi_a: f64, eta_b: f64, phi_b: f64) -> f64 {
    let deta = eta_a - eta_b;
    let dphi = delta_phi(phi_a, phi_b);
    (deta * deta + dphi * dphi).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_phi_wraps_the_short_way_round() {
        // Two directions a little either side of the seam at +-pi are close, not a turn apart.
        assert!((delta_phi(3.1, -3.1) - (6.2 - TAU)).abs() < 1e-12);
        assert!((delta_phi(-3.1, 3.1) - (TAU - 6.2)).abs() < 1e-12);
        // Exactly opposite directions give -pi, the lower end of the range, as Python's
        // remainder does.
        assert_eq!(delta_phi(0.0, PI), -PI);
        assert_eq!(delta_phi(0.5, 0.5), 0.0);
        // A remainder just below 0, plus a whole turn, rounds to the turn: the upper end, +pi.
        assert_eq!(delta_phi(0.0, 3.1415926535897936), PI);
    }

    #[test]
    fn delta_r_is_the_distance_in_the_eta_phi_plane() {
        // A 3-4-5 triangle in the plane, with the azimuth gap given across the seam.
        assert!((delta_r(0.0, 0.0, 0.3, 0.4 - TAU) - 0.5).abs() < 1e-12);
        assert_eq!(delta_r(1.0, 2.0, 1.0, 2.0), 0.0);
    }
}
