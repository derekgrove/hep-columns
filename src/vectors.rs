//! Four-momenta from the detector's coordinates, and the invariant mass of a sum of them.

use crate::{events, members};

/// A four-momentum in Cartesian form: energy and the three momentum components.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Momentum {
    pub e: f64,
    pub px: f64,
    pub py: f64,
    pub pz: f64,
}

impl Momentum {
    /// The four-momentum of a particle of transverse momentum `pt`, pseudorapidity `eta`,
    /// azimuth `phi` and mass `mass`: p = pt cosh(eta), so E^2 = pt^2 cosh^2(eta) + m^2.
    ///
    /// Reproduces coffea's `PtEtaPhiMLorentzVector`, whose energy the `vector` library
    /// computes as sqrt(p^2 + m |m|), so a negative mass written in by hand lowers the energy
    /// rather than being squared away.
    /// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.PtEtaPhiMLorentzVector.html>
    pub fn from_detector(pt: f64, eta: f64, phi: f64, mass: f64) -> Self {
        let p = pt * libm::cosh(eta);
        Self {
            e: (p * p + mass * mass.abs()).sqrt(),
            px: pt * libm::cos(phi),
            py: pt * libm::sin(phi),
            pz: pt * libm::sinh(eta),
        }
    }

    /// The sum of two four-momenta, component by component.
    pub fn plus(self, other: Self) -> Self {
        Self {
            e: self.e + other.e,
            px: self.px + other.px,
            py: self.py + other.py,
            pz: self.pz + other.pz,
        }
    }

    /// The invariant mass, sqrt(E^2 - p^2), with the sign of E^2 - p^2 kept: a sum that is
    /// spacelike, which rounding can make a sum of light particles, gives a small negative
    /// mass rather than zero, so that nothing is hidden.
    ///
    /// Reproduces `LorentzVector.mass` in coffea, which is `vector`'s `tau`:
    /// copysign(sqrt(|E^2 - p^2|), E^2 - p^2).
    pub fn mass(self) -> f64 {
        let m2 = self.e * self.e - self.px * self.px - self.py * self.py - self.pz * self.pz;
        m2.abs().sqrt().copysign(m2)
    }
}

/// For each event, the invariant mass of all its particles added together; an event with
/// no particles has a zero four-momentum and so mass 0. `mass` may be omitted for
/// massless particles.
///
/// Reproduces summing the event's `PtEtaPhiMLorentzVector`s component by component and
/// taking `.mass` of the sum.
pub fn mass_per_event(
    offsets: &[usize],
    pt: &[f64],
    eta: &[f64],
    phi: &[f64],
    mass: Option<&[f64]>,
) -> Vec<f64> {
    let particle =
        |at: usize| Momentum::from_detector(pt[at], eta[at], phi[at], mass.map_or(0.0, |m| m[at]));
    (0..events(offsets))
        .map(|event| {
            let total = members(offsets, event)
                .map(particle)
                .fold(Momentum::default(), Momentum::plus);
            total.mass()
        })
        .collect()
}

/// The invariant mass of each pair of particles, the pairs given as two lists of positions
/// into the particle columns (see `lists::pairs`).
///
/// Reproduces `(pairs.a + pairs.b).mass` after `ak.combinations(x, 2, fields=["a", "b"])`.
pub fn pair_mass(
    first: &[usize],
    second: &[usize],
    pt: &[f64],
    eta: &[f64],
    phi: &[f64],
    mass: Option<&[f64]>,
) -> Vec<f64> {
    let particle =
        |at: usize| Momentum::from_detector(pt[at], eta[at], phi[at], mass.map_or(0.0, |m| m[at]));
    first
        .iter()
        .zip(second)
        .map(|(a, b)| particle(*a).plus(particle(*b)).mass())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn two_back_to_back_massless_particles_have_mass_twice_their_momentum() {
        // Values coffea 2026.7.0 gave on 2026-10-12 for these particles.
        let offsets = [0, 2, 3, 3];
        let (pt, eta, phi) = ([10.0, 10.0, 3.0], [0.0, 0.0, 1.0], [0.0, PI, 0.0]);
        let masses = mass_per_event(&offsets, &pt, &eta, &phi, Some(&[0.0, 0.0, 0.5]));
        assert!((masses[0] - 20.0).abs() < 1e-12);
        assert!((masses[1] - 0.5).abs() < 1e-12);
        assert_eq!(masses[2], 0.0);
        assert_eq!(pair_mass(&[0], &[1], &pt, &eta, &phi, None), masses[..1]);
    }

    #[test]
    fn every_platform_gives_the_same_bits() {
        // libm's bits on every platform; macOS's own cos, sin, cosh and sinh give 0x405fa98e1ff1ceef.
        let m = mass_per_event(&[0, 2], &[40.0, 27.9], &[0.62, -1.89], &[0.3, -2.6], Some(&[4.1, 0.0]));
        assert_eq!(m[0].to_bits(), 0x405fa98e1ff1cef1);
    }

    #[test]
    fn a_spacelike_sum_keeps_its_sign_as_coffea_does() {
        let spacelike = Momentum {
            e: 0.5,
            px: 1.0,
            py: 0.0,
            pz: 0.0,
        };
        assert!((spacelike.mass() + 0.75_f64.sqrt()).abs() < 1e-12);
        let written_negative = Momentum::from_detector(10.0, 0.0, 0.0, -3.0);
        assert!((written_negative.e - 91.0_f64.sqrt()).abs() < 1e-12);
        assert!((written_negative.mass() + 3.0).abs() < 1e-12);
    }
}
