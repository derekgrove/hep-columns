//! Four-momenta from the detector's coordinates, their sums, and the mass, transverse momentum,
//! azimuth, pseudorapidity and rapidity of a sum.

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

    /// The transverse momentum, sqrt(px^2 + py^2).
    ///
    /// Reproduces `LorentzVector.pt` in coffea, which is `vector`'s `rho`.
    pub fn pt(self) -> f64 {
        (self.px * self.px + self.py * self.py).sqrt()
    }

    /// The azimuth, atan2(py, px), in [-pi, pi]; 0 for a sum here with no transverse momentum,
    /// as each sum starts from zero.
    ///
    /// Reproduces `LorentzVector.phi` in coffea, `vector`'s `phi`.
    pub fn phi(self) -> f64 {
        libm::atan2(self.py, self.px)
    }

    /// The pseudorapidity, asinh(pz / pt): plus or minus infinity along the beam, and 0 for a
    /// momentum of zero.
    ///
    /// Reproduces `vector`'s `eta`, which gives 0 wherever pz is 0 and asinh(pz / pt) is NaN
    /// (pt 0 or NaN), and NaN wherever else it is NaN.
    pub fn eta(self) -> f64 {
        let eta = libm::asinh(self.pz / self.pt());
        if eta.is_nan() && self.pz == 0.0 {
            0.0
        } else {
            eta
        }
    }

    /// The rapidity, ln((E + pz) / (E - pz)) / 2: infinite for a massless momentum along the
    /// beam, and NaN for a four-momentum of zero, as of an event with no particles.
    ///
    /// Reproduces `vector`'s `rapidity`, the same formula.
    pub fn rapidity(self) -> f64 {
        0.5 * libm::log((self.e + self.pz) / (self.e - self.pz))
    }
}

/// The four-momentum of the particle at `at` of the columns, massless where `mass` is omitted.
fn particle(at: usize, pt: &[f64], eta: &[f64], phi: &[f64], mass: Option<&[f64]>) -> Momentum {
    Momentum::from_detector(pt[at], eta[at], phi[at], mass.map_or(0.0, |m| m[at]))
}

/// For each event, the four-momentum of all its particles added together, from zero, in their
/// order; an event with no particles has a zero four-momentum. `mass` may be omitted for massless
/// particles. Each sum is made as it is asked for: none is kept.
///
/// Reproduces `vector`'s `ak.sum(particles, axis=1)` of the event's `Momentum4D` records.
pub fn sum_per_event<'a>(
    offsets: &'a [usize],
    pt: &'a [f64],
    eta: &'a [f64],
    phi: &'a [f64],
    mass: Option<&'a [f64]>,
) -> impl Iterator<Item = Momentum> + 'a {
    (0..events(offsets)).map(move |event| {
        members(offsets, event)
            .map(|at| particle(at, pt, eta, phi, mass))
            .fold(Momentum::default(), Momentum::plus)
    })
}

/// The four-momentum of each pair of particles, added from zero as `sum_per_event` adds, the
/// pairs given as two lists of positions into the particle columns (see `lists::pairs`).
///
/// Reproduces `pairs.a + pairs.b` after `ak.combinations(x, 2, fields=["a", "b"])` in `vector`,
/// but for a pair with no transverse momentum, whose phi is 0 here and the first particle's there.
pub fn pair_sum<'a>(
    first: &'a [usize],
    second: &'a [usize],
    pt: &'a [f64],
    eta: &'a [f64],
    phi: &'a [f64],
    mass: Option<&'a [f64]>,
) -> impl Iterator<Item = Momentum> + 'a {
    first.iter().zip(second).map(move |(a, b)| {
        let (a, b) = (
            particle(*a, pt, eta, phi, mass),
            particle(*b, pt, eta, phi, mass),
        );
        Momentum::default().plus(a).plus(b)
    })
}

/// For each event, the invariant mass of all its particles added together; an event with
/// no particles has a zero four-momentum and so mass 0. `mass` may be omitted for massless
/// particles.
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
    sum_per_event(offsets, pt, eta, phi, mass)
        .map(Momentum::mass)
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
    pair_sum(first, second, pt, eta, phi, mass)
        .map(Momentum::mass)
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
        let m = mass_per_event(
            &[0, 2],
            &[40.0, 27.9],
            &[0.62, -1.89],
            &[0.3, -2.6],
            Some(&[4.1, 0.0]),
        );
        assert_eq!(m[0].to_bits(), 0x405fa98e1ff1cef1);
    }

    #[test]
    fn a_sum_has_the_pt_eta_phi_and_rapidity_vector_gives() {
        // Values vector 1.8.1 gave on 2026-10-31: ak.sum over axis 1 of Momentum4D records.
        let offsets = [0, 2, 2, 3];
        let (pt, eta, phi, mass) = (
            [10.0, 20.0, 7.0],
            [0.5, -1.0, 0.2],
            [0.3, 2.0, -1.0],
            [2.0, 1.0, 0.0],
        );
        let sums: Vec<Momentum> = sum_per_event(&offsets, &pt, &eta, &phi, Some(&mass)).collect();
        let close = |ours: f64, theirs: f64| (ours - theirs).abs() <= 1e-12 * theirs.abs().max(1.0);
        assert!(close(sums[0].pt(), 21.176926176425845));
        assert!(close(sums[0].eta(), -0.7817322392067031));
        assert!(close(sums[0].phi(), 1.5126612839816709));
        assert!(close(sums[0].rapidity(), -0.46254133010620935));
        assert!(close(sums[0].mass(), 31.760593931448305));
        // An event with no particles: pt, phi and eta 0, rapidity NaN.
        assert_eq!(
            (sums[1].pt(), sums[1].phi(), sums[1].eta()),
            (0.0, 0.0, 0.0)
        );
        assert!(sums[1].rapidity().is_nan());
        assert!(
            close(sums[2].eta(), 0.2)
                && close(sums[2].phi(), -1.0)
                && close(sums[2].rapidity(), 0.2)
        );
        let pair: Vec<Momentum> = pair_sum(&[0], &[1], &pt, &eta, &phi, Some(&mass)).collect();
        assert_eq!(pair, sums[..1]);
        // Two particles with no pt: phi 0, as for an event's sum (vector keeps the first one's).
        let flat = pair_sum(&[0], &[1], &[0.0, 0.0], &[1.0, 2.0], &[3.0, 3.0], None)
            .next()
            .unwrap();
        assert_eq!((flat.pt(), flat.phi()), (0.0, 0.0));
        // Along the beam: eta and a massless rapidity are infinite, as vector gives.
        let along = |pz: f64, e: f64| Momentum {
            e,
            px: 0.0,
            py: 0.0,
            pz,
        };
        assert_eq!(
            (along(5.0, 5.0).eta(), along(5.0, 5.0).rapidity()),
            (f64::INFINITY, f64::INFINITY)
        );
        assert_eq!(along(-5.0, 6.0).eta(), f64::NEG_INFINITY);
        assert!(close(along(-5.0, 6.0).rapidity(), -1.1989476363991853));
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
