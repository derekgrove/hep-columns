//! Four-momenta, transverse vectors, two-body transverse mass, columnar kinematic reductions
//! and combinatoric sums, and zero-copy borrowed particle collection views.
//!
//! All transcendental evaluations use the vendored IEEE-754 `f64` kernels in `crate::math`,
//! and narrow `f32` inputs (such as CMS NanoAOD branches) are widened losslessly to `f64` in
//! registers via [`Float`], giving bit-for-bit cross-platform reproducibility and avoiding
//! 32-bit catastrophic cancellation in invariant masses.

use crate::angles;
use crate::math;
use crate::{
    events, members, normalize_offsets, CartesianPairs, Float, Jagged, JaggedSlice, LayoutError,
    Pairs, Selection, Triplets,
};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use std::cmp::Ordering;
use std::fmt;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Range, Sub, SubAssign};

#[cfg(feature = "rayon")]
const RAYON_PARTICLE_THRESHOLD: usize = 50_000;
#[cfg(feature = "rayon")]
const RAYON_WORK_THRESHOLD: usize = 500_000;

/// A four-momentum in Cartesian form: energy and the three momentum components.
///
/// Uses the particle-physics Minkowski metric signature `(+ - - -)`, so
/// `m² = E² - px² - py² - pz²`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Momentum {
    /// Energy component.
    pub e: f64,
    /// Momentum x component.
    pub px: f64,
    /// Momentum y component.
    pub py: f64,
    /// Momentum z component.
    pub pz: f64,
}

impl Momentum {
    /// The four-momentum of a particle of transverse momentum `pt`, pseudorapidity `eta`,
    /// azimuth `phi` and mass `mass`: `p = pt * cosh(eta)`, `E² = max(p² + m |m|, 0)`.
    ///
    /// Reproduces coffea's `PtEtaPhiMLorentzVector` and `vector`'s `Momentum4D`, clamping a
    /// negative spacelike `p² + m |m|` to `0.0` (giving `E = 0.0`) while preserving `NaN` inputs.
    /// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.PtEtaPhiMLorentzVector.html>
    #[inline]
    pub fn from_detector(pt: f64, eta: f64, phi: f64, mass: f64) -> Self {
        let p = pt * math::cosh(eta);
        let e2 = p * p + mass * mass.abs();
        let e = if e2 < 0.0 { 0.0 } else { e2 }.sqrt();
        let (sin_phi, cos_phi) = math::sincos(phi);
        Self {
            e,
            px: pt * cos_phi,
            py: pt * sin_phi,
            pz: pt * math::sinh(eta),
        }
    }

    /// Constructs a four-momentum from `(pt, eta, phi, e)`.
    ///
    /// Reproduces `vector.obj(pt=..., eta=..., phi=..., E=...)`.
    #[inline]
    pub fn from_pt_eta_phi_e(pt: f64, eta: f64, phi: f64, e: f64) -> Self {
        let (sin_phi, cos_phi) = math::sincos(phi);
        Self {
            e,
            px: pt * cos_phi,
            py: pt * sin_phi,
            pz: pt * math::sinh(eta),
        }
    }

    /// Constructs a four-momentum directly from Cartesian components `(px, py, pz, e)`.
    ///
    /// Reproduces `vector.obj(px=..., py=..., pz=..., E=...)`.
    #[inline]
    pub fn from_cartesian(px: f64, py: f64, pz: f64, e: f64) -> Self {
        Self { e, px, py, pz }
    }

    /// The sum of two four-momenta, component by component.
    #[inline]
    pub fn plus(self, other: Self) -> Self {
        Self {
            e: self.e + other.e,
            px: self.px + other.px,
            py: self.py + other.py,
            pz: self.pz + other.pz,
        }
    }

    /// The difference of two four-momenta, `self - other`, component by component.
    #[inline]
    pub fn minus(self, other: Self) -> Self {
        Self {
            e: self.e - other.e,
            px: self.px - other.px,
            py: self.py - other.py,
            pz: self.pz - other.pz,
        }
    }

    /// Scales all four components by `factor`.
    #[inline]
    pub fn scale(self, factor: f64) -> Self {
        Self {
            e: self.e * factor,
            px: self.px * factor,
            py: self.py * factor,
            pz: self.pz * factor,
        }
    }

    /// Negates the spatial 3-momentum while keeping energy `e` unchanged: `(e, -px, -py, -pz)`.
    ///
    /// Reproduces `vector`'s `neg3D`.
    #[inline]
    pub fn neg3(self) -> Self {
        Self {
            e: self.e,
            px: -self.px,
            py: -self.py,
            pz: -self.pz,
        }
    }

    /// The squared invariant mass, `E² - px² - py² - pz²`.
    ///
    /// Reproduces `LorentzVector.mass2` (`vector`'s `tau2`).
    #[inline]
    pub fn mass2(self) -> f64 {
        self.e * self.e - self.px * self.px - self.py * self.py - self.pz * self.pz
    }

    /// The invariant mass, `sqrt(|E² - p²|)`, with the sign of `E² - p²` kept: a sum that is
    /// spacelike, which rounding can make a sum of light particles, gives a small negative
    /// mass rather than zero, so that nothing is hidden.
    ///
    /// Reproduces `LorentzVector.mass` in coffea, which is `vector`'s `tau`:
    /// `copysign(sqrt(|E² - p²|), E² - p²)`.
    #[inline]
    pub fn mass(self) -> f64 {
        let m2 = self.mass2();
        m2.abs().sqrt().copysign(m2)
    }

    /// The squared transverse momentum, `px² + py²`.
    ///
    /// Reproduces `LorentzVector.pt2` (`vector`'s `rho2`).
    #[inline]
    pub fn pt2(self) -> f64 {
        self.px * self.px + self.py * self.py
    }

    /// The transverse momentum, `sqrt(px² + py²)`.
    ///
    /// Reproduces `LorentzVector.pt` in coffea, which is `vector`'s `rho`.
    #[inline]
    pub fn pt(self) -> f64 {
        self.pt2().sqrt()
    }

    /// The squared 3-momentum magnitude, `px² + py² + pz²`.
    ///
    /// Reproduces `LorentzVector.p2` (`vector`'s `mag2`).
    #[inline]
    pub fn p2(self) -> f64 {
        self.px * self.px + self.py * self.py + self.pz * self.pz
    }

    /// The 3-momentum magnitude, `sqrt(px² + py² + pz²)`.
    ///
    /// Reproduces `LorentzVector.p` (`vector`'s `mag`).
    #[inline]
    pub fn p(self) -> f64 {
        self.p2().sqrt()
    }

    /// The azimuth, `atan2(py, px)`, in `[-pi, pi]`; `0.0` for a sum here with no transverse
    /// momentum, as each sum starts from zero.
    ///
    /// Reproduces `LorentzVector.phi` in coffea, `vector`'s `phi`.
    #[inline]
    pub fn phi(self) -> f64 {
        math::atan2(self.py, self.px)
    }

    /// The pseudorapidity, `asinh(pz / pt)`: plus or minus infinity along the beam, and `0.0`
    /// for a momentum of zero.
    ///
    /// Reproduces `vector`'s `eta`, which gives `0.0` wherever `pz` is `0.0` and `asinh(pz / pt)`
    /// is `NaN` (`pt` is `0.0` or `NaN`), and `NaN` wherever else it is `NaN`.
    #[inline]
    pub fn eta(self) -> f64 {
        let eta = math::asinh(self.pz / self.pt());
        if eta.is_nan() && self.pz == 0.0 {
            0.0
        } else {
            eta
        }
    }

    /// The polar angle from the `+z` beam axis, `atan2(pt, pz)`, in `[0, pi]`.
    ///
    /// Returns `0.0` for a zero vector, matching `vector`'s `theta`.
    #[inline]
    pub fn theta(self) -> f64 {
        math::atan2(self.pt(), self.pz)
    }

    /// The rapidity, `ln((E + pz) / (E - pz)) / 2`: infinite for a massless momentum along the
    /// beam, and `NaN` for a four-momentum of zero, as of an event with no particles.
    ///
    /// Reproduces `vector`'s `rapidity`, the same formula.
    #[inline]
    pub fn rapidity(self) -> f64 {
        0.5 * math::log((self.e + self.pz) / (self.e - self.pz))
    }

    /// The squared single-body transverse mass, `E² - pz²` (`= m² + pt²`).
    ///
    /// Reproduces `vector`'s `mt2`. For two-body lepton-MET transverse mass
    /// `sqrt(2 * pt1 * pt2 * (1 - cos(dphi)))`, use [`transverse_mass`].
    #[inline]
    pub fn mt2(self) -> f64 {
        self.e * self.e - self.pz * self.pz
    }

    /// The single-body transverse mass, `sqrt(E² - pz²)`, returning `NaN` if `E² < pz²`.
    ///
    /// Reproduces `vector`'s `mt`. For two-body lepton-MET transverse mass, use
    /// [`transverse_mass`].
    #[inline]
    pub fn mt(self) -> f64 {
        self.mt2().sqrt()
    }

    /// The transverse energy, `E * pt / p` (`E * sin(theta)`).
    ///
    /// Returns `NaN` for a zero 3-momentum vector, matching `vector`'s `Et`.
    #[inline]
    pub fn et(self) -> f64 {
        self.e * self.pt() / self.p()
    }

    /// The relativistic speed `|p| / E` (in units of `c = 1`).
    ///
    /// Returns `0.0` for the zero four-momentum `(0, 0, 0, 0)` (matching `vector`'s `beta`),
    /// while propagating `NaN` components.
    #[inline]
    pub fn beta(self) -> f64 {
        let p = self.p();
        if p == 0.0 && self.e == 0.0 {
            0.0
        } else {
            p / self.e
        }
    }

    /// The Lorentz factor `E / m`.
    ///
    /// Returns `+inf` for the zero four-momentum `(0, 0, 0, 0)` and for massless particles with
    /// positive energy (matching `vector`'s `gamma`), while propagating `NaN` components.
    #[inline]
    pub fn gamma(self) -> f64 {
        let m = self.mass();
        if m == 0.0 && self.e == 0.0 {
            f64::INFINITY
        } else {
            self.e / m
        }
    }

    /// Returns `true` if this four-momentum is timelike (`mass2() > 0.0`).
    #[inline]
    pub fn is_timelike(self) -> bool {
        self.mass2() > 0.0
    }

    /// Returns `true` if this four-momentum is spacelike (`mass2() < 0.0`).
    #[inline]
    pub fn is_spacelike(self) -> bool {
        self.mass2() < 0.0
    }

    /// Returns `true` if this four-momentum is lightlike (`mass2() == 0.0`).
    #[inline]
    pub fn is_lightlike(self) -> bool {
        self.mass2() == 0.0
    }

    /// The Minkowski inner product in `(+ - - -)` signature:
    /// `e1 * e2 - px1 * px2 - py1 * py2 - pz1 * pz2`.
    ///
    /// Reproduces `vector`'s `a.dot(b)`.
    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.e * other.e - self.px * other.px - self.py * other.py - self.pz * other.pz
    }

    /// The Euclidean 3-momentum inner product: `px1 * px2 + py1 * py2 + pz1 * pz2`.
    ///
    /// Reproduces `vector`'s `a.to_3D().dot(b.to_3D())`.
    #[inline]
    pub fn dot3(self, other: Self) -> f64 {
        self.px * other.px + self.py * other.py + self.pz * other.pz
    }

    /// The Euclidean 3-momentum cross product `[py1*pz2 - pz1*py2, pz1*px2 - px1*pz2, px1*py2 - py1*px2]`.
    ///
    /// Reproduces `vector`'s `a.to_3D().cross(b.to_3D())`.
    #[inline]
    pub fn cross3(self, other: Self) -> [f64; 3] {
        [
            self.py * other.pz - self.pz * other.py,
            self.pz * other.px - self.px * other.pz,
            self.px * other.py - self.py * other.px,
        ]
    }

    /// The true 3D unit direction vector `[px/p, py/p, pz/p]`.
    ///
    /// Returns `[0.0, 0.0, 0.0]` when `p == 0.0` (matching `vector`'s `to_3D().unit()` and
    /// avoiding coffea 2026.7's `ThreeVector.unit` bug that divides by 2D `pt`), while
    /// propagating `NaN` components.
    #[inline]
    pub fn unit3(self) -> [f64; 3] {
        let p = self.p();
        if p == 0.0 {
            [0.0, 0.0, 0.0]
        } else {
            [self.px / p, self.py / p, self.pz / p]
        }
    }

    /// The wrapped azimuthal separation `self.phi() - other.phi()` in `[-pi, pi]`.
    ///
    /// Reproduces `vector`'s `a.deltaphi(b)` and coffea's `a.delta_phi(b)`.
    #[inline]
    pub fn delta_phi(self, other: Self) -> f64 {
        angles::delta_phi(self.phi(), other.phi())
    }

    /// The squared angular separation `(delta_eta)² + (delta_phi)²` in the `(eta, phi)` plane.
    ///
    /// Reproduces `vector`'s `a.deltaR2(b)` and coffea's `a.delta_r2(b)`.
    #[inline]
    pub fn delta_r2(self, other: Self) -> f64 {
        let deta = self.eta() - other.eta();
        let dphi = self.delta_phi(other);
        deta * deta + dphi * dphi
    }

    /// The angular separation `sqrt((delta_eta)² + (delta_phi)²)` in the `(eta, phi)` plane.
    ///
    /// Reproduces `vector`'s `a.deltaR(b)` and coffea's `a.delta_r(b)`.
    #[inline]
    pub fn delta_r(self, other: Self) -> f64 {
        self.delta_r2(other).sqrt()
    }

    /// The 3D velocity vector `[px / E, py / E, pz / E]` (in units of `c = 1`).
    ///
    /// Reproduces `vector`'s `to_beta3()`.
    #[inline]
    pub fn boost_vector(self) -> [f64; 3] {
        [self.px / self.e, self.py / self.e, self.pz / self.e]
    }

    /// Applies an active Lorentz boost by velocity `(bx, by, bz)` (`|beta| < 1`).
    ///
    /// Uses `bgam = gamma² / (1 + gamma)` to avoid `0 / 0` cancellation near `beta = 0`.
    /// Returns all `NaN` when `|beta| >= 1`, matching `vector`'s `boost_beta3(beta3)`.
    #[inline]
    pub fn boost(self, bx: f64, by: f64, bz: f64) -> Self {
        let b2 = bx * bx + by * by + bz * bz;
        if b2 >= 1.0 || b2.is_nan() {
            return Self {
                e: f64::NAN,
                px: f64::NAN,
                py: f64::NAN,
                pz: f64::NAN,
            };
        }
        let gamma = 1.0 / (1.0 - b2).sqrt();
        let bgam = (gamma * gamma) / (1.0 + gamma);
        let b_dot_p = bx * self.px + by * self.py + bz * self.pz;
        let factor = bgam * b_dot_p + gamma * self.e;
        Self {
            e: gamma * (self.e + b_dot_p),
            px: self.px + bx * factor,
            py: self.py + by * factor,
            pz: self.pz + bz * factor,
        }
    }

    /// Boosts `self` into the rest (center-of-mass) frame of `parent`.
    ///
    /// Reproduces `vector`'s `self.boostCM_of(parent)` using the direct 4-momentum formulation
    /// (`gamma = parent.e / m`, `m = sqrt(parent.mass2())`) to avoid `1 - beta²` cancellation
    /// for ultra-relativistic parents. Returns all `NaN` if `parent` is not strictly timelike
    /// with positive energy.
    #[inline]
    pub fn boost_to_rest_of(self, parent: Momentum) -> Self {
        let m2 = parent.mass2();
        if m2 <= 0.0 || m2.is_nan() || parent.e <= 0.0 || parent.e.is_nan() {
            return Self {
                e: f64::NAN,
                px: f64::NAN,
                py: f64::NAN,
                pz: f64::NAN,
            };
        }
        let m = m2.sqrt();
        let gamma = parent.e / m;
        let inv_m2_gamma1 = 1.0 / (m2 * (gamma + 1.0));
        let neg_px = -parent.px;
        let neg_py = -parent.py;
        let neg_pz = -parent.pz;
        let p_dot = neg_px * self.px + neg_py * self.py + neg_pz * self.pz;
        let factor = p_dot * inv_m2_gamma1 + self.e / m;
        Self {
            e: gamma * self.e + p_dot / m,
            px: self.px + neg_px * factor,
            py: self.py + neg_py * factor,
            pz: self.pz + neg_pz * factor,
        }
    }
}

impl Add for Momentum {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        self.plus(rhs)
    }
}

impl AddAssign for Momentum {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.plus(rhs);
    }
}

impl Sub for Momentum {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        self.minus(rhs)
    }
}

impl SubAssign for Momentum {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.minus(rhs);
    }
}

impl Neg for Momentum {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            e: -self.e,
            px: -self.px,
            py: -self.py,
            pz: -self.pz,
        }
    }
}

impl Mul<f64> for Momentum {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self::Output {
        self.scale(rhs)
    }
}

impl Mul<Momentum> for f64 {
    type Output = Momentum;

    #[inline]
    fn mul(self, rhs: Momentum) -> Self::Output {
        rhs.scale(self)
    }
}

impl Div<f64> for Momentum {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self::Output {
        Self {
            e: self.e / rhs,
            px: self.px / rhs,
            py: self.py / rhs,
            pz: self.pz / rhs,
        }
    }
}

impl Sum for Momentum {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), Self::plus)
    }
}

impl<'a> Sum<&'a Self> for Momentum {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().fold(Self::default(), Self::plus)
    }
}

impl fmt::Display for Momentum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Momentum(e={}, px={}, py={}, pz={})",
            self.e, self.px, self.py, self.pz
        )
    }
}

/// A 2D transverse momentum vector `(px, py)` (used for MET, MHT, and hadronic recoil).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Transverse {
    /// Momentum x component.
    pub px: f64,
    /// Momentum y component.
    pub py: f64,
}

impl Transverse {
    /// Constructs a 2D transverse vector from polar coordinates `(pt, phi)` using
    /// `crate::math::sincos`.
    ///
    /// Reproduces `vector.obj(pt=..., phi=...)` / coffea's `PolarTwoVector`.
    #[inline]
    pub fn from_pt_phi(pt: f64, phi: f64) -> Self {
        let (sin_phi, cos_phi) = math::sincos(phi);
        Self {
            px: pt * cos_phi,
            py: pt * sin_phi,
        }
    }

    /// Constructs a 2D transverse vector directly from Cartesian `(px, py)`.
    #[inline]
    pub fn from_cartesian(px: f64, py: f64) -> Self {
        Self { px, py }
    }

    /// Component-wise sum `self + other`.
    #[inline]
    pub fn plus(self, other: Self) -> Self {
        Self {
            px: self.px + other.px,
            py: self.py + other.py,
        }
    }

    /// Component-wise difference `self - other`.
    #[inline]
    pub fn minus(self, other: Self) -> Self {
        Self {
            px: self.px - other.px,
            py: self.py - other.py,
        }
    }

    /// Scales both components by `factor`.
    #[inline]
    pub fn scale(self, factor: f64) -> Self {
        Self {
            px: self.px * factor,
            py: self.py * factor,
        }
    }

    /// Squared transverse magnitude `px² + py²`.
    #[inline]
    pub fn pt2(self) -> f64 {
        self.px * self.px + self.py * self.py
    }

    /// Transverse magnitude `sqrt(px² + py²)`.
    #[inline]
    pub fn pt(self) -> f64 {
        self.pt2().sqrt()
    }

    /// Azimuthal angle `atan2(py, px)` in `[-pi, pi]`.
    #[inline]
    pub fn phi(self) -> f64 {
        math::atan2(self.py, self.px)
    }

    /// Wrapped azimuthal separation `self.phi() - other.phi()` in `[-pi, pi]`.
    #[inline]
    pub fn delta_phi(self, other: Self) -> f64 {
        angles::delta_phi(self.phi(), other.phi())
    }
}

impl Add for Transverse {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        self.plus(rhs)
    }
}

impl AddAssign for Transverse {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.plus(rhs);
    }
}

impl Sub for Transverse {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        self.minus(rhs)
    }
}

impl SubAssign for Transverse {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.minus(rhs);
    }
}

impl Neg for Transverse {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            px: -self.px,
            py: -self.py,
        }
    }
}

impl Mul<f64> for Transverse {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self::Output {
        self.scale(rhs)
    }
}

impl Mul<Transverse> for f64 {
    type Output = Transverse;

    #[inline]
    fn mul(self, rhs: Transverse) -> Self::Output {
        rhs.scale(self)
    }
}

impl Div<f64> for Transverse {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self::Output {
        Self {
            px: self.px / rhs,
            py: self.py / rhs,
        }
    }
}

impl Sum for Transverse {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), Self::plus)
    }
}

impl<'a> Sum<&'a Self> for Transverse {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().fold(Self::default(), Self::plus)
    }
}

impl fmt::Display for Transverse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Transverse(px={}, py={})", self.px, self.py)
    }
}

/// Two-body transverse mass for massless objects (such as a lepton and MET):
/// `sqrt(2 * pt1 * pt2 * (1 - cos(delta_phi(phi1, phi2))))`.
///
/// Tiny negative rounding results `< 0.0` are clamped to `0.0`, while `NaN` inputs propagate.
/// Distinct from single-body [`Momentum::mt`] (`sqrt(E² - pz²)`).
#[inline]
pub fn transverse_mass(pt1: f64, phi1: f64, pt2: f64, phi2: f64) -> f64 {
    let dphi = angles::delta_phi(phi1, phi2);
    let mt2 = 2.0 * pt1 * pt2 * (1.0 - math::cos(dphi));
    if mt2 < 0.0 { 0.0 } else { mt2 }.sqrt()
}

/// Elementwise two-body transverse mass over aligned `pt`/`phi` slices, widened inline to `f64`.
///
/// # Panics
///
/// Panics if the four input slices do not all have the same length.
pub fn transverse_mass_slice<F: Float>(pt1: &[F], phi1: &[F], pt2: &[F], phi2: &[F]) -> Vec<f64> {
    assert!(
        pt1.len() == phi1.len() && pt1.len() == pt2.len() && pt1.len() == phi2.len(),
        "transverse_mass_slice: length mismatch ({}, {}, {}, {})",
        pt1.len(),
        phi1.len(),
        pt2.len(),
        phi2.len()
    );
    let mut out = Vec::with_capacity(pt1.len());
    for (((&p1, &ph1), &p2), &ph2) in pt1.iter().zip(phi1).zip(pt2).zip(phi2) {
        out.push(transverse_mass(
            p1.to_f64(),
            ph1.to_f64(),
            p2.to_f64(),
            ph2.to_f64(),
        ));
    }
    out
}

#[inline]
fn active_range(offsets: &[usize]) -> Range<usize> {
    match (offsets.first(), offsets.last()) {
        (Some(&start), Some(&end)) => start..end,
        _ => 0..0,
    }
}

#[inline]
fn active_len(offsets: &[usize]) -> usize {
    let range = active_range(offsets);
    range.end.saturating_sub(range.start)
}

#[inline]
fn assert_kinematic_lengths(
    fn_name: &str,
    pt_len: usize,
    eta_len: usize,
    phi_len: usize,
    mass_len: Option<usize>,
) {
    assert!(
        pt_len == eta_len && pt_len == phi_len,
        "{fn_name}: kinematic column length mismatch (pt={pt_len}, eta={eta_len}, phi={phi_len})"
    );
    if let Some(m_len) = mass_len {
        assert_eq!(
            m_len, pt_len,
            "{fn_name}: mass length ({m_len}) does not match pt length ({pt_len})"
        );
    }
}

/// The four-momentum of the particle at `at` of the columns, massless where `mass` is omitted.
#[inline(always)]
fn particle<F: Float>(at: usize, pt: &[F], eta: &[F], phi: &[F], mass: Option<&[F]>) -> Momentum {
    Momentum::from_detector(
        pt[at].to_f64(),
        eta[at].to_f64(),
        phi[at].to_f64(),
        mass.map_or(0.0, |m| m[at].to_f64()),
    )
}

/// Same as `particle`, pre-added to `Momentum::default()` so `-0.0` components normalize to `+0.0`.
/// Because `(+0.0) + (-0.0) == +0.0` in IEEE-754 round-to-nearest-even, `(0 + a) + (0 + b)` is
/// bit-for-bit identical to `(0 + a) + b` for every finite, infinite, and signed-zero input.
#[inline(always)]
fn particle_zero_norm<F: Float>(
    at: usize,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Momentum {
    Momentum::default().plus(particle(at, pt, eta, phi, mass))
}

#[inline]
fn event_momentum<F: Float>(
    range: Range<usize>,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Momentum {
    let mut acc = Momentum::default();
    if let Some(m) = mass {
        for (((&p_t, &et), &ph), &ms) in pt[range.clone()]
            .iter()
            .zip(&eta[range.clone()])
            .zip(&phi[range.clone()])
            .zip(&m[range])
        {
            acc = acc.plus(Momentum::from_detector(
                p_t.to_f64(),
                et.to_f64(),
                ph.to_f64(),
                ms.to_f64(),
            ));
        }
    } else {
        for ((&p_t, &et), &ph) in pt[range.clone()]
            .iter()
            .zip(&eta[range.clone()])
            .zip(&phi[range])
        {
            acc = acc.plus(Momentum::from_detector(
                p_t.to_f64(),
                et.to_f64(),
                ph.to_f64(),
                0.0,
            ));
        }
    }
    acc
}

#[inline]
fn fill_event_momenta<F: Float>(
    out: &mut Vec<Momentum>,
    range: Range<usize>,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) {
    out.clear();
    if let Some(m) = mass {
        for (((&p_t, &et), &ph), &ms) in pt[range.clone()]
            .iter()
            .zip(&eta[range.clone()])
            .zip(&phi[range.clone()])
            .zip(&m[range])
        {
            out.push(Momentum::default().plus(Momentum::from_detector(
                p_t.to_f64(),
                et.to_f64(),
                ph.to_f64(),
                ms.to_f64(),
            )));
        }
    } else {
        for ((&p_t, &et), &ph) in pt[range.clone()]
            .iter()
            .zip(&eta[range.clone()])
            .zip(&phi[range])
        {
            out.push(Momentum::default().plus(Momentum::from_detector(
                p_t.to_f64(),
                et.to_f64(),
                ph.to_f64(),
                0.0,
            )));
        }
    }
}

#[inline]
fn pairs_in_event(n: usize) -> usize {
    if n < 2 {
        0
    } else if n & 1 == 0 {
        (n / 2)
            .checked_mul(n - 1)
            .expect("pair count overflowed usize")
    } else {
        n.checked_mul((n - 1) / 2)
            .expect("pair count overflowed usize")
    }
}

#[inline]
fn triplets_in_event(n: usize) -> usize {
    if n < 3 {
        0
    } else {
        let n128 = n as u128;
        let count = n128 * (n128 - 1) * (n128 - 2) / 6;
        usize::try_from(count).expect("triplet count overflowed usize")
    }
}

struct SpanMomenta {
    base: usize,
    moms: Vec<Momentum>,
}

impl SpanMomenta {
    fn precompute<F: Float>(
        base: usize,
        end_inclusive: usize,
        pt: &[F],
        eta: &[F],
        phi: &[F],
        mass: Option<&[F]>,
    ) -> Self {
        let len = end_inclusive - base + 1;
        let range = base..=end_inclusive;
        let _ = &pt[range.clone()];

        #[cfg(feature = "rayon")]
        if len >= RAYON_PARTICLE_THRESHOLD {
            let chunk_len = (len / 64).max(1024);
            let mut moms = vec![Momentum::default(); len];
            moms.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let start = base + chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = particle_zero_norm(start + i, pt, eta, phi, mass);
                    }
                });
            return Self { base, moms };
        }

        let mut moms = Vec::with_capacity(len);
        if let Some(m) = mass {
            for (((&p_t, &et), &ph), &ms) in pt[range.clone()]
                .iter()
                .zip(&eta[range.clone()])
                .zip(&phi[range.clone()])
                .zip(&m[range])
            {
                moms.push(Momentum::default().plus(Momentum::from_detector(
                    p_t.to_f64(),
                    et.to_f64(),
                    ph.to_f64(),
                    ms.to_f64(),
                )));
            }
        } else {
            for ((&p_t, &et), &ph) in pt[range.clone()]
                .iter()
                .zip(&eta[range.clone()])
                .zip(&phi[range])
            {
                moms.push(Momentum::default().plus(Momentum::from_detector(
                    p_t.to_f64(),
                    et.to_f64(),
                    ph.to_f64(),
                    0.0,
                )));
            }
        }
        Self { base, moms }
    }

    #[inline(always)]
    fn get(&self, global_idx: usize) -> Momentum {
        self.moms[global_idx - self.base]
    }
}

fn index_span(slices: &[&[usize]]) -> Option<(usize, usize)> {
    let mut min_idx = usize::MAX;
    let mut max_idx = 0usize;
    let mut any = false;
    for &slice in slices {
        for &idx in slice {
            any = true;
            if idx < min_idx {
                min_idx = idx;
            }
            if idx > max_idx {
                max_idx = idx;
            }
        }
    }
    any.then_some((min_idx, max_idx))
}

fn maybe_precompute<F: Float>(
    slices: &[&[usize]],
    total_reads: usize,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Option<SpanMomenta> {
    let (min_idx, max_idx) = index_span(slices)?;
    let span = max_idx - min_idx + 1;
    if total_reads > span && max_idx < pt.len() {
        Some(SpanMomenta::precompute(
            min_idx, max_idx, pt, eta, phi, mass,
        ))
    } else {
        None
    }
}

/// For each event, the four-momentum of all its particles added together, from zero, in their
/// order; an event with no particles has a zero four-momentum. `mass` may be omitted for massless
/// particles. Each sum is made as it is asked for: none is kept.
///
/// Accepts both `f64` and `f32` slices, widening inline in registers to `f64`. Supports sliced
/// `offsets` with `offsets[0] > 0`.
///
/// Reproduces `vector`'s `ak.sum(particles, axis=1)` of the event's `Momentum4D` records.
pub fn sum_per_event<'a, F: Float>(
    offsets: &'a [usize],
    pt: &'a [F],
    eta: &'a [F],
    phi: &'a [F],
    mass: Option<&'a [F]>,
) -> impl ExactSizeIterator<Item = Momentum> + DoubleEndedIterator + 'a {
    assert_kinematic_lengths(
        "sum_per_event",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    (0..events(offsets))
        .map(move |event| event_momentum(members(offsets, event), pt, eta, phi, mass))
}

/// The four-momentum of each pair of particles, added from zero as [`sum_per_event`] adds, the
/// pairs given as two lists of positions into the particle columns (see `lists::pairs`).
///
/// Preserves `Momentum::default().plus(a).plus(b)` signed-zero normalization so a zero-`pt` pair
/// has azimuth `0.0`.
///
/// Reproduces `pairs.a + pairs.b` after `ak.combinations(x, 2, fields=["a", "b"])` in `vector`,
/// except that a pair with no transverse momentum has `phi = 0.0` here and the first particle's
/// `phi` there.
///
/// # Panics
///
/// Panics if `first.len() != second.len()` or if the kinematic slices differ in length.
pub fn pair_sum<'a, F: Float>(
    first: &'a [usize],
    second: &'a [usize],
    pt: &'a [F],
    eta: &'a [F],
    phi: &'a [F],
    mass: Option<&'a [F]>,
) -> impl ExactSizeIterator<Item = Momentum> + DoubleEndedIterator + 'a {
    assert_eq!(
        first.len(),
        second.len(),
        "pair_sum: first ({}) and second ({}) length mismatch",
        first.len(),
        second.len()
    );
    assert_kinematic_lengths(
        "pair_sum",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    first.iter().zip(second).map(move |(&a, &b)| {
        let (ma, mb) = (
            particle(a, pt, eta, phi, mass),
            particle(b, pt, eta, phi, mass),
        );
        Momentum::default().plus(ma).plus(mb)
    })
}

/// For each event, the invariant mass of all its particles added together; an event with
/// no particles has a zero four-momentum and so mass `0.0`. `mass` may be omitted for massless
/// particles.
///
/// Uses thresholded event-chunked `rayon` parallelism when the `rayon` feature is enabled,
/// producing bit-for-bit identical (`0 ULP`) results to single-threaded execution.
///
/// Reproduces summing the event's `PtEtaPhiMLorentzVector`s component by component and
/// taking `.mass` of the sum.
pub fn mass_per_event<F: Float>(
    offsets: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Vec<f64> {
    assert_kinematic_lengths(
        "mass_per_event",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let n_ev = events(offsets);
    #[cfg(feature = "rayon")]
    if n_ev > 0 && active_len(offsets) >= RAYON_PARTICLE_THRESHOLD {
        let chunk_ev = (n_ev / 64).max(64);
        let mut out = vec![0.0_f64; n_ev];
        out.par_chunks_mut(chunk_ev)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let base_ev = chunk_idx * chunk_ev;
                for (i, slot) in out_chunk.iter_mut().enumerate() {
                    *slot =
                        event_momentum(members(offsets, base_ev + i), pt, eta, phi, mass).mass();
                }
            });
        return out;
    }

    let mut out = Vec::with_capacity(n_ev);
    for event in 0..n_ev {
        out.push(event_momentum(members(offsets, event), pt, eta, phi, mass).mass());
    }
    out
}

fn compute_pair_sums_slice<F: Float>(
    first: &[usize],
    second: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Vec<Momentum> {
    let n = first.len();
    if n == 0 {
        return Vec::new();
    }
    if let Some(moms) = maybe_precompute(&[first, second], n.saturating_mul(2), pt, eta, phi, mass)
    {
        #[cfg(feature = "rayon")]
        if n >= RAYON_WORK_THRESHOLD {
            let chunk_len = (n / 64).max(4096);
            let mut out = vec![Momentum::default(); n];
            out.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = moms.get(first[base + i]).plus(moms.get(second[base + i]));
                    }
                });
            return out;
        }
        let mut out = Vec::with_capacity(n);
        for (&a, &b) in first.iter().zip(second) {
            out.push(moms.get(a).plus(moms.get(b)));
        }
        return out;
    }

    #[cfg(feature = "rayon")]
    if n.saturating_mul(2) >= RAYON_PARTICLE_THRESHOLD {
        let chunk_len = (n / 64).max(512);
        let mut out = vec![Momentum::default(); n];
        out.par_chunks_mut(chunk_len)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let base = chunk_idx * chunk_len;
                for (i, slot) in out_chunk.iter_mut().enumerate() {
                    let a = particle(first[base + i], pt, eta, phi, mass);
                    let b = particle(second[base + i], pt, eta, phi, mass);
                    *slot = Momentum::default().plus(a).plus(b);
                }
            });
        return out;
    }

    let mut out = Vec::with_capacity(n);
    for (&a, &b) in first.iter().zip(second) {
        let ma = particle(a, pt, eta, phi, mass);
        let mb = particle(b, pt, eta, phi, mass);
        out.push(Momentum::default().plus(ma).plus(mb));
    }
    out
}

fn compute_pair_masses_slice<F: Float>(
    first: &[usize],
    second: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Vec<f64> {
    let n = first.len();
    if n == 0 {
        return Vec::new();
    }
    if let Some(moms) = maybe_precompute(&[first, second], n.saturating_mul(2), pt, eta, phi, mass)
    {
        #[cfg(feature = "rayon")]
        if n >= RAYON_WORK_THRESHOLD {
            let chunk_len = (n / 64).max(4096);
            let mut out = vec![0.0_f64; n];
            out.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = moms
                            .get(first[base + i])
                            .plus(moms.get(second[base + i]))
                            .mass();
                    }
                });
            return out;
        }
        let mut out = Vec::with_capacity(n);
        for (&a, &b) in first.iter().zip(second) {
            out.push(moms.get(a).plus(moms.get(b)).mass());
        }
        return out;
    }

    #[cfg(feature = "rayon")]
    if n.saturating_mul(2) >= RAYON_PARTICLE_THRESHOLD {
        let chunk_len = (n / 64).max(512);
        let mut out = vec![0.0_f64; n];
        out.par_chunks_mut(chunk_len)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let base = chunk_idx * chunk_len;
                for (i, slot) in out_chunk.iter_mut().enumerate() {
                    let a = particle(first[base + i], pt, eta, phi, mass);
                    let b = particle(second[base + i], pt, eta, phi, mass);
                    *slot = Momentum::default().plus(a).plus(b).mass();
                }
            });
        return out;
    }

    let mut out = Vec::with_capacity(n);
    for (&a, &b) in first.iter().zip(second) {
        let ma = particle(a, pt, eta, phi, mass);
        let mb = particle(b, pt, eta, phi, mass);
        out.push(Momentum::default().plus(ma).plus(mb).mass());
    }
    out
}

/// The invariant mass of each pair of particles, the pairs given as two lists of positions
/// into the particle columns (see `lists::pairs`).
///
/// Precomputes Cartesian four-momenta once per particle in `O(n)` when pairs reuse particles
/// (while avoiding unnecessary work on sparse pairs), remaining bit-for-bit identical (`0 ULP`)
/// to `pair_sum(...).map(Momentum::mass)`.
///
/// Reproduces `(pairs.a + pairs.b).mass` after `ak.combinations(x, 2, fields=["a", "b"])`.
///
/// # Panics
///
/// Panics if `first.len() != second.len()` or if the kinematic slices differ in length.
pub fn pair_mass<F: Float>(
    first: &[usize],
    second: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Vec<f64> {
    assert_eq!(
        first.len(),
        second.len(),
        "pair_mass: first ({}) and second ({}) length mismatch",
        first.len(),
        second.len()
    );
    assert_kinematic_lengths(
        "pair_mass",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    compute_pair_masses_slice(first, second, pt, eta, phi, mass)
}

/// Fused per-event unordered pair four-momentum sums directly from `offsets` without allocating
/// intermediate pair-index arrays.
///
/// Keeps each event's Cartesian four-momenta in a small L1-resident scratch buffer, avoiding
/// `O(n²)` transcendental evaluations and remaining bit-for-bit identical (`0 ULP`) to
/// `lists::pairs` followed by [`pair_sum`]. Supports `offsets[0] > 0` and returns normalized
/// `offsets` starting at `0`.
///
/// Reproduces `pairs.a + pairs.b` for `pairs = ak.combinations(particles, 2, fields=["a", "b"])`.
pub fn pair_sums<F: Float>(
    offsets: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Jagged<Momentum> {
    assert_kinematic_lengths(
        "pair_sums",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let n_ev = events(offsets);
    let mut pair_offsets = Vec::with_capacity(n_ev + 1);
    pair_offsets.push(0usize);
    let mut total_pairs = 0usize;
    for ev in 0..n_ev {
        let p = pairs_in_event(members(offsets, ev).len());
        total_pairs = total_pairs
            .checked_add(p)
            .expect("pair_sums: total pair count overflowed usize");
        pair_offsets.push(total_pairs);
    }

    #[cfg(feature = "rayon")]
    if n_ev > 0
        && (active_len(offsets) >= RAYON_PARTICLE_THRESHOLD || total_pairs >= RAYON_WORK_THRESHOLD)
    {
        let chunk_ev = (n_ev / 64).max(64);
        let chunks: Vec<Vec<Momentum>> = (0..n_ev)
            .into_par_iter()
            .chunks(chunk_ev)
            .map(|ev_chunk| {
                let first_ev = ev_chunk[0];
                let last_ev = *ev_chunk.last().unwrap();
                let cap = pair_offsets[last_ev + 1] - pair_offsets[first_ev];
                let mut local = Vec::with_capacity(cap);
                let mut ev_moms = Vec::with_capacity(32);
                for ev in ev_chunk {
                    let r = members(offsets, ev);
                    let len = r.len();
                    if len >= 2 {
                        fill_event_momenta(&mut ev_moms, r, pt, eta, phi, mass);
                        for a in 0..len {
                            let ma = ev_moms[a];
                            for &mb in &ev_moms[a + 1..len] {
                                local.push(ma.plus(mb));
                            }
                        }
                    }
                }
                local
            })
            .collect();
        let mut values = Vec::with_capacity(total_pairs);
        for chunk in chunks {
            values.extend_from_slice(&chunk);
        }
        return Jagged {
            offsets: pair_offsets,
            values,
        };
    }

    let mut values = Vec::with_capacity(total_pairs);
    let mut ev_moms = Vec::with_capacity(32);
    for ev in 0..n_ev {
        let r = members(offsets, ev);
        let len = r.len();
        if len >= 2 {
            fill_event_momenta(&mut ev_moms, r, pt, eta, phi, mass);
            for a in 0..len {
                let ma = ev_moms[a];
                for &mb in &ev_moms[a + 1..len] {
                    values.push(ma.plus(mb));
                }
            }
        }
    }
    Jagged {
        offsets: pair_offsets,
        values,
    }
}

/// Fused per-event unordered pair invariant masses directly from `offsets` without allocating
/// intermediate pair-index arrays or four-momentum outputs.
///
/// Bit-for-bit identical (`0 ULP`) to `lists::pairs` followed by [`pair_mass`]. Supports
/// `offsets[0] > 0` and returns normalized `offsets` starting at `0`.
///
/// Reproduces `(pairs.a + pairs.b).mass` for `pairs = ak.combinations(particles, 2, fields=["a", "b"])`.
pub fn pair_masses<F: Float>(
    offsets: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Jagged<f64> {
    assert_kinematic_lengths(
        "pair_masses",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let n_ev = events(offsets);
    let mut pair_offsets = Vec::with_capacity(n_ev + 1);
    pair_offsets.push(0usize);
    let mut total_pairs = 0usize;
    for ev in 0..n_ev {
        let p = pairs_in_event(members(offsets, ev).len());
        total_pairs = total_pairs
            .checked_add(p)
            .expect("pair_masses: total pair count overflowed usize");
        pair_offsets.push(total_pairs);
    }

    #[cfg(feature = "rayon")]
    if n_ev > 0
        && (active_len(offsets) >= RAYON_PARTICLE_THRESHOLD || total_pairs >= RAYON_WORK_THRESHOLD)
    {
        let chunk_ev = (n_ev / 64).max(64);
        let chunks: Vec<Vec<f64>> = (0..n_ev)
            .into_par_iter()
            .chunks(chunk_ev)
            .map(|ev_chunk| {
                let first_ev = ev_chunk[0];
                let last_ev = *ev_chunk.last().unwrap();
                let cap = pair_offsets[last_ev + 1] - pair_offsets[first_ev];
                let mut local = Vec::with_capacity(cap);
                let mut ev_moms = Vec::with_capacity(32);
                for ev in ev_chunk {
                    let r = members(offsets, ev);
                    let len = r.len();
                    if len >= 2 {
                        fill_event_momenta(&mut ev_moms, r, pt, eta, phi, mass);
                        for a in 0..len {
                            let ma = ev_moms[a];
                            for &mb in &ev_moms[a + 1..len] {
                                local.push(ma.plus(mb).mass());
                            }
                        }
                    }
                }
                local
            })
            .collect();
        let mut values = Vec::with_capacity(total_pairs);
        for chunk in chunks {
            values.extend_from_slice(&chunk);
        }
        return Jagged {
            offsets: pair_offsets,
            values,
        };
    }

    let mut values = Vec::with_capacity(total_pairs);
    let mut ev_moms = Vec::with_capacity(32);
    for ev in 0..n_ev {
        let r = members(offsets, ev);
        let len = r.len();
        if len >= 2 {
            fill_event_momenta(&mut ev_moms, r, pt, eta, phi, mass);
            for a in 0..len {
                let ma = ev_moms[a];
                for &mb in &ev_moms[a + 1..len] {
                    values.push(ma.plus(mb).mass());
                }
            }
        }
    }
    Jagged {
        offsets: pair_offsets,
        values,
    }
}

/// Four-momentum sums for a pre-selected [`Pairs`] index table (for example, OSSF lepton pairs),
/// using `O(n)` particle precomputation and returning a normalized [`Jagged<Momentum>`].
///
/// # Panics
///
/// Panics if `pairs.first.len() != pairs.second.len()` or if kinematic column lengths mismatch.
pub fn pair_sums_of<F: Float>(
    pairs: &Pairs,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Jagged<Momentum> {
    assert_eq!(
        pairs.first.len(),
        pairs.second.len(),
        "pair_sums_of: pairs.first ({}) and pairs.second ({}) length mismatch",
        pairs.first.len(),
        pairs.second.len()
    );
    assert_kinematic_lengths(
        "pair_sums_of",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let range = active_range(&pairs.offsets);
    let values = compute_pair_sums_slice(
        &pairs.first[range.clone()],
        &pairs.second[range],
        pt,
        eta,
        phi,
        mass,
    );
    Jagged {
        offsets: normalize_offsets(&pairs.offsets),
        values,
    }
}

/// Invariant masses for a pre-selected [`Pairs`] index table, using `O(n)` particle
/// precomputation and returning a normalized [`Jagged<f64>`].
///
/// # Panics
///
/// Panics if `pairs.first.len() != pairs.second.len()` or if kinematic column lengths mismatch.
pub fn pair_masses_of<F: Float>(
    pairs: &Pairs,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Jagged<f64> {
    assert_eq!(
        pairs.first.len(),
        pairs.second.len(),
        "pair_masses_of: pairs.first ({}) and pairs.second ({}) length mismatch",
        pairs.first.len(),
        pairs.second.len()
    );
    assert_kinematic_lengths(
        "pair_masses_of",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let range = active_range(&pairs.offsets);
    let values = compute_pair_masses_slice(
        &pairs.first[range.clone()],
        &pairs.second[range],
        pt,
        eta,
        phi,
        mass,
    );
    Jagged {
        offsets: normalize_offsets(&pairs.offsets),
        values,
    }
}

/// Four-momentum sums for a pre-selected [`Triplets`] index table (such as b-tagged trijet
/// candidates in semileptonic ttbar reconstruction), using `O(n)` particle precomputation.
///
/// Computes `((0 + a) + b) + c` in left-associative order, matching `ak.combinations(x, 3)`.
///
/// # Panics
///
/// Panics if `triplets` index columns differ in length or if kinematic column lengths mismatch.
pub fn triplet_sums_of<F: Float>(
    triplets: &Triplets,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Jagged<Momentum> {
    assert!(
        triplets.first.len() == triplets.second.len()
            && triplets.second.len() == triplets.third.len(),
        "triplet_sums_of: triplet index length mismatch ({}, {}, {})",
        triplets.first.len(),
        triplets.second.len(),
        triplets.third.len()
    );
    assert_kinematic_lengths(
        "triplet_sums_of",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let range = active_range(&triplets.offsets);
    let first = &triplets.first[range.clone()];
    let second = &triplets.second[range.clone()];
    let third = &triplets.third[range];
    let n = first.len();

    let values = if n == 0 {
        Vec::new()
    } else if let Some(moms) = maybe_precompute(
        &[first, second, third],
        n.saturating_mul(3),
        pt,
        eta,
        phi,
        mass,
    ) {
        #[cfg(feature = "rayon")]
        if n >= RAYON_WORK_THRESHOLD {
            let chunk_len = (n / 64).max(4096);
            let mut out = vec![Momentum::default(); n];
            out.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = moms
                            .get(first[base + i])
                            .plus(moms.get(second[base + i]))
                            .plus(moms.get(third[base + i]));
                    }
                });
            return Jagged {
                offsets: normalize_offsets(&triplets.offsets),
                values: out,
            };
        }
        let mut out = Vec::with_capacity(n);
        for ((&a, &b), &c) in first.iter().zip(second).zip(third) {
            out.push(moms.get(a).plus(moms.get(b)).plus(moms.get(c)));
        }
        out
    } else {
        #[cfg(feature = "rayon")]
        if n.saturating_mul(3) >= RAYON_PARTICLE_THRESHOLD {
            let chunk_len = (n / 64).max(512);
            let mut out = vec![Momentum::default(); n];
            out.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        let a = particle(first[base + i], pt, eta, phi, mass);
                        let b = particle(second[base + i], pt, eta, phi, mass);
                        let c = particle(third[base + i], pt, eta, phi, mass);
                        *slot = Momentum::default().plus(a).plus(b).plus(c);
                    }
                });
            return Jagged {
                offsets: normalize_offsets(&triplets.offsets),
                values: out,
            };
        }
        let mut out = Vec::with_capacity(n);
        for ((&a, &b), &c) in first.iter().zip(second).zip(third) {
            let ma = particle(a, pt, eta, phi, mass);
            let mb = particle(b, pt, eta, phi, mass);
            let mc = particle(c, pt, eta, phi, mass);
            out.push(Momentum::default().plus(ma).plus(mb).plus(mc));
        }
        out
    };

    Jagged {
        offsets: normalize_offsets(&triplets.offsets),
        values,
    }
}

/// Invariant masses for a pre-selected [`Triplets`] index table, using `O(n)` particle
/// precomputation and returning a normalized [`Jagged<f64>`].
///
/// # Panics
///
/// Panics if `triplets` index columns differ in length or if kinematic column lengths mismatch.
pub fn triplet_masses_of<F: Float>(
    triplets: &Triplets,
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Jagged<f64> {
    assert!(
        triplets.first.len() == triplets.second.len()
            && triplets.second.len() == triplets.third.len(),
        "triplet_masses_of: triplet index length mismatch ({}, {}, {})",
        triplets.first.len(),
        triplets.second.len(),
        triplets.third.len()
    );
    assert_kinematic_lengths(
        "triplet_masses_of",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let range = active_range(&triplets.offsets);
    let first = &triplets.first[range.clone()];
    let second = &triplets.second[range.clone()];
    let third = &triplets.third[range];
    let n = first.len();

    let values = if n == 0 {
        Vec::new()
    } else if let Some(moms) = maybe_precompute(
        &[first, second, third],
        n.saturating_mul(3),
        pt,
        eta,
        phi,
        mass,
    ) {
        #[cfg(feature = "rayon")]
        if n >= RAYON_WORK_THRESHOLD {
            let chunk_len = (n / 64).max(4096);
            let mut out = vec![0.0_f64; n];
            out.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = moms
                            .get(first[base + i])
                            .plus(moms.get(second[base + i]))
                            .plus(moms.get(third[base + i]))
                            .mass();
                    }
                });
            return Jagged {
                offsets: normalize_offsets(&triplets.offsets),
                values: out,
            };
        }
        let mut out = Vec::with_capacity(n);
        for ((&a, &b), &c) in first.iter().zip(second).zip(third) {
            out.push(moms.get(a).plus(moms.get(b)).plus(moms.get(c)).mass());
        }
        out
    } else {
        #[cfg(feature = "rayon")]
        if n.saturating_mul(3) >= RAYON_PARTICLE_THRESHOLD {
            let chunk_len = (n / 64).max(512);
            let mut out = vec![0.0_f64; n];
            out.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        let a = particle(first[base + i], pt, eta, phi, mass);
                        let b = particle(second[base + i], pt, eta, phi, mass);
                        let c = particle(third[base + i], pt, eta, phi, mass);
                        *slot = Momentum::default().plus(a).plus(b).plus(c).mass();
                    }
                });
            return Jagged {
                offsets: normalize_offsets(&triplets.offsets),
                values: out,
            };
        }
        let mut out = Vec::with_capacity(n);
        for ((&a, &b), &c) in first.iter().zip(second).zip(third) {
            let ma = particle(a, pt, eta, phi, mass);
            let mb = particle(b, pt, eta, phi, mass);
            let mc = particle(c, pt, eta, phi, mass);
            out.push(Momentum::default().plus(ma).plus(mb).plus(mc).mass());
        }
        out
    };

    Jagged {
        offsets: normalize_offsets(&triplets.offsets),
        values,
    }
}

/// Fused per-event unordered triplet invariant masses directly from `offsets`, using a small
/// L1-resident per-event scratch buffer so transcendentals run in `O(n)` instead of `O(n³)`.
///
/// Supports `offsets[0] > 0` and returns normalized `offsets` starting at `0`.
///
/// Reproduces `(t.j1 + t.j2 + t.j3).mass` for `t = ak.combinations(particles, 3, fields=["j1", "j2", "j3"])`.
pub fn triplet_masses<F: Float>(
    offsets: &[usize],
    pt: &[F],
    eta: &[F],
    phi: &[F],
    mass: Option<&[F]>,
) -> Jagged<f64> {
    assert_kinematic_lengths(
        "triplet_masses",
        pt.len(),
        eta.len(),
        phi.len(),
        mass.map(<[F]>::len),
    );
    let n_ev = events(offsets);
    let mut triplet_offsets = Vec::with_capacity(n_ev + 1);
    triplet_offsets.push(0usize);
    let mut total_triplets = 0usize;
    for ev in 0..n_ev {
        let t = triplets_in_event(members(offsets, ev).len());
        total_triplets = total_triplets
            .checked_add(t)
            .expect("triplet_masses: total triplet count overflowed usize");
        triplet_offsets.push(total_triplets);
    }

    #[cfg(feature = "rayon")]
    if n_ev > 0
        && (active_len(offsets) >= RAYON_PARTICLE_THRESHOLD
            || total_triplets >= RAYON_WORK_THRESHOLD)
    {
        let chunk_ev = (n_ev / 64).max(64);
        let chunks: Vec<Vec<f64>> = (0..n_ev)
            .into_par_iter()
            .chunks(chunk_ev)
            .map(|ev_chunk| {
                let first_ev = ev_chunk[0];
                let last_ev = *ev_chunk.last().unwrap();
                let cap = triplet_offsets[last_ev + 1] - triplet_offsets[first_ev];
                let mut local = Vec::with_capacity(cap);
                let mut ev_moms = Vec::with_capacity(32);
                for ev in ev_chunk {
                    let r = members(offsets, ev);
                    let len = r.len();
                    if len >= 3 {
                        fill_event_momenta(&mut ev_moms, r, pt, eta, phi, mass);
                        for a in 0..len {
                            let ma = ev_moms[a];
                            for b in a + 1..len {
                                let mab = ma.plus(ev_moms[b]);
                                for &mc in &ev_moms[b + 1..len] {
                                    local.push(mab.plus(mc).mass());
                                }
                            }
                        }
                    }
                }
                local
            })
            .collect();
        let mut values = Vec::with_capacity(total_triplets);
        for chunk in chunks {
            values.extend_from_slice(&chunk);
        }
        return Jagged {
            offsets: triplet_offsets,
            values,
        };
    }

    let mut values = Vec::with_capacity(total_triplets);
    let mut ev_moms = Vec::with_capacity(32);
    for ev in 0..n_ev {
        let r = members(offsets, ev);
        let len = r.len();
        if len >= 3 {
            fill_event_momenta(&mut ev_moms, r, pt, eta, phi, mass);
            for a in 0..len {
                let ma = ev_moms[a];
                for b in a + 1..len {
                    let mab = ma.plus(ev_moms[b]);
                    for &mc in &ev_moms[b + 1..len] {
                        values.push(mab.plus(mc).mass());
                    }
                }
            }
        }
    }
    Jagged {
        offsets: triplet_offsets,
        values,
    }
}

/// Cross-collection four-momentum sums for a [`CartesianPairs`] index table (`ak.cartesian([a, b])`),
/// precomputing each collection's Cartesian four-momenta in `O(n)` whenever reused.
///
/// # Panics
///
/// Panics if `pairs.left.len() != pairs.right.len()` or if either collection's kinematic slices
/// differ in length.
#[allow(clippy::too_many_arguments)]
pub fn cross_pair_sums<F: Float>(
    pairs: &CartesianPairs,
    a_pt: &[F],
    a_eta: &[F],
    a_phi: &[F],
    a_mass: Option<&[F]>,
    b_pt: &[F],
    b_eta: &[F],
    b_phi: &[F],
    b_mass: Option<&[F]>,
) -> Jagged<Momentum> {
    assert_eq!(
        pairs.left.len(),
        pairs.right.len(),
        "cross_pair_sums: pairs.left ({}) and pairs.right ({}) length mismatch",
        pairs.left.len(),
        pairs.right.len()
    );
    assert_kinematic_lengths(
        "cross_pair_sums (a)",
        a_pt.len(),
        a_eta.len(),
        a_phi.len(),
        a_mass.map(<[F]>::len),
    );
    assert_kinematic_lengths(
        "cross_pair_sums (b)",
        b_pt.len(),
        b_eta.len(),
        b_phi.len(),
        b_mass.map(<[F]>::len),
    );
    let range = active_range(&pairs.offsets);
    let left = &pairs.left[range.clone()];
    let right = &pairs.right[range];
    let n = left.len();
    if n == 0 {
        return Jagged {
            offsets: normalize_offsets(&pairs.offsets),
            values: Vec::new(),
        };
    }

    let a_moms = maybe_precompute(&[left], n, a_pt, a_eta, a_phi, a_mass);
    let b_moms = maybe_precompute(&[right], n, b_pt, b_eta, b_phi, b_mass);

    #[cfg(feature = "rayon")]
    {
        let work_threshold = if a_moms.is_some() && b_moms.is_some() {
            RAYON_WORK_THRESHOLD
        } else {
            RAYON_PARTICLE_THRESHOLD
        };
        if n >= work_threshold {
            let chunk_len = (n / 64).max(1024);
            let mut values = vec![Momentum::default(); n];
            values
                .par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        let li = left[base + i];
                        let ri = right[base + i];
                        let ma = match &a_moms {
                            Some(m) => m.get(li),
                            None => particle_zero_norm(li, a_pt, a_eta, a_phi, a_mass),
                        };
                        let mb = match &b_moms {
                            Some(m) => m.get(ri),
                            None => particle_zero_norm(ri, b_pt, b_eta, b_phi, b_mass),
                        };
                        *slot = ma.plus(mb);
                    }
                });
            return Jagged {
                offsets: normalize_offsets(&pairs.offsets),
                values,
            };
        }
    }

    let mut values = Vec::with_capacity(n);
    for (&li, &ri) in left.iter().zip(right) {
        let ma = match &a_moms {
            Some(m) => m.get(li),
            None => particle_zero_norm(li, a_pt, a_eta, a_phi, a_mass),
        };
        let mb = match &b_moms {
            Some(m) => m.get(ri),
            None => particle_zero_norm(ri, b_pt, b_eta, b_phi, b_mass),
        };
        values.push(ma.plus(mb));
    }
    Jagged {
        offsets: normalize_offsets(&pairs.offsets),
        values,
    }
}

/// Cross-collection invariant masses for a [`CartesianPairs`] index table (`ak.cartesian([a, b])`),
/// precomputing each collection's Cartesian four-momenta in `O(n)` whenever reused.
///
/// # Panics
///
/// Panics if `pairs.left.len() != pairs.right.len()` or if either collection's kinematic slices
/// differ in length.
#[allow(clippy::too_many_arguments)]
pub fn cross_pair_masses<F: Float>(
    pairs: &CartesianPairs,
    a_pt: &[F],
    a_eta: &[F],
    a_phi: &[F],
    a_mass: Option<&[F]>,
    b_pt: &[F],
    b_eta: &[F],
    b_phi: &[F],
    b_mass: Option<&[F]>,
) -> Jagged<f64> {
    assert_eq!(
        pairs.left.len(),
        pairs.right.len(),
        "cross_pair_masses: pairs.left ({}) and pairs.right ({}) length mismatch",
        pairs.left.len(),
        pairs.right.len()
    );
    assert_kinematic_lengths(
        "cross_pair_masses (a)",
        a_pt.len(),
        a_eta.len(),
        a_phi.len(),
        a_mass.map(<[F]>::len),
    );
    assert_kinematic_lengths(
        "cross_pair_masses (b)",
        b_pt.len(),
        b_eta.len(),
        b_phi.len(),
        b_mass.map(<[F]>::len),
    );
    let range = active_range(&pairs.offsets);
    let left = &pairs.left[range.clone()];
    let right = &pairs.right[range];
    let n = left.len();
    if n == 0 {
        return Jagged {
            offsets: normalize_offsets(&pairs.offsets),
            values: Vec::new(),
        };
    }

    let a_moms = maybe_precompute(&[left], n, a_pt, a_eta, a_phi, a_mass);
    let b_moms = maybe_precompute(&[right], n, b_pt, b_eta, b_phi, b_mass);

    #[cfg(feature = "rayon")]
    {
        let work_threshold = if a_moms.is_some() && b_moms.is_some() {
            RAYON_WORK_THRESHOLD
        } else {
            RAYON_PARTICLE_THRESHOLD
        };
        if n >= work_threshold {
            let chunk_len = (n / 64).max(1024);
            let mut values = vec![0.0_f64; n];
            values
                .par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * chunk_len;
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        let li = left[base + i];
                        let ri = right[base + i];
                        let ma = match &a_moms {
                            Some(m) => m.get(li),
                            None => particle_zero_norm(li, a_pt, a_eta, a_phi, a_mass),
                        };
                        let mb = match &b_moms {
                            Some(m) => m.get(ri),
                            None => particle_zero_norm(ri, b_pt, b_eta, b_phi, b_mass),
                        };
                        *slot = ma.plus(mb).mass();
                    }
                });
            return Jagged {
                offsets: normalize_offsets(&pairs.offsets),
                values,
            };
        }
    }

    let mut values = Vec::with_capacity(n);
    for (&li, &ri) in left.iter().zip(right) {
        let ma = match &a_moms {
            Some(m) => m.get(li),
            None => particle_zero_norm(li, a_pt, a_eta, a_phi, a_mass),
        };
        let mb = match &b_moms {
            Some(m) => m.get(ri),
            None => particle_zero_norm(ri, b_pt, b_eta, b_phi, b_mass),
        };
        values.push(ma.plus(mb).mass());
    }
    Jagged {
        offsets: normalize_offsets(&pairs.offsets),
        values,
    }
}

/// Scalar transverse-momentum sum `H_T = sum(pt)` per event, widened inline to `f64`.
///
/// Empty events yield `0.0`. Supports `offsets[0] > 0`.
///
/// Reproduces `ak.sum(jets.pt, axis=1)`.
pub fn ht<F: Float>(offsets: &[usize], pt: &[F]) -> Vec<f64> {
    let n_ev = events(offsets);
    let mut out = Vec::with_capacity(n_ev);
    for ev in 0..n_ev {
        let mut sum = 0.0_f64;
        for &p in &pt[members(offsets, ev)] {
            sum += p.to_f64();
        }
        out.push(sum);
    }
    out
}

#[inline]
fn event_transverse_sum<F: Float>(range: Range<usize>, pt: &[F], phi: &[F]) -> Transverse {
    let mut sum_px = 0.0_f64;
    let mut sum_py = 0.0_f64;
    for (&p_t, &ph) in pt[range.clone()].iter().zip(&phi[range]) {
        let p_t = p_t.to_f64();
        let (s, c) = math::sincos(ph.to_f64());
        sum_px += p_t * c;
        sum_py += p_t * s;
    }
    Transverse {
        px: sum_px,
        py: sum_py,
    }
}

/// Missing hadronic transverse momentum vector per event: `MHT = -sum(p_T_vec)`.
///
/// Uses 2D `crate::math::sincos` directly without computing unused `cosh`/`sinh` longitudinal
/// terms. Empty events yield `Transverse { px: 0.0, py: 0.0 }` (`pt() == 0.0`, `phi() == 0.0`),
/// while non-zero sums are negated so `mht.phi()` is the recoil azimuth. Supports `offsets[0] > 0`.
///
/// Reproduces `-(ak.sum(jets.px, axis=1), ak.sum(jets.py, axis=1))`.
///
/// # Panics
///
/// Panics if `pt.len() != phi.len()`.
pub fn mht<F: Float>(offsets: &[usize], pt: &[F], phi: &[F]) -> Vec<Transverse> {
    assert_eq!(
        pt.len(),
        phi.len(),
        "mht: pt ({}) and phi ({}) length mismatch",
        pt.len(),
        phi.len()
    );
    let n_ev = events(offsets);
    #[cfg(feature = "rayon")]
    if n_ev > 0 && active_len(offsets) >= RAYON_PARTICLE_THRESHOLD {
        let chunk_ev = (n_ev / 64).max(64);
        let mut out = vec![Transverse::default(); n_ev];
        out.par_chunks_mut(chunk_ev)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let base_ev = chunk_idx * chunk_ev;
                for (i, slot) in out_chunk.iter_mut().enumerate() {
                    let s = event_transverse_sum(members(offsets, base_ev + i), pt, phi);
                    *slot = Transverse {
                        px: 0.0 - s.px,
                        py: 0.0 - s.py,
                    };
                }
            });
        return out;
    }

    let mut out = Vec::with_capacity(n_ev);
    for ev in 0..n_ev {
        let s = event_transverse_sum(members(offsets, ev), pt, phi);
        out.push(Transverse {
            px: 0.0 - s.px,
            py: 0.0 - s.py,
        });
    }
    out
}

/// Propagates jet energy corrections (JEC) into missing transverse momentum (CMS Type-1 MET):
/// `MET_corr = MET_raw - (sum(p_T_corr) - sum(p_T_raw))`.
///
/// `raw_offsets` and `corr_offsets` may differ (for example when jets cross the Type-1 `pt`
/// threshold after scaling) and both support `offsets[0] > 0`.
///
/// # Panics
///
/// Panics if `met_pt`, `met_phi`, `raw_offsets`, and `corr_offsets` disagree on event count,
/// or if `raw_pt`/`raw_phi` or `corr_pt`/`corr_phi` differ in length.
#[allow(clippy::too_many_arguments)]
pub fn type1_met_shift<F: Float>(
    met_pt: &[F],
    met_phi: &[F],
    raw_offsets: &[usize],
    raw_pt: &[F],
    raw_phi: &[F],
    corr_offsets: &[usize],
    corr_pt: &[F],
    corr_phi: &[F],
) -> Vec<Transverse> {
    assert_eq!(
        met_pt.len(),
        met_phi.len(),
        "type1_met_shift: met_pt ({}) and met_phi ({}) length mismatch",
        met_pt.len(),
        met_phi.len()
    );
    let n_ev = met_pt.len();
    assert_eq!(
        events(raw_offsets),
        n_ev,
        "type1_met_shift: raw_offsets events ({}) does not match met_pt length ({n_ev})",
        events(raw_offsets)
    );
    assert_eq!(
        events(corr_offsets),
        n_ev,
        "type1_met_shift: corr_offsets events ({}) does not match met_pt length ({n_ev})",
        events(corr_offsets)
    );
    assert_eq!(
        raw_pt.len(),
        raw_phi.len(),
        "type1_met_shift: raw_pt ({}) and raw_phi ({}) length mismatch",
        raw_pt.len(),
        raw_phi.len()
    );
    assert_eq!(
        corr_pt.len(),
        corr_phi.len(),
        "type1_met_shift: corr_pt ({}) and corr_phi ({}) length mismatch",
        corr_pt.len(),
        corr_phi.len()
    );

    let mut out = Vec::with_capacity(n_ev);
    for ev in 0..n_ev {
        let met = Transverse::from_pt_phi(met_pt[ev].to_f64(), met_phi[ev].to_f64());
        let raw_sum = event_transverse_sum(members(raw_offsets, ev), raw_pt, raw_phi);
        let corr_sum = event_transverse_sum(members(corr_offsets, ev), corr_pt, corr_phi);
        out.push(Transverse {
            px: met.px - (corr_sum.px - raw_sum.px),
            py: met.py - (corr_sum.py - raw_sum.py),
        });
    }
    out
}

#[inline(always)]
fn cmp_f64_desc_nan_first(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => {
            if b < a {
                Ordering::Less
            } else if b > a {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

/// Zero-copy validated borrowed view over a jagged collection of particles stored as
/// `(offsets, pt, eta, phi, mass)`.
///
/// Validates offsets and column alignment once on construction, supports sliced Awkward
/// `ListOffsetArray`s with `offsets[0] > 0`, and accepts both `f32` and `f64` columns without
/// copying.
#[derive(Debug)]
pub struct Particles<'a, F = f64> {
    pt: JaggedSlice<'a, F>,
    eta: JaggedSlice<'a, F>,
    phi: JaggedSlice<'a, F>,
    mass: Option<JaggedSlice<'a, F>>,
}

impl<F> Clone for Particles<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Copy for Particles<'_, F> {}

impl<F: PartialEq> PartialEq for Particles<'_, F> {
    fn eq(&self, other: &Self) -> bool {
        self.pt == other.pt
            && self.eta == other.eta
            && self.phi == other.phi
            && self.mass == other.mass
    }
}

impl<'a, F> Particles<'a, F> {
    /// Validates `offsets` and column lengths and constructs a zero-copy [`Particles`] view.
    ///
    /// Supports sliced Awkward arrays where `offsets[0] > 0`.
    pub fn try_new(
        offsets: &'a [usize],
        pt: &'a [F],
        eta: &'a [F],
        phi: &'a [F],
        mass: Option<&'a [F]>,
    ) -> Result<Self, LayoutError> {
        let pt_slice = JaggedSlice::try_new(offsets, pt)?;
        let expected = pt.len();
        if eta.len() != expected {
            return Err(LayoutError::ColumnLengthMismatch {
                expected,
                actual: eta.len(),
            });
        }
        if phi.len() != expected {
            return Err(LayoutError::ColumnLengthMismatch {
                expected,
                actual: phi.len(),
            });
        }
        let mass_slice = match mass {
            Some(m) => {
                if m.len() != expected {
                    return Err(LayoutError::ColumnLengthMismatch {
                        expected,
                        actual: m.len(),
                    });
                }
                Some(JaggedSlice::try_new(offsets, m)?)
            }
            None => None,
        };
        let eta_slice = JaggedSlice::try_new(offsets, eta)?;
        let phi_slice = JaggedSlice::try_new(offsets, phi)?;
        Ok(Self {
            pt: pt_slice,
            eta: eta_slice,
            phi: phi_slice,
            mass: mass_slice,
        })
    }

    /// Constructs a validated [`Particles`] view, panicking with a [`LayoutError`] message if
    /// invalid.
    pub fn new(
        offsets: &'a [usize],
        pt: &'a [F],
        eta: &'a [F],
        phi: &'a [F],
        mass: Option<&'a [F]>,
    ) -> Self {
        Self::try_new(offsets, pt, eta, phi, mass)
            .unwrap_or_else(|err| panic!("invalid Particles layout: {err}"))
    }

    /// Constructs a validated massless [`Particles`] view (`mass = None`).
    pub fn massless(offsets: &'a [usize], pt: &'a [F], eta: &'a [F], phi: &'a [F]) -> Self {
        Self::new(offsets, pt, eta, phi, None)
    }

    /// Number of events in this view.
    #[inline]
    pub fn events(self) -> usize {
        self.pt.events()
    }

    /// Number of active particles across all events (`offsets.last() - offsets[0]`).
    #[inline]
    pub fn len(self) -> usize {
        self.pt.len()
    }

    /// Returns `true` if there are no active particles in any event.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.pt.is_empty()
    }

    /// Returns the underlying `offsets` slice.
    #[inline]
    pub fn offsets(self) -> &'a [usize] {
        self.pt.offsets()
    }

    /// Returns the transverse momentum column as a [`JaggedSlice`].
    #[inline]
    pub fn pt(self) -> JaggedSlice<'a, F> {
        self.pt
    }

    /// Returns the pseudorapidity column as a [`JaggedSlice`].
    #[inline]
    pub fn eta(self) -> JaggedSlice<'a, F> {
        self.eta
    }

    /// Returns the azimuth column as a [`JaggedSlice`].
    #[inline]
    pub fn phi(self) -> JaggedSlice<'a, F> {
        self.phi
    }

    /// Returns the optional mass column as a [`JaggedSlice`].
    #[inline]
    pub fn mass(self) -> Option<JaggedSlice<'a, F>> {
        self.mass
    }

    /// Filters particles across all kinematic columns by an element-level boolean `mask`.
    ///
    /// `mask` is aligned with the active elements of this view (`mask.len() == self.len()`),
    /// matching `JaggedSlice::filter` and `lists::select_mask`.
    ///
    /// # Panics
    ///
    /// Panics if `mask.len() != self.len()`.
    pub fn filter(self, mask: &[bool]) -> OwnedParticles<F>
    where
        F: Copy,
    {
        let active = self.len();
        assert_eq!(
            mask.len(),
            active,
            "Particles::filter: mask length ({}) does not match active particle count ({active})",
            mask.len()
        );
        let n_ev = self.events();
        let offsets = self.offsets();
        let base = offsets[0];
        let pt_vals = self.pt.values();
        let eta_vals = self.eta.values();
        let phi_vals = self.phi.values();
        let mass_vals = self.mass.map(JaggedSlice::values);

        let kept = mask.iter().filter(|&&b| b).count();
        let mut out_offsets = Vec::with_capacity(n_ev + 1);
        let mut out_pt = Vec::with_capacity(kept);
        let mut out_eta = Vec::with_capacity(kept);
        let mut out_phi = Vec::with_capacity(kept);
        let mut out_mass = mass_vals.map(|_| Vec::with_capacity(kept));
        out_offsets.push(0);

        for ev in 0..n_ev {
            for idx in members(offsets, ev) {
                if mask[idx - base] {
                    out_pt.push(pt_vals[idx]);
                    out_eta.push(eta_vals[idx]);
                    out_phi.push(phi_vals[idx]);
                    if let (Some(m_in), Some(m_out)) = (mass_vals, out_mass.as_mut()) {
                        m_out.push(m_in[idx]);
                    }
                }
            }
            out_offsets.push(out_pt.len());
        }

        OwnedParticles {
            offsets: out_offsets,
            pt: out_pt,
            eta: out_eta,
            phi: out_phi,
            mass: out_mass,
        }
    }

    /// Compacts or gathers particles across all kinematic columns using a reusable [`Selection`]
    /// plan (such as from `lists::select_mask` or `lists::select_events`).
    pub fn apply(self, selection: &Selection) -> OwnedParticles<F>
    where
        F: Copy,
    {
        OwnedParticles {
            offsets: normalize_offsets(&selection.offsets),
            pt: selection.apply_flat(self.pt.values()),
            eta: selection.apply_flat(self.eta.values()),
            phi: selection.apply_flat(self.phi.values()),
            mass: self.mass.map(|m| selection.apply_flat(m.values())),
        }
    }

    /// Keeps only the events where `event_mask[event]` is `true`, compacting all columns.
    ///
    /// Reproduces `particles[event_mask]` in Awkward Array.
    ///
    /// # Panics
    ///
    /// Panics if `event_mask.len() != self.events()`.
    pub fn filter_events(self, event_mask: &[bool]) -> OwnedParticles<F>
    where
        F: Copy,
    {
        let n_ev = self.events();
        assert_eq!(
            event_mask.len(),
            n_ev,
            "Particles::filter_events: event_mask length ({}) does not match event count ({n_ev})",
            event_mask.len()
        );
        let offsets = self.offsets();
        let mut kept_events = 0usize;
        let mut kept_particles = 0usize;
        for (ev, &keep) in event_mask.iter().enumerate() {
            if keep {
                kept_events += 1;
                kept_particles += members(offsets, ev).len();
            }
        }
        let pt_vals = self.pt.values();
        let eta_vals = self.eta.values();
        let phi_vals = self.phi.values();
        let mass_vals = self.mass.map(JaggedSlice::values);

        let mut out_offsets = Vec::with_capacity(kept_events + 1);
        let mut out_pt = Vec::with_capacity(kept_particles);
        let mut out_eta = Vec::with_capacity(kept_particles);
        let mut out_phi = Vec::with_capacity(kept_particles);
        let mut out_mass = mass_vals.map(|_| Vec::with_capacity(kept_particles));
        out_offsets.push(0);

        for (ev, &keep) in event_mask.iter().enumerate() {
            if keep {
                let r = members(offsets, ev);
                out_pt.extend_from_slice(&pt_vals[r.clone()]);
                out_eta.extend_from_slice(&eta_vals[r.clone()]);
                out_phi.extend_from_slice(&phi_vals[r.clone()]);
                if let (Some(m_in), Some(m_out)) = (mass_vals, out_mass.as_mut()) {
                    m_out.extend_from_slice(&m_in[r]);
                }
                out_offsets.push(out_pt.len());
            }
        }

        OwnedParticles {
            offsets: out_offsets,
            pt: out_pt,
            eta: out_eta,
            phi: out_phi,
            mass: out_mass,
        }
    }

    /// Truncates each event's particle list to at most `max_len` leading entries (`particles[:, :max_len]`).
    pub fn slice_prefix(self, max_len: usize) -> OwnedParticles<F>
    where
        F: Copy,
    {
        let n_ev = self.events();
        let offsets = self.offsets();
        let mut total = 0usize;
        for ev in 0..n_ev {
            total += members(offsets, ev).len().min(max_len);
        }
        let pt_vals = self.pt.values();
        let eta_vals = self.eta.values();
        let phi_vals = self.phi.values();
        let mass_vals = self.mass.map(JaggedSlice::values);

        let mut out_offsets = Vec::with_capacity(n_ev + 1);
        let mut out_pt = Vec::with_capacity(total);
        let mut out_eta = Vec::with_capacity(total);
        let mut out_phi = Vec::with_capacity(total);
        let mut out_mass = mass_vals.map(|_| Vec::with_capacity(total));
        out_offsets.push(0);

        for ev in 0..n_ev {
            let r = members(offsets, ev);
            let keep = r.len().min(max_len);
            let sub = r.start..r.start + keep;
            out_pt.extend_from_slice(&pt_vals[sub.clone()]);
            out_eta.extend_from_slice(&eta_vals[sub.clone()]);
            out_phi.extend_from_slice(&phi_vals[sub.clone()]);
            if let (Some(m_in), Some(m_out)) = (mass_vals, out_mass.as_mut()) {
                m_out.extend_from_slice(&m_in[sub]);
            }
            out_offsets.push(out_pt.len());
        }

        OwnedParticles {
            offsets: out_offsets,
            pt: out_pt,
            eta: out_eta,
            phi: out_phi,
            mass: out_mass,
        }
    }

    /// Concatenates `self` and `other` event-by-event along `axis = 1`
    /// (`ak.concatenate([self, other], axis=1)`).
    ///
    /// If one collection carries `mass` and the other is massless (`None`), the massless side is
    /// zero-filled (`F::default()`) so mass information is preserved. Returns
    /// [`LayoutError::EventCountMismatch`] when the two views cover different numbers of events.
    pub fn concat(self, other: Particles<'_, F>) -> Result<OwnedParticles<F>, LayoutError>
    where
        F: Copy + Default,
    {
        let n_ev = self.events();
        if n_ev != other.events() {
            return Err(LayoutError::EventCountMismatch {
                left: n_ev,
                right: other.events(),
            });
        }
        let total = self.len() + other.len();
        let a_off = self.offsets();
        let b_off = other.offsets();
        let a_pt = self.pt.values();
        let a_eta = self.eta.values();
        let a_phi = self.phi.values();
        let a_mass = self.mass.map(JaggedSlice::values);
        let b_pt = other.pt.values();
        let b_eta = other.eta.values();
        let b_phi = other.phi.values();
        let b_mass = other.mass.map(JaggedSlice::values);

        let has_mass = a_mass.is_some() || b_mass.is_some();
        let mut out_offsets = Vec::with_capacity(n_ev + 1);
        let mut out_pt = Vec::with_capacity(total);
        let mut out_eta = Vec::with_capacity(total);
        let mut out_phi = Vec::with_capacity(total);
        let mut out_mass = has_mass.then(|| Vec::with_capacity(total));
        out_offsets.push(0);

        for ev in 0..n_ev {
            let ra = members(a_off, ev);
            let rb = members(b_off, ev);
            out_pt.extend_from_slice(&a_pt[ra.clone()]);
            out_pt.extend_from_slice(&b_pt[rb.clone()]);
            out_eta.extend_from_slice(&a_eta[ra.clone()]);
            out_eta.extend_from_slice(&b_eta[rb.clone()]);
            out_phi.extend_from_slice(&a_phi[ra.clone()]);
            out_phi.extend_from_slice(&b_phi[rb.clone()]);
            if let Some(m_out) = out_mass.as_mut() {
                match a_mass {
                    Some(m) => m_out.extend_from_slice(&m[ra]),
                    None => m_out.resize(m_out.len() + ra.len(), F::default()),
                }
                match b_mass {
                    Some(m) => m_out.extend_from_slice(&m[rb]),
                    None => m_out.resize(m_out.len() + rb.len(), F::default()),
                }
            }
            out_offsets.push(out_pt.len());
        }

        Ok(OwnedParticles {
            offsets: out_offsets,
            pt: out_pt,
            eta: out_eta,
            phi: out_phi,
            mass: out_mass,
        })
    }
}

impl<'a, F: Float> Particles<'a, F> {
    /// Returns the four-momentum of the particle at `global_idx` in the backing flat columns.
    #[inline]
    pub fn momentum(self, global_idx: usize) -> Momentum {
        particle(
            global_idx,
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Returns the leading (0th) particle's four-momentum in each event, or `None` for empty events.
    pub fn first_momentum(self) -> Vec<Option<Momentum>> {
        self.nth_momentum(0)
    }

    /// Returns the `k`-th particle's four-momentum in each event, or `None` if an event has fewer
    /// than `k + 1` particles.
    pub fn nth_momentum(self, k: usize) -> Vec<Option<Momentum>> {
        let n_ev = self.events();
        let offsets = self.offsets();
        let mut out = Vec::with_capacity(n_ev);
        for ev in 0..n_ev {
            let r = members(offsets, ev);
            if k < r.len() {
                out.push(Some(self.momentum(r.start + k)));
            } else {
                out.push(None);
            }
        }
        out
    }

    /// Sorts each event's particles in descending order of `pt` (stable, with `NaN` first,
    /// matching `lists::order(..., true)` and `ak.argsort(pt, axis=1, ascending=False)`).
    pub fn sort_by_pt_desc(self) -> OwnedParticles<F> {
        let n_ev = self.events();
        let offsets = self.offsets();
        let total = self.len();
        let pt_vals = self.pt.values();
        let eta_vals = self.eta.values();
        let phi_vals = self.phi.values();
        let mass_vals = self.mass.map(JaggedSlice::values);

        let mut out_pt = Vec::with_capacity(total);
        let mut out_eta = Vec::with_capacity(total);
        let mut out_phi = Vec::with_capacity(total);
        let mut out_mass = mass_vals.map(|_| Vec::with_capacity(total));
        let mut scratch: Vec<(f64, usize)> = Vec::with_capacity(32);

        for ev in 0..n_ev {
            let r = members(offsets, ev);
            scratch.clear();
            scratch.extend(r.map(|idx| (pt_vals[idx].to_f64(), idx)));
            scratch.sort_by(|a, b| cmp_f64_desc_nan_first(a.0, b.0));
            for &(_, idx) in &scratch {
                out_pt.push(pt_vals[idx]);
                out_eta.push(eta_vals[idx]);
                out_phi.push(phi_vals[idx]);
                if let (Some(m_in), Some(m_out)) = (mass_vals, out_mass.as_mut()) {
                    m_out.push(m_in[idx]);
                }
            }
        }

        OwnedParticles {
            offsets: normalize_offsets(offsets),
            pt: out_pt,
            eta: out_eta,
            phi: out_phi,
            mass: out_mass,
        }
    }

    /// Scales each active particle's four-momentum by `factors` (for example, jet energy
    /// corrections): scales `pt` and `mass` (if present) by `factors[i]` while preserving `eta`
    /// and `phi`, returning widened `OwnedParticles<f64>`.
    ///
    /// `factors` is aligned with active elements (`factors.len() == self.len()`).
    ///
    /// # Panics
    ///
    /// Panics if `factors.len() != self.len()`.
    pub fn scale<S: Float>(self, factors: &[S]) -> OwnedParticles<f64> {
        let active = self.len();
        assert_eq!(
            factors.len(),
            active,
            "Particles::scale: factors length ({}) does not match active particle count ({active})",
            factors.len()
        );
        let pt_active = self.pt.active_values();
        let eta_active = self.eta.active_values();
        let phi_active = self.phi.active_values();
        let mass_active = self.mass.map(JaggedSlice::active_values);

        let mut out_pt = Vec::with_capacity(active);
        let mut out_eta = Vec::with_capacity(active);
        let mut out_phi = Vec::with_capacity(active);
        let mut out_mass = mass_active.map(|_| Vec::with_capacity(active));

        for i in 0..active {
            let c = factors[i].to_f64();
            out_pt.push(pt_active[i].to_f64() * c);
            out_eta.push(eta_active[i].to_f64());
            out_phi.push(phi_active[i].to_f64());
            if let (Some(m_in), Some(m_out)) = (mass_active, out_mass.as_mut()) {
                m_out.push(m_in[i].to_f64() * c);
            }
        }

        OwnedParticles {
            offsets: normalize_offsets(self.offsets()),
            pt: out_pt,
            eta: out_eta,
            phi: out_phi,
            mass: out_mass,
        }
    }

    /// Lazy per-event four-momentum sums (delegates to [`sum_per_event`]).
    pub fn sum_per_event(
        self,
    ) -> impl ExactSizeIterator<Item = Momentum> + DoubleEndedIterator + 'a {
        sum_per_event(
            self.offsets(),
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Per-event invariant masses of summed four-momenta (delegates to [`mass_per_event`]).
    pub fn mass_per_event(self) -> Vec<f64> {
        mass_per_event(
            self.offsets(),
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Scalar transverse-momentum sum `H_T` per event (delegates to [`ht`]).
    pub fn ht(self) -> Vec<f64> {
        ht(self.offsets(), self.pt.values())
    }

    /// Missing hadronic transverse momentum vector `MHT` per event (delegates to [`mht`]).
    pub fn mht(self) -> Vec<Transverse> {
        mht(self.offsets(), self.pt.values(), self.phi.values())
    }

    /// Fused per-event unordered pair four-momentum sums (delegates to [`pair_sums`]).
    pub fn pair_sums(self) -> Jagged<Momentum> {
        pair_sums(
            self.offsets(),
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Fused per-event unordered pair invariant masses (delegates to [`pair_masses`]).
    pub fn pair_masses(self) -> Jagged<f64> {
        pair_masses(
            self.offsets(),
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Four-momentum sums for a pre-selected [`Pairs`] table (delegates to [`pair_sums_of`]).
    pub fn pair_sums_of(self, pairs: &Pairs) -> Jagged<Momentum> {
        pair_sums_of(
            pairs,
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Invariant masses for a pre-selected [`Pairs`] table (delegates to [`pair_masses_of`]).
    pub fn pair_masses_of(self, pairs: &Pairs) -> Jagged<f64> {
        pair_masses_of(
            pairs,
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Four-momentum sums for a pre-selected [`Triplets`] table (delegates to [`triplet_sums_of`]).
    pub fn triplet_sums_of(self, triplets: &Triplets) -> Jagged<Momentum> {
        triplet_sums_of(
            triplets,
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Invariant masses for a pre-selected [`Triplets`] table (delegates to [`triplet_masses_of`]).
    pub fn triplet_masses_of(self, triplets: &Triplets) -> Jagged<f64> {
        triplet_masses_of(
            triplets,
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
        )
    }

    /// Fused per-event Cartesian cross-collection four-momentum sums (`a + b` for every
    /// `(a, b)` in `self[ev] × other[ev]`), without allocating a [`CartesianPairs`] table.
    ///
    /// # Panics
    ///
    /// Panics if `self.events() != other.events()`.
    pub fn cross_pair_sums(self, other: Particles<'_, F>) -> Jagged<Momentum> {
        let n_ev = self.events();
        assert_eq!(
            n_ev,
            other.events(),
            "Particles::cross_pair_sums: event count mismatch ({n_ev} vs {})",
            other.events()
        );
        let a_off = self.offsets();
        let b_off = other.offsets();
        let a_pt = self.pt.values();
        let a_eta = self.eta.values();
        let a_phi = self.phi.values();
        let a_mass = self.mass.map(JaggedSlice::values);
        let b_pt = other.pt.values();
        let b_eta = other.eta.values();
        let b_phi = other.phi.values();
        let b_mass = other.mass.map(JaggedSlice::values);

        let mut pair_offsets = Vec::with_capacity(n_ev + 1);
        pair_offsets.push(0usize);
        let mut total_pairs = 0usize;
        for ev in 0..n_ev {
            let p = members(a_off, ev)
                .len()
                .checked_mul(members(b_off, ev).len())
                .expect("Particles::cross_pair_sums: pair count overflowed usize");
            total_pairs = total_pairs
                .checked_add(p)
                .expect("Particles::cross_pair_sums: total pair count overflowed usize");
            pair_offsets.push(total_pairs);
        }

        #[cfg(feature = "rayon")]
        if n_ev > 0
            && (self.len() + other.len() >= RAYON_PARTICLE_THRESHOLD
                || total_pairs >= RAYON_WORK_THRESHOLD)
        {
            let chunk_ev = (n_ev / 64).max(64);
            let chunks: Vec<Vec<Momentum>> = (0..n_ev)
                .into_par_iter()
                .chunks(chunk_ev)
                .map(|ev_chunk| {
                    let first_ev = ev_chunk[0];
                    let last_ev = *ev_chunk.last().unwrap();
                    let cap = pair_offsets[last_ev + 1] - pair_offsets[first_ev];
                    let mut local = Vec::with_capacity(cap);
                    let mut a_moms = Vec::with_capacity(16);
                    let mut b_moms = Vec::with_capacity(16);
                    for ev in ev_chunk {
                        let ra = members(a_off, ev);
                        let rb = members(b_off, ev);
                        if !ra.is_empty() && !rb.is_empty() {
                            fill_event_momenta(&mut a_moms, ra, a_pt, a_eta, a_phi, a_mass);
                            fill_event_momenta(&mut b_moms, rb, b_pt, b_eta, b_phi, b_mass);
                            for &ma in &a_moms {
                                for &mb in &b_moms {
                                    local.push(ma.plus(mb));
                                }
                            }
                        }
                    }
                    local
                })
                .collect();
            let mut values = Vec::with_capacity(total_pairs);
            for chunk in chunks {
                values.extend_from_slice(&chunk);
            }
            return Jagged {
                offsets: pair_offsets,
                values,
            };
        }

        let mut values = Vec::with_capacity(total_pairs);
        let mut a_moms = Vec::with_capacity(16);
        let mut b_moms = Vec::with_capacity(16);
        for ev in 0..n_ev {
            let ra = members(a_off, ev);
            let rb = members(b_off, ev);
            if !ra.is_empty() && !rb.is_empty() {
                fill_event_momenta(&mut a_moms, ra, a_pt, a_eta, a_phi, a_mass);
                fill_event_momenta(&mut b_moms, rb, b_pt, b_eta, b_phi, b_mass);
                for &ma in &a_moms {
                    for &mb in &b_moms {
                        values.push(ma.plus(mb));
                    }
                }
            }
        }
        Jagged {
            offsets: pair_offsets,
            values,
        }
    }

    /// Fused per-event Cartesian cross-collection invariant masses (`(a + b).mass()` for every
    /// `(a, b)` in `self[ev] × other[ev]`), without allocating a [`CartesianPairs`] table.
    ///
    /// # Panics
    ///
    /// Panics if `self.events() != other.events()`.
    pub fn cross_pair_masses(self, other: Particles<'_, F>) -> Jagged<f64> {
        let n_ev = self.events();
        assert_eq!(
            n_ev,
            other.events(),
            "Particles::cross_pair_masses: event count mismatch ({n_ev} vs {})",
            other.events()
        );
        let a_off = self.offsets();
        let b_off = other.offsets();
        let a_pt = self.pt.values();
        let a_eta = self.eta.values();
        let a_phi = self.phi.values();
        let a_mass = self.mass.map(JaggedSlice::values);
        let b_pt = other.pt.values();
        let b_eta = other.eta.values();
        let b_phi = other.phi.values();
        let b_mass = other.mass.map(JaggedSlice::values);

        let mut pair_offsets = Vec::with_capacity(n_ev + 1);
        pair_offsets.push(0usize);
        let mut total_pairs = 0usize;
        for ev in 0..n_ev {
            let p = members(a_off, ev)
                .len()
                .checked_mul(members(b_off, ev).len())
                .expect("Particles::cross_pair_masses: pair count overflowed usize");
            total_pairs = total_pairs
                .checked_add(p)
                .expect("Particles::cross_pair_masses: total pair count overflowed usize");
            pair_offsets.push(total_pairs);
        }

        #[cfg(feature = "rayon")]
        if n_ev > 0
            && (self.len() + other.len() >= RAYON_PARTICLE_THRESHOLD
                || total_pairs >= RAYON_WORK_THRESHOLD)
        {
            let chunk_ev = (n_ev / 64).max(64);
            let chunks: Vec<Vec<f64>> = (0..n_ev)
                .into_par_iter()
                .chunks(chunk_ev)
                .map(|ev_chunk| {
                    let first_ev = ev_chunk[0];
                    let last_ev = *ev_chunk.last().unwrap();
                    let cap = pair_offsets[last_ev + 1] - pair_offsets[first_ev];
                    let mut local = Vec::with_capacity(cap);
                    let mut a_moms = Vec::with_capacity(16);
                    let mut b_moms = Vec::with_capacity(16);
                    for ev in ev_chunk {
                        let ra = members(a_off, ev);
                        let rb = members(b_off, ev);
                        if !ra.is_empty() && !rb.is_empty() {
                            fill_event_momenta(&mut a_moms, ra, a_pt, a_eta, a_phi, a_mass);
                            fill_event_momenta(&mut b_moms, rb, b_pt, b_eta, b_phi, b_mass);
                            for &ma in &a_moms {
                                for &mb in &b_moms {
                                    local.push(ma.plus(mb).mass());
                                }
                            }
                        }
                    }
                    local
                })
                .collect();
            let mut values = Vec::with_capacity(total_pairs);
            for chunk in chunks {
                values.extend_from_slice(&chunk);
            }
            return Jagged {
                offsets: pair_offsets,
                values,
            };
        }

        let mut values = Vec::with_capacity(total_pairs);
        let mut a_moms = Vec::with_capacity(16);
        let mut b_moms = Vec::with_capacity(16);
        for ev in 0..n_ev {
            let ra = members(a_off, ev);
            let rb = members(b_off, ev);
            if !ra.is_empty() && !rb.is_empty() {
                fill_event_momenta(&mut a_moms, ra, a_pt, a_eta, a_phi, a_mass);
                fill_event_momenta(&mut b_moms, rb, b_pt, b_eta, b_phi, b_mass);
                for &ma in &a_moms {
                    for &mb in &b_moms {
                        values.push(ma.plus(mb).mass());
                    }
                }
            }
        }
        Jagged {
            offsets: pair_offsets,
            values,
        }
    }

    /// Cross-collection four-momentum sums for a pre-selected [`CartesianPairs`] table
    /// (delegates to [`cross_pair_sums`]).
    pub fn cross_pair_sums_of(
        self,
        pairs: &CartesianPairs,
        other: Particles<'_, F>,
    ) -> Jagged<Momentum> {
        cross_pair_sums(
            pairs,
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
            other.pt.values(),
            other.eta.values(),
            other.phi.values(),
            other.mass.map(JaggedSlice::values),
        )
    }

    /// Cross-collection invariant masses for a pre-selected [`CartesianPairs`] table
    /// (delegates to [`cross_pair_masses`]).
    pub fn cross_pair_masses_of(
        self,
        pairs: &CartesianPairs,
        other: Particles<'_, F>,
    ) -> Jagged<f64> {
        cross_pair_masses(
            pairs,
            self.pt.values(),
            self.eta.values(),
            self.phi.values(),
            self.mass.map(JaggedSlice::values),
            other.pt.values(),
            other.eta.values(),
            other.phi.values(),
            other.mass.map(JaggedSlice::values),
        )
    }

    /// Borrows this particle collection's `(offsets, eta, phi)` columns as a zero-copy
    /// [`crate::tables::Directions`] view for `ΔR` matching and overlap removal.
    #[inline]
    pub fn directions(self) -> crate::tables::Directions<'a, F> {
        crate::tables::Directions::new(self.offsets(), self.eta.values(), self.phi.values())
    }

    /// Returns all unordered pairs of distinct particles within each event as a symmetric
    /// [`Pairs`] table of global indices into this view's backing columns
    /// (delegates to [`crate::lists::pair_indices`]).
    pub fn pairs(self) -> crate::Pairs {
        crate::lists::pair_indices(self.offsets())
    }

    /// Returns all unordered triplets of distinct particles within each event as a [`Triplets`]
    /// table of global indices into this view's backing columns
    /// (delegates to [`crate::lists::triplets`]).
    pub fn triplets(self) -> crate::Triplets {
        crate::lists::triplets(self.offsets())
    }

    /// Returns all cross-collection Cartesian pairs `(left, right)` between `self` and `other`
    /// within each event as a [`CartesianPairs`] table (delegates to [`crate::lists::cartesian`]).
    ///
    /// # Panics
    ///
    /// Panics if `self.events() != other.events()`.
    pub fn cartesian<G: Float>(self, other: Particles<'_, G>) -> crate::CartesianPairs {
        crate::lists::cartesian(self.offsets(), other.offsets())
    }

    /// Broadcasts a per-event azimuth `event_phi` (such as `MET_phi`) against every particle's
    /// azimuth in each event, returning wrapped `Δφ ∈ [-π, π]` as a normalized [`Jagged<f64>`]
    /// (delegates to [`crate::angles::delta_phi_to_event`]).
    ///
    /// # Panics
    ///
    /// Panics if `self.events() != event_phi.len()`.
    pub fn delta_phi_to_event<G: Float>(self, event_phi: &[G]) -> crate::Jagged<f64> {
        angles::delta_phi_to_event_mixed(self.offsets(), self.phi.values(), event_phi)
    }
}

/// Owned columnar particle collection produced by filtering, sorting, concatenating, or scaling
/// a [`Particles`] view.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OwnedParticles<F = f64> {
    /// Event boundaries into the flat kinematic columns, length `events + 1`, starting at `0`.
    pub offsets: Vec<usize>,
    /// Flat transverse momentum column.
    pub pt: Vec<F>,
    /// Flat pseudorapidity column.
    pub eta: Vec<F>,
    /// Flat azimuth column.
    pub phi: Vec<F>,
    /// Optional flat invariant mass column (`None` for massless collections).
    pub mass: Option<Vec<F>>,
}

impl<F> Default for OwnedParticles<F> {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            pt: Vec::new(),
            eta: Vec::new(),
            phi: Vec::new(),
            mass: None,
        }
    }
}

impl<F> OwnedParticles<F> {
    /// Borrows this owned collection as a validated zero-copy [`Particles`] view.
    ///
    /// # Panics
    ///
    /// Panics if `offsets` or column lengths violate [`Particles`] layout invariants.
    pub fn as_view(&self) -> Particles<'_, F> {
        Particles::new(
            &self.offsets,
            &self.pt,
            &self.eta,
            &self.phi,
            self.mass.as_deref(),
        )
    }

    /// Number of events in this collection.
    pub fn events(&self) -> usize {
        events(&self.offsets)
    }

    /// Number of active particles across all events.
    pub fn len(&self) -> usize {
        active_len(&self.offsets)
    }

    /// Returns `true` if there are no active particles in any event.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    fn close(ours: f64, theirs: f64) -> bool {
        (ours - theirs).abs() <= 1e-12 * theirs.abs().max(1.0)
    }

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

    #[test]
    fn from_detector_clamps_spacelike_negative_mass_and_preserves_nan() {
        // Matches vector 1.8.1 and coffea 2026.7.0: max(p^2 + m|m|, 0) -> E = 0.0.
        let clamped = Momentum::from_detector(0.0, 0.0, 0.0, -3.0);
        assert_eq!(clamped.e, 0.0);
        assert_eq!(clamped.px, 0.0);
        assert_eq!(clamped.py, 0.0);
        assert_eq!(clamped.pz, 0.0);

        let partial = Momentum::from_detector(2.0, 0.0, 0.0, -3.0);
        assert_eq!(partial.e, 0.0);
        assert_eq!(partial.px, 2.0);
        assert_eq!(partial.mass(), -2.0);

        // NaN must NOT be swallowed by clamping (unlike f64::max).
        assert!(Momentum::from_detector(f64::NAN, 0.0, 0.0, 1.0).e.is_nan());
        assert!(Momentum::from_detector(1.0, f64::NAN, 0.0, 1.0).e.is_nan());
        assert!(Momentum::from_detector(1.0, 0.0, 0.0, f64::NAN).e.is_nan());

        // Extreme beam GenPart (pt = 0, |eta| > 710): 0 * inf = NaN, matching vector/coffea.
        let beam = Momentum::from_detector(0.0, 1000.0, 0.0, 0.0);
        assert!(beam.e.is_nan());
        assert!(beam.pz.is_nan());
    }

    #[test]
    fn momentum_constructors_traits_and_kinematics_match_vector() {
        let v = Momentum::from_cartesian(3.0, 4.0, 12.0, 15.0);
        assert_eq!(v.mass2(), 56.0);
        assert!(close(v.mass(), 56.0_f64.sqrt()));
        assert_eq!(v.pt2(), 25.0);
        assert_eq!(v.pt(), 5.0);
        assert_eq!(v.p2(), 169.0);
        assert_eq!(v.p(), 13.0);
        assert!(close(v.phi(), 0.9272952180016122));
        assert!(close(v.eta(), 1.6094379124341003));
        assert!(close(v.theta(), 0.3947911196997614));
        assert!(close(v.rapidity(), 1.0986122886681098));
        assert_eq!(v.mt2(), 81.0);
        assert_eq!(v.mt(), 9.0);
        assert!(close(v.et(), 15.0 * 5.0 / 13.0));
        assert!(close(v.beta(), 13.0 / 15.0));
        assert!(close(v.gamma(), 15.0 / 56.0_f64.sqrt()));
        assert!(v.is_timelike() && !v.is_spacelike() && !v.is_lightlike());

        // True 3D unit vector (norm == 1.0, avoiding coffea's rho bug).
        let u = v.unit3();
        assert!(close(u[0], 3.0 / 13.0));
        assert!(close(u[1], 4.0 / 13.0));
        assert!(close(u[2], 12.0 / 13.0));
        assert!(close(u[0] * u[0] + u[1] * u[1] + u[2] * u[2], 1.0));

        // Zero vector edge cases matching vector 1.8.1.
        let z = Momentum::default();
        assert_eq!(z.theta(), 0.0);
        assert_eq!(z.beta(), 0.0);
        assert_eq!(z.gamma(), f64::INFINITY);
        assert_eq!(z.mt(), 0.0);
        assert!(z.et().is_nan());
        assert_eq!(z.unit3(), [0.0, 0.0, 0.0]);
        assert!(z.is_lightlike() && !z.is_timelike() && !z.is_spacelike());

        // Spacelike mt -> NaN; lightlike -> is_lightlike.
        let sp_mt = Momentum::from_cartesian(1.0, 0.0, 5.0, 3.0);
        assert!(sp_mt.is_spacelike());
        assert_eq!(sp_mt.mt2(), -16.0);
        assert!(sp_mt.mt().is_nan());
        let photon = Momentum::from_cartesian(0.0, 0.0, -5.0, 5.0);
        assert!(photon.is_lightlike());
        assert!(close(photon.theta(), PI));
        assert_eq!(photon.et(), 0.0);
        assert_eq!(photon.beta(), 1.0);
        assert_eq!(photon.gamma(), f64::INFINITY);

        // from_pt_eta_phi_e round-trip.
        let v2 = Momentum::from_pt_eta_phi_e(v.pt(), v.eta(), v.phi(), v.e);
        assert!(close(v2.px, v.px) && close(v2.py, v.py) && close(v2.pz, v.pz) && v2.e == v.e);

        // Operator traits: Add, AddAssign, Sub, SubAssign, Neg, Mul, Div, Sum, Display.
        let a = Momentum::from_cartesian(1.0, 2.0, 3.0, 10.0);
        let b = Momentum::from_cartesian(4.0, -1.0, 2.0, 8.0);
        assert_eq!(a + b, a.plus(b));
        assert_eq!(a - b, a.minus(b));
        assert_eq!(-a, Momentum::from_cartesian(-1.0, -2.0, -3.0, -10.0));
        assert_eq!(a.neg3(), Momentum::from_cartesian(-1.0, -2.0, -3.0, 10.0));
        assert_eq!(a * 2.5, a.scale(2.5));
        assert_eq!(2.5 * a, a.scale(2.5));
        assert_eq!(a / 2.0, Momentum::from_cartesian(0.5, 1.0, 1.5, 5.0));

        let mut acc = a;
        acc += b;
        assert_eq!(acc, a + b);
        acc -= b;
        assert_eq!(acc, a);

        let list = [a, b];
        let s1: Momentum = list.into_iter().sum();
        let s2: Momentum = list.iter().sum();
        assert_eq!(s1, Momentum::default() + a + b);
        assert_eq!(s2, s1);
        assert_eq!(format!("{a}"), "Momentum(e=10, px=1, py=2, pz=3)");
    }

    #[test]
    fn products_angles_and_lorentz_boosts_match_vector_and_invariants() {
        let a = Momentum::from_detector(40.0, 0.62, 0.3, 4.1);
        let b = Momentum::from_detector(27.9, -1.89, -2.6, 0.0);
        let parent = a + b;

        // Verified against vector 1.8.1 live output.
        assert!(close(a.dot(b), 8011.617545644705));
        assert_eq!(a.dot(a), a.mass2());
        assert!(close(a.dot3(b), -3467.5087505641977));
        assert_eq!(a.dot3(a), a.p2());

        let c3 = a.cross3(b);
        assert!(close(c3[0], -686.643311098022));
        assert!(close(c3[1], 2816.4849291016185));
        assert!(close(c3[2], -267.0022514028041));
        // Cross product is orthogonal to both inputs.
        assert!((c3[0] * a.px + c3[1] * a.py + c3[2] * a.pz).abs() < 1e-10);
        assert!((c3[0] * b.px + c3[1] * b.py + c3[2] * b.pz).abs() < 1e-10);

        assert!(close(a.delta_phi(b), 2.9));
        assert!(close(a.delta_r2(b), 14.7101));
        assert!(close(a.delta_r(b), 3.8353748187106826));

        // Boost along +beta3 matches vector.boost_beta3(parent.to_beta3()).
        let [bx, by, bz] = parent.boost_vector();
        let a_boosted = a.boost(bx, by, bz);
        assert!(close(a_boosted.px, 43.157503904209676));
        assert!(close(a_boosted.py, 10.935527516834721));
        assert!(close(a_boosted.pz, 4.3667686594513135));
        assert!(close(a_boosted.e, 44.922539708241));
        assert!(close(a_boosted.mass(), 4.1));

        // Zero boost is exact identity.
        assert_eq!(a.boost(0.0, 0.0, 0.0), a);
        // Superluminal / lightlike boost returns NaN.
        assert!(a.boost(1.0, 0.0, 0.0).e.is_nan());
        assert!(a.boost(0.8, 0.8, 0.0).e.is_nan());

        // Boost parent into its own rest frame: p = 0, E = mass.
        let p_rest = parent.boost_to_rest_of(parent);
        assert!(p_rest.px.abs() < 1e-12);
        assert!(p_rest.py.abs() < 1e-12);
        assert!(p_rest.pz.abs() < 1e-12);
        assert!(close(p_rest.e, parent.mass()));

        // Daughters in parent's rest frame are back-to-back and preserve invariant masses & dot product.
        let a_cm = a.boost_to_rest_of(parent);
        let b_cm = b.boost_to_rest_of(parent);
        assert!(close(a_cm.px, 32.28796787620142));
        assert!(close(a_cm.py, 12.881827012293886));
        assert!(close(a_cm.pz, 52.85032015325594));
        assert!(close(a_cm.e, 63.39101416644894));
        assert!(close(a_cm.mass(), 4.1));
        assert!(b_cm.mass2().abs() < 1e-10);
        assert!(b_cm.mass().abs() < 1e-5);
        assert!((a_cm + b_cm).pt() < 1e-12);
        assert!((a_cm + b_cm).pz.abs() < 1e-12);
        assert!(close((a_cm + b_cm).e, parent.mass()));
        assert!(close(a_cm.dot(b_cm), a.dot(b)));

        // Round-trip: boost CM back by +beta3 recovers lab frame.
        let a_back = a_cm.boost(bx, by, bz);
        assert!(close(a_back.e, a.e));
        assert!(close(a_back.px, a.px));
        assert!(close(a_back.py, a.py));
        assert!(close(a_back.pz, a.pz));

        // High-boost parent (10 TeV Z boson, gamma ~ 413): preserves mass and dot product cleanly.
        let boosted_z = Momentum::from_detector(10_000.0, 2.0, 0.5, 91.1876);
        let z_rest = boosted_z.boost_to_rest_of(boosted_z);
        assert!(z_rest.p() < 1e-8);
        assert!((z_rest.e - boosted_z.mass()).abs() < 1e-8);
        let a_in_z = a.boost_to_rest_of(boosted_z);
        assert!((a_in_z.mass() - 4.1).abs() < 1e-8);
        assert!((a_in_z.dot(z_rest) - a.dot(boosted_z)).abs() <= 1e-10 * a.dot(boosted_z).abs());

        // Extreme ultra-relativistic parent (gamma ~ 3.5e5): stays accurate without 1 - beta^2 blowup.
        let ultra = Momentum::from_detector(10_000.0, 2.0, 0.5, 0.10566);
        let ultra_rest = ultra.boost_to_rest_of(ultra);
        assert!(ultra_rest.p() < 1e-4);
        assert!((ultra_rest.e - ultra.mass()).abs() < 1e-5);
        let a_ultra = a.boost_to_rest_of(ultra);
        assert!((a_ultra.mass() - 4.1).abs() < 1e-2);

        // Non-timelike parent returns NaN.
        assert!(a.boost_to_rest_of(Momentum::default()).e.is_nan());
        assert!(a
            .boost_to_rest_of(Momentum::from_cartesian(0.0, 0.0, 5.0, 5.0))
            .e
            .is_nan()); // lightlike
        assert!(a
            .boost_to_rest_of(Momentum::from_cartesian(5.0, 0.0, 0.0, 3.0))
            .e
            .is_nan()); // spacelike
    }

    #[test]
    fn transverse_and_two_body_transverse_mass() {
        let t1 = Transverse::from_pt_phi(3.0, 0.0);
        let t2 = Transverse::from_pt_phi(4.0, FRAC_PI_2);
        let sum = t1 + t2;
        assert!(close(sum.px, 3.0));
        assert!(close(sum.py, 4.0));
        assert!(close(sum.pt(), 5.0));
        assert!(close(sum.pt2(), 25.0));
        assert!(close(t1.delta_phi(t2), -FRAC_PI_2));
        assert_eq!(t1 - t2, t1.minus(t2));
        assert_eq!(-t1, Transverse::from_cartesian(-3.0, -0.0));
        assert_eq!(t1 * 2.0, t1.scale(2.0));
        assert_eq!(2.0 * t1, t1.scale(2.0));
        assert_eq!(t1 / 2.0, Transverse::from_cartesian(1.5, 0.0));
        let mut acc = t1;
        acc += t2;
        assert_eq!(acc, sum);
        acc -= t2;
        assert!(close(acc.px, t1.px) && close(acc.py, t1.py));
        let summed: Transverse = [t1, t2].into_iter().sum();
        assert_eq!(summed, sum);
        let summed_ref: Transverse = [t1, t2].iter().sum();
        assert_eq!(summed_ref, sum);
        assert_eq!(
            format!("{}", Transverse::from_cartesian(1.5, -2.5)),
            "Transverse(px=1.5, py=-2.5)"
        );

        // W Jacobian peak: pt1 = pt2 = 40, back-to-back -> M_T = 80.
        assert!(close(transverse_mass(40.0, 0.3, 40.0, 0.3 - PI), 80.0));
        // Collinear -> 0.
        assert_eq!(transverse_mass(40.0, 1.2, 50.0, 1.2), 0.0);
        // NaN propagates.
        assert!(transverse_mass(f64::NAN, 0.0, 40.0, PI).is_nan());
        assert!(transverse_mass(40.0, f64::NAN, 40.0, PI).is_nan());

        // Slice version for both f64 and f32.
        let mt64 = transverse_mass_slice(&[40.0_f64, 30.0], &[0.0, 0.5], &[40.0, 30.0], &[PI, 0.5]);
        let mt32 = transverse_mass_slice(
            &[40.0_f32, 30.0],
            &[0.0_f32, 0.5],
            &[40.0_f32, 30.0],
            &[PI as f32, 0.5],
        );
        assert!(close(mt64[0], 80.0));
        assert_eq!(mt64[1], 0.0);
        assert!(close(mt32[0], 80.0));
        assert_eq!(mt32[1], 0.0);
    }

    #[test]
    fn f32_and_f64_are_bit_identical_and_iterators_are_exact_and_double_ended() {
        let offsets = [0, 2, 2, 5];
        let pt32 = [40.0_f32, 27.9, 15.5, 22.25, 9.75];
        let eta32 = [0.62_f32, -1.89, 0.1, -0.4, 1.2];
        let phi32 = [0.3_f32, -2.6, 1.5, -1.2, 2.8];
        let mass32 = [4.1_f32, 0.0, 0.105, 1.77, 0.0];

        let pt64: Vec<f64> = pt32.iter().map(|&x| x as f64).collect();
        let eta64: Vec<f64> = eta32.iter().map(|&x| x as f64).collect();
        let phi64: Vec<f64> = phi32.iter().map(|&x| x as f64).collect();
        let mass64: Vec<f64> = mass32.iter().map(|&x| x as f64).collect();

        // sum_per_event: ExactSize + DoubleEnded + 0-ULP f32 vs f64.
        let it32 = sum_per_event(&offsets, &pt32, &eta32, &phi32, Some(&mass32));
        assert_eq!(it32.len(), 3);
        let rev32: Vec<Momentum> = it32.rev().collect();
        let fwd64: Vec<Momentum> =
            sum_per_event(&offsets, &pt64, &eta64, &phi64, Some(&mass64)).collect();
        assert_eq!(rev32.into_iter().rev().collect::<Vec<_>>(), fwd64);

        // mass_per_event 0-ULP bit parity.
        let m32 = mass_per_event(&offsets, &pt32, &eta32, &phi32, Some(&mass32));
        let m64 = mass_per_event(&offsets, &pt64, &eta64, &phi64, Some(&mass64));
        assert_eq!(
            m32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            m64.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        // pair_sum ExactSize + DoubleEnded + pair_mass + fused pair_sums / pair_masses.
        let (p_first, p_second) = crate::lists::pairs(&offsets);
        let ps_it = pair_sum(
            &p_first.values,
            &p_second,
            &pt32,
            &eta32,
            &phi32,
            Some(&mass32),
        );
        assert_eq!(ps_it.len(), 4);
        let ps_rev: Vec<Momentum> = ps_it.rev().collect();
        let ps_fused = pair_sums(&offsets, &pt64, &eta64, &phi64, Some(&mass64));
        assert_eq!(ps_fused.offsets, p_first.offsets);
        assert_eq!(
            ps_rev.into_iter().rev().collect::<Vec<_>>(),
            ps_fused.values
        );

        let pm32 = pair_mass(
            &p_first.values,
            &p_second,
            &pt32,
            &eta32,
            &phi32,
            Some(&mass32),
        );
        let pm_fused = pair_masses(&offsets, &pt64, &eta64, &phi64, Some(&mass64));
        assert_eq!(pm_fused.offsets, p_first.offsets);
        assert_eq!(
            pm32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            pm_fused
                .values
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );

        // Triplets: fused vs triplet_sums_of / triplet_masses_of.
        let triplets = Triplets {
            offsets: vec![0, 0, 0, 1],
            first: vec![2],
            second: vec![3],
            third: vec![4],
        };
        let ts32 = triplet_sums_of(&triplets, &pt32, &eta32, &phi32, Some(&mass32));
        let tm32 = triplet_masses_of(&triplets, &pt32, &eta32, &phi32, Some(&mass32));
        let tm_fused = triplet_masses(&offsets, &pt64, &eta64, &phi64, Some(&mass64));
        assert_eq!(tm_fused.offsets, triplets.offsets);
        assert_eq!(tm32.values[0].to_bits(), tm_fused.values[0].to_bits());
        assert_eq!(
            ts32.values[0].mass().to_bits(),
            tm_fused.values[0].to_bits()
        );
    }

    #[test]
    fn nonzero_base_offsets_and_empty_offsets_work_across_all_kernels() {
        // Backing array has 2 prefix junk particles (NaN!) at indices 0..2.
        let offsets = [2, 5, 5, 7];
        let pt = [f64::NAN, f64::NAN, 40.0, 30.0, 20.0, 15.0, 25.0];
        let eta = [f64::NAN, f64::NAN, 0.5, -0.3, 1.1, -0.8, 0.2];
        let phi = [f64::NAN, f64::NAN, 0.1, -1.5, 2.2, 0.0, PI];
        let mass = [f64::NAN, f64::NAN, 1.0, 2.0, 0.5, 0.0, 0.0];

        let norm_off = [0, 3, 3, 5];
        let (n_pt, n_eta, n_phi, n_mass) = (&pt[2..], &eta[2..], &phi[2..], &mass[2..]);

        assert_eq!(
            mass_per_event(&offsets, &pt, &eta, &phi, Some(&mass)),
            mass_per_event(&norm_off, n_pt, n_eta, n_phi, Some(n_mass))
        );
        assert_eq!(
            pair_sums(&offsets, &pt, &eta, &phi, Some(&mass)),
            pair_sums(&norm_off, n_pt, n_eta, n_phi, Some(n_mass))
        );
        assert_eq!(
            pair_masses(&offsets, &pt, &eta, &phi, Some(&mass)),
            pair_masses(&norm_off, n_pt, n_eta, n_phi, Some(n_mass))
        );
        assert_eq!(
            triplet_masses(&offsets, &pt, &eta, &phi, Some(&mass)),
            triplet_masses(&norm_off, n_pt, n_eta, n_phi, Some(n_mass))
        );
        assert_eq!(ht(&offsets, &pt), ht(&norm_off, n_pt));
        assert_eq!(mht(&offsets, &pt, &phi), mht(&norm_off, n_pt, n_phi));

        // Sliced Pairs / Triplets / CartesianPairs with offsets[0] > 0.
        let sliced_pairs = Pairs {
            offsets: vec![1, 4, 4, 5],
            first: vec![0, 2, 2, 3, 5],
            second: vec![1, 3, 4, 4, 6],
        };
        assert_eq!(
            pair_masses_of(&sliced_pairs, &pt, &eta, &phi, Some(&mass)),
            pair_masses(&norm_off, n_pt, n_eta, n_phi, Some(n_mass))
        );
        assert_eq!(
            pair_sums_of(&sliced_pairs, &pt, &eta, &phi, Some(&mass)),
            pair_sums(&norm_off, n_pt, n_eta, n_phi, Some(n_mass))
        );

        let sliced_triplets = Triplets {
            offsets: vec![1, 2, 2, 2],
            first: vec![0, 2],
            second: vec![1, 3],
            third: vec![0, 4],
        };
        assert_eq!(
            triplet_masses_of(&sliced_triplets, &pt, &eta, &phi, Some(&mass)),
            triplet_masses(&norm_off, n_pt, n_eta, n_phi, Some(n_mass))
        );

        // Empty offsets `&[]` produce normalized `offsets = [0]` and empty `values`.
        assert_eq!(
            pair_sums::<f64>(&[], &[], &[], &[], None),
            Jagged::default()
        );
        assert_eq!(
            pair_masses::<f64>(&[], &[], &[], &[], None),
            Jagged::default()
        );
        assert_eq!(
            triplet_masses::<f64>(&[], &[], &[], &[], None),
            Jagged::default()
        );
        assert!(ht::<f64>(&[], &[]).is_empty());
        assert!(mht::<f64>(&[], &[], &[]).is_empty());
        assert!(mass_per_event::<f64>(&[], &[], &[], &[], None).is_empty());
    }

    #[test]
    fn ht_mht_and_type1_met_shift() {
        let offsets = [0, 2, 2, 1 + 2];
        let pt = [50.0, 50.0, 30.0];
        let phi = [0.0, PI, FRAC_PI_2];
        assert_eq!(ht(&offsets, &pt), [100.0, 0.0, 30.0]);

        let mht_vecs = mht(&offsets, &pt, &phi);
        assert!(mht_vecs[0].pt() < 1e-12);
        // Empty event -> (0.0, 0.0) with phi == 0.0 (not -pi from -0.0!).
        assert_eq!(mht_vecs[1].pt(), 0.0);
        assert_eq!(mht_vecs[1].phi(), 0.0);
        // Recoil opposite +y jet is -y (phi == -pi/2).
        assert!(close(mht_vecs[2].pt(), 30.0));
        assert!(close(mht_vecs[2].phi(), -FRAC_PI_2));

        // Type-1 MET shift: raw jet px=+100 scaled to +110 shifts MET_px by -10.
        let met_shifted = type1_met_shift(
            &[20.0, 50.0],
            &[0.0, FRAC_PI_2],
            &[0, 1, 2],
            &[100.0, 40.0],
            &[0.0, 0.0],
            &[0, 1, 2],
            &[110.0, 40.0],
            &[0.0, 0.0],
        );
        assert!(close(met_shifted[0].px, 10.0));
        assert!(met_shifted[0].py.abs() < 1e-12);
        // Unchanged jet -> exact MET preserved.
        assert!(close(
            met_shifted[1].px,
            Transverse::from_pt_phi(50.0, FRAC_PI_2).px
        ));
        assert!(close(met_shifted[1].py, 50.0));
    }

    #[test]
    fn cross_pair_sums_and_masses_match_fused_view() {
        let a_off = [0, 2, 2, 3];
        let (a_pt, a_eta, a_phi, a_m) = (
            [30.0, 20.0, 50.0],
            [0.5, -0.5, 0.1],
            [0.0, 1.0, -1.0],
            [0.105, 0.105, 0.105],
        );
        let b_off = [0, 1, 2, 4];
        let (b_pt, b_eta, b_phi, b_m) = (
            [40.0, 10.0, 25.0, 35.0],
            [-0.2, 0.0, 0.8, -1.2],
            [PI, 0.0, 2.0, -2.5],
            [0.0, 0.0, 4.5, 5.0],
        );

        let cart = CartesianPairs {
            offsets: vec![0, 2, 2, 4],
            left: vec![0, 1, 2, 2],
            right: vec![0, 0, 2, 3],
        };

        let a_view = Particles::new(&a_off, &a_pt, &a_eta, &a_phi, Some(&a_m));
        let b_view = Particles::new(&b_off, &b_pt, &b_eta, &b_phi, Some(&b_m));

        let sums_direct = cross_pair_sums(
            &cart,
            &a_pt,
            &a_eta,
            &a_phi,
            Some(&a_m),
            &b_pt,
            &b_eta,
            &b_phi,
            Some(&b_m),
        );
        let masses_direct = cross_pair_masses(
            &cart,
            &a_pt,
            &a_eta,
            &a_phi,
            Some(&a_m),
            &b_pt,
            &b_eta,
            &b_phi,
            Some(&b_m),
        );
        let sums_fused = a_view.cross_pair_sums(b_view);
        let masses_fused = a_view.cross_pair_masses(b_view);
        let sums_of = a_view.cross_pair_sums_of(&cart, b_view);
        let masses_of = a_view.cross_pair_masses_of(&cart, b_view);

        assert_eq!(sums_direct, sums_fused);
        assert_eq!(sums_of, sums_fused);
        assert_eq!(masses_direct, masses_fused);
        assert_eq!(masses_of, masses_fused);
        for (s, &m) in sums_fused.values.iter().zip(&masses_fused.values) {
            assert_eq!(s.mass().to_bits(), m.to_bits());
        }
    }

    #[test]
    fn particles_view_and_owned_particles_operations() {
        // Validation errors.
        assert_eq!(
            Particles::<f64>::try_new(&[], &[], &[], &[], None),
            Err(LayoutError::EmptyOffsets)
        );
        assert_eq!(
            Particles::try_new(&[0, 2], &[1.0, 2.0], &[0.0], &[0.0, 0.0], None),
            Err(LayoutError::ColumnLengthMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            Particles::try_new(&[0, 2], &[1.0, 2.0], &[0.0, 0.0], &[0.0, 0.0], Some(&[0.0])),
            Err(LayoutError::ColumnLengthMismatch {
                expected: 2,
                actual: 1
            })
        );

        // Construct with sliced offsets[0] > 0 and f32 inputs.
        let offsets = [1, 4, 4, 6];
        let pt = [999.0_f32, 20.0, 50.0, 35.0, 15.0, 45.0];
        let eta = [0.0_f32, 0.1, -0.2, 0.3, -1.0, 0.5];
        let phi = [0.0_f32, 0.5, 1.5, -0.5, 2.0, -1.0];
        let mass = [0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0];

        let view = Particles::new(&offsets, &pt, &eta, &phi, Some(&mass));
        assert_eq!(view.events(), 3);
        assert_eq!(view.len(), 5);
        assert!(!view.is_empty());
        assert_eq!(view.offsets(), &offsets);
        assert_eq!(view.pt().active_values(), &pt[1..]);
        assert_eq!(view.eta().active_values(), &eta[1..]);
        assert_eq!(view.phi().active_values(), &phi[1..]);
        assert_eq!(view.mass().unwrap().active_values(), &mass[1..]);

        // first_momentum / nth_momentum.
        let first = view.first_momentum();
        assert_eq!(first[0], Some(view.momentum(1)));
        assert_eq!(first[1], None);
        assert_eq!(first[2], Some(view.momentum(4)));
        let second = view.nth_momentum(1);
        assert_eq!(second[0], Some(view.momentum(2)));
        assert_eq!(second[1], None);
        assert_eq!(second[2], Some(view.momentum(5)));
        assert_eq!(view.nth_momentum(2)[2], None);

        // filter (mask aligned with active elements).
        let mask = [false, true, true, false, true];
        let filtered = view.filter(&mask);
        assert_eq!(filtered.offsets, [0, 2, 2, 3]);
        assert_eq!(filtered.pt, [50.0_f32, 35.0, 45.0]);
        assert_eq!(filtered.mass, Some(vec![2.0_f32, 3.0, 5.0]));
        assert_eq!(filtered.events(), 3);
        assert_eq!(filtered.len(), 3);
        assert!(!filtered.is_empty());

        // apply(Selection).
        let sel = Selection {
            offsets: vec![0, 2, 2, 3],
            global_indices: vec![2, 3, 5],
        };
        assert_eq!(view.apply(&sel), filtered);

        // filter_events.
        let kept_ev = view.filter_events(&[true, false, true]);
        assert_eq!(kept_ev.offsets, [0, 3, 5]);
        assert_eq!(kept_ev.pt, [20.0_f32, 50.0, 35.0, 15.0, 45.0]);

        // slice_prefix.
        let lead2 = view.slice_prefix(2);
        assert_eq!(lead2.offsets, [0, 2, 2, 4]);
        assert_eq!(lead2.pt, [20.0_f32, 50.0, 15.0, 45.0]);

        // sort_by_pt_desc (including NaN-first stability).
        let sorted = view.sort_by_pt_desc();
        assert_eq!(sorted.offsets, [0, 3, 3, 5]);
        assert_eq!(sorted.pt, [50.0_f32, 35.0, 20.0, 45.0, 15.0]);
        assert_eq!(sorted.mass, Some(vec![2.0_f32, 3.0, 1.0, 5.0, 4.0]));

        let nan_view = Particles::massless(
            &[0, 4],
            &[10.0, f64::NAN, 20.0, 20.0],
            &[0.1, 0.2, 0.3, 0.4],
            &[0.0, 0.0, 0.0, 0.0],
        );
        let nan_sorted = nan_view.sort_by_pt_desc();
        assert!(nan_sorted.pt[0].is_nan());
        assert_eq!(nan_sorted.pt[1], 20.0);
        assert_eq!(nan_sorted.pt[2], 20.0);
        assert_eq!(nan_sorted.eta[1], 0.3); // stable order preserved
        assert_eq!(nan_sorted.eta[2], 0.4);
        assert_eq!(nan_sorted.pt[3], 10.0);

        // concat (massive + massless zero-fills mass; mismatched events returns Err).
        let other =
            Particles::massless(&[0, 1, 2, 2], &[100.0_f32, 80.0], &[0.0, 0.0], &[0.0, 0.0]);
        let merged = view.concat(other).unwrap();
        assert_eq!(merged.offsets, [0, 4, 5, 7]);
        assert_eq!(merged.pt, [20.0_f32, 50.0, 35.0, 100.0, 80.0, 15.0, 45.0]);
        assert_eq!(
            merged.mass,
            Some(vec![1.0_f32, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0])
        );
        let wrong_ev = Particles::massless(&[0, 1], &[1.0_f32], &[0.0], &[0.0]);
        assert_eq!(
            view.concat(wrong_ev),
            Err(LayoutError::EventCountMismatch { left: 3, right: 1 })
        );

        // scale: scales pt & mass, leaves eta & phi unchanged, matches Momentum::scale.
        let factors = [1.1_f64, 0.9, 1.05, 1.2, 0.8];
        let scaled = view.scale(&factors);
        assert_eq!(scaled.offsets, [0, 3, 3, 5]);
        for (i, &c) in factors.iter().enumerate() {
            let expected = view.momentum(1 + i).scale(c);
            let got = scaled.as_view().momentum(i);
            assert!(close(got.e, expected.e));
            assert!(close(got.px, expected.px));
            assert!(close(got.py, expected.py));
            assert!(close(got.pz, expected.pz));
        }

        // View kinematic delegations match free functions.
        assert_eq!(
            view.mass_per_event(),
            mass_per_event(&offsets, &pt, &eta, &phi, Some(&mass))
        );
        assert_eq!(view.ht(), ht(&offsets, &pt));
        assert_eq!(view.mht(), mht(&offsets, &pt, &phi));
        assert_eq!(
            view.pair_masses(),
            pair_masses(&offsets, &pt, &eta, &phi, Some(&mass))
        );
        assert_eq!(
            view.pair_sums(),
            pair_sums(&offsets, &pt, &eta, &phi, Some(&mass))
        );

        let pairs = Pairs {
            offsets: vec![0, 1, 1, 2],
            first: vec![1, 4],
            second: vec![2, 5],
        };
        assert_eq!(
            view.pair_sums_of(&pairs),
            pair_sums_of(&pairs, &pt, &eta, &phi, Some(&mass))
        );
        assert_eq!(
            view.pair_masses_of(&pairs),
            pair_masses_of(&pairs, &pt, &eta, &phi, Some(&mass))
        );
        let triplets = Triplets {
            offsets: vec![0, 1, 1, 1],
            first: vec![1],
            second: vec![2],
            third: vec![3],
        };
        assert_eq!(
            view.triplet_sums_of(&triplets),
            triplet_sums_of(&triplets, &pt, &eta, &phi, Some(&mass))
        );
        assert_eq!(
            view.triplet_masses_of(&triplets),
            triplet_masses_of(&triplets, &pt, &eta, &phi, Some(&mass))
        );

        let empty_owned = OwnedParticles::<f64>::default();
        assert_eq!(empty_owned.events(), 0);
        assert_eq!(empty_owned.len(), 0);
        assert!(empty_owned.is_empty());
        assert!(empty_owned.as_view().is_empty());
    }

    #[test]
    fn large_workload_exercises_rayon_with_zero_ulp_parity() {
        // 15,000 events * 4 particles = 60,000 active particles (> RAYON_PARTICLE_THRESHOLD = 50,000).
        let n_ev = 15_000usize;
        let per_ev = 4usize;
        let total = n_ev * per_ev;
        let mut offsets = Vec::with_capacity(n_ev + 1);
        for ev in 0..=n_ev {
            offsets.push(ev * per_ev);
        }
        let mut pt = Vec::with_capacity(total);
        let mut eta = Vec::with_capacity(total);
        let mut phi = Vec::with_capacity(total);
        let mut mass = Vec::with_capacity(total);
        for i in 0..total {
            let k = i as f64;
            pt.push(15.0 + (k * 7.3) % 120.0);
            eta.push(((k * 0.37) % 4.8) - 2.4);
            phi.push(((k * 1.13) % (2.0 * PI)) - PI);
            mass.push((k * 0.53) % 10.0);
        }

        // mass_per_event vs lazy sequential sum_per_event.
        let m_par = mass_per_event(&offsets, &pt, &eta, &phi, Some(&mass));
        let m_seq: Vec<f64> = sum_per_event(&offsets, &pt, &eta, &phi, Some(&mass))
            .map(Momentum::mass)
            .collect();
        assert_eq!(m_par.len(), m_seq.len());
        for (a, b) in m_par.iter().zip(&m_seq) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // pair_masses & pair_sums vs lazy sequential pair_sum.
        let (p_first, p_second) = crate::lists::pairs(&offsets);
        let pm_fused = pair_masses(&offsets, &pt, &eta, &phi, Some(&mass));
        let ps_fused = pair_sums(&offsets, &pt, &eta, &phi, Some(&mass));
        let pm_precomp = pair_mass(&p_first.values, &p_second, &pt, &eta, &phi, Some(&mass));
        let pm_lazy: Vec<f64> = pair_sum(&p_first.values, &p_second, &pt, &eta, &phi, Some(&mass))
            .map(Momentum::mass)
            .collect();
        assert_eq!(pm_fused.values.len(), pm_lazy.len());
        for i in 0..pm_lazy.len() {
            assert_eq!(pm_fused.values[i].to_bits(), pm_lazy[i].to_bits());
            assert_eq!(pm_precomp[i].to_bits(), pm_lazy[i].to_bits());
            assert_eq!(ps_fused.values[i].mass().to_bits(), pm_lazy[i].to_bits());
        }

        // triplet_masses vs direct reference.
        let tm = triplet_masses(&offsets, &pt, &eta, &phi, Some(&mass));
        assert_eq!(tm.values.len(), n_ev * 4);
        for ev in 0..10 {
            let b = ev * per_ev;
            let p0 = Momentum::from_detector(pt[b], eta[b], phi[b], mass[b]);
            let p1 = Momentum::from_detector(pt[b + 1], eta[b + 1], phi[b + 1], mass[b + 1]);
            let p2 = Momentum::from_detector(pt[b + 2], eta[b + 2], phi[b + 2], mass[b + 2]);
            let expected = Momentum::default().plus(p0).plus(p1).plus(p2).mass();
            assert_eq!(tm.values[ev * 4].to_bits(), expected.to_bits());
        }

        // mht vs sequential sum.
        let mht_out = mht(&offsets, &pt, &phi);
        assert_eq!(mht_out.len(), n_ev);
        for (ev, got) in mht_out.iter().enumerate().take(20) {
            let s = event_transverse_sum(members(&offsets, ev), &pt, &phi);
            assert_eq!(got.px.to_bits(), (0.0 - s.px).to_bits());
            assert_eq!(got.py.to_bits(), (0.0 - s.py).to_bits());
        }

        // Cross-collection fused view on large workload (> RAYON_PARTICLE_THRESHOLD).
        let view = Particles::new(&offsets, &pt, &eta, &phi, Some(&mass));
        let cross_m = view.cross_pair_masses(view);
        let cross_s = view.cross_pair_sums(view);
        assert_eq!(cross_m.values.len(), n_ev * per_ev * per_ev);
        for i in 0..64 {
            assert_eq!(
                cross_s.values[i].mass().to_bits(),
                cross_m.values[i].to_bits()
            );
        }

        // Sparse pair_mass on large array (exercises direct non-precomp path with 0-ULP parity).
        let sparse_first = [0, 10_000, 59_998];
        let sparse_second = [1, 10_001, 59_999];
        let sparse_m = pair_mass(&sparse_first, &sparse_second, &pt, &eta, &phi, Some(&mass));
        let sparse_ref: Vec<f64> =
            pair_sum(&sparse_first, &sparse_second, &pt, &eta, &phi, Some(&mass))
                .map(Momentum::mass)
                .collect();
        for (a, b) in sparse_m.iter().zip(&sparse_ref) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn particles_cross_module_convenience_methods() {
        // Backing arrays with prefix element (offsets[0] == 1) to verify sliced Awkward views.
        let offsets = [1, 5, 5, 7];
        let pt: [f32; 7] = [999.0, 50.0, 40.0, 30.0, 20.0, 60.0, 25.0];
        let eta: [f32; 7] = [9.0, 0.2, -0.5, 1.1, 0.4, -0.8, 0.9];
        let phi: [f32; 7] = [9.0, 0.1, 3.0, -3.0, 0.15, 1.0, -2.1];
        let mass: [f32; 7] = [9.0, 5.0, 4.0, 3.0, 2.0, 6.0, 2.5];

        let jets = Particles::new(&offsets, &pt, &eta, &phi, Some(&mass));

        // 1. directions() zero-copy view into tables::Directions (including overlap removal)
        let lep_off = [0, 1, 1, 2];
        let lep_pt = [35.0_f64, 40.0];
        let lep_eta = [0.22_f64, -0.78];
        let lep_phi = [0.12_f64, 1.01];
        let leps = Particles::massless(&lep_off, &lep_pt, &lep_eta, &lep_phi);

        let dirs = jets.directions();
        assert_eq!(dirs.events(), 3);
        assert_eq!(dirs.len(), 6);
        assert_eq!(dirs.offsets(), &offsets);
        // Jet 0 in ev 0 (eta=0.2, phi=0.1) is within dR 0.4 of lep (0.22, 0.12),
        // jet 3 in ev 0 (eta=0.4, phi=0.15) is at dR ~0.18 < 0.4,
        // jet 0 in ev 2 (eta=-0.8, phi=1.0) is within dR 0.4 of lep (-0.78, 1.01).
        let clean = dirs.none_within_dr(leps.directions(), 0.4);
        assert_eq!(clean.offsets, [0, 4, 4, 6]);
        assert_eq!(clean.values, [false, true, true, false, false, true]);

        // 2. pairs() feeds straight into pair_masses_of() and matches fused pair_masses()
        let p = jets.pairs();
        assert_eq!(p.offsets, [0, 6, 6, 7]);
        assert_eq!(p.first[0], 1);
        assert_eq!(p.second[0], 2);
        let pm_via_pairs = jets.pair_masses_of(&p);
        let pm_fused = jets.pair_masses();
        assert_eq!(pm_via_pairs.offsets, pm_fused.offsets);
        for (a, b) in pm_via_pairs.values.iter().zip(&pm_fused.values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 3. triplets() feeds straight into triplet_masses_of() and matches triplet_masses()
        let t = jets.triplets();
        assert_eq!(t.offsets, [0, 4, 4, 4]);
        let tm_via_triplets = jets.triplet_masses_of(&t);
        let tm_fused = triplet_masses(&offsets, &pt, &eta, &phi, Some(&mass));
        assert_eq!(tm_via_triplets.offsets, tm_fused.offsets);
        for (a, b) in tm_via_triplets.values.iter().zip(&tm_fused.values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 4. cartesian() supports mixed Float types (f32 jets x f64 leps)
        let cart = jets.cartesian(leps);
        assert_eq!(cart.offsets, [0, 4, 4, 6]);
        assert_eq!(cart.left, [1, 2, 3, 4, 5, 6]);
        assert_eq!(cart.right, [0, 0, 0, 0, 1, 1]);

        // 5. delta_phi_to_event() supports mixed Float types (f32 jets vs f64 MET_phi)
        let met_phi = [-3.0_f64, 0.0, 1.0];
        let dphi = jets.delta_phi_to_event(&met_phi);
        assert_eq!(dphi.offsets, [0, 4, 4, 6]);
        assert_eq!(dphi.values.len(), 6);
        // ev 0, jet 2 has phi = -3.0_f32 vs met_phi = -3.0_f64 -> 0.0
        assert_eq!(dphi.values[2], 0.0);
        // ev 0, jet 1 has phi = 3.0_f32 vs met_phi = -3.0_f64 -> wraps across +-pi
        assert_eq!(
            dphi.values[1].to_bits(),
            angles::delta_phi(3.0_f32 as f64, -3.0_f64).to_bits()
        );
        // ev 2, jet 0 has phi = 1.0_f32 vs met_phi = 1.0_f64 -> 0.0
        assert_eq!(dphi.values[4], 0.0);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn vector_types_implement_serde() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
        assert_serde::<Momentum>();
        assert_serde::<Transverse>();
        assert_serde::<OwnedParticles<f64>>();
        assert_serde::<OwnedParticles<f32>>();
    }
}
