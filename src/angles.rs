//! Angular separations between two directions, as a detector measures them.
//!
//! All angular arithmetic is evaluated in 64-bit floating point (`f64`), widening
//! `f32` NanoAOD slices losslessly in registers via [`Float`].

use std::f64::consts::{PI, TAU};

use crate::{events, members, normalize_offsets, validate_offsets, Float, Jagged};

/// Chunk size for branch-free auto-vectorized slice kernels.
const SIMD_CHUNK: usize = 256;

/// Cold fallback for azimuth differences outside `[-TAU, 2 * TAU)` (or `NaN` / `±inf`).
#[cold]
#[inline(never)]
fn delta_phi_slow(x: f64) -> f64 {
    x.rem_euclid(TAU) - PI
}

/// Branchless check that `x` lies in `[-TAU, 2 * TAU)` (using bitwise `&` so chunked
/// range-check loops auto-vectorize without short-circuit branches).
#[inline(always)]
#[allow(clippy::manual_range_contains)]
fn in_fast_range(x: f64) -> bool {
    (x >= -TAU) & (x < 2.0 * TAU)
}

/// Branchless wrap for `x = a - b + PI` already verified to lie in `[-TAU, 2 * TAU)`.
///
/// Bit-for-bit identical to `x.rem_euclid(TAU) - PI`:
/// - For `x in [-TAU, 0.0)`: `x % TAU == x` (or `-0.0` at `-TAU`), so `rem_euclid` adds
///   `TAU` (at `-TAU`, both `-0.0 - PI` and `(+0.0) - PI` produce identical `-PI`).
/// - For `x in [0.0, TAU)`: `x % TAU == x`, unchanged.
/// - For `x in [TAU, 2 * TAU)`: by Sterbenz's lemma `x - TAU` is exact and equals `x % TAU`.
#[inline(always)]
fn delta_phi_in_range(x: f64) -> f64 {
    let adj = if x < 0.0 {
        TAU
    } else if x >= TAU {
        -TAU
    } else {
        0.0
    };
    (x + adj) - PI
}

/// The difference in azimuth `a - b`, wrapped into `[-pi, pi]`: the remainder is exact, but
/// adding a whole turn to a tiny negative one rounds to the turn itself, which gives `+pi`.
///
/// Returns `NaN` when either input is `NaN` or infinite. Uses a branchless fast path for
/// `a - b + pi in [-2*pi, 4*pi)` (covering all `a, b in [-pi, pi]`) with a cold
/// `rem_euclid` fallback outside that range, producing results bit-for-bit identical (`0 ULP`)
/// to `(a - b + PI).rem_euclid(TAU) - PI` for every IEEE-754 `f64` input.
///
/// Reproduces coffea's `a.delta_phi(b)` and vector's `a.deltaphi(b)`, which evaluate
/// `(a - b + pi) % (2 pi) - pi` with Python's Euclidean remainder.
/// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.PolarTwoVector.html>
#[inline]
pub fn delta_phi(a: f64, b: f64) -> f64 {
    let x = a - b + PI;
    if (-TAU..2.0 * TAU).contains(&x) {
        delta_phi_in_range(x)
    } else {
        delta_phi_slow(x)
    }
}

/// The signed pseudorapidity difference `eta_a - eta_b`.
///
/// Reproduces vector's `a.deltaeta(b)` and coffea's `a.eta - b.eta`.
/// <https://vector.readthedocs.io/en/latest/api/vector.html>
#[inline]
pub fn delta_eta(eta_a: f64, eta_b: f64) -> f64 {
    eta_a - eta_b
}

/// The squared separation in the eta-phi plane: `(delta eta)^2 + (delta phi)^2`.
///
/// Reproduces coffea's `a.delta_r2(b)` and vector's `a.deltaR2(b)`.
/// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.LorentzVector.html>
#[inline]
pub fn delta_r2(eta_a: f64, phi_a: f64, eta_b: f64, phi_b: f64) -> f64 {
    let deta = eta_a - eta_b;
    let dphi = delta_phi(phi_a, phi_b);
    deta * deta + dphi * dphi
}

/// The separation in the eta-phi plane: the square root of `(delta eta)^2 + (delta phi)^2`.
///
/// Unlike `numpy.hypot(inf, nan) == +inf`, propagates `NaN` from either coordinate because
/// the squared sum is evaluated before `sqrt`.
///
/// Reproduces coffea's `a.delta_r(b)` and vector's `a.deltaR(b)`, the square root of
/// `delta_r2`.
/// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.LorentzVector.html>
#[inline]
pub fn delta_r(eta_a: f64, phi_a: f64, eta_b: f64, phi_b: f64) -> f64 {
    delta_r2(eta_a, phi_a, eta_b, phi_b).sqrt()
}

/// The squared boost-invariant separation in the rapidity-azimuth plane:
/// `(rapidity_a - rapidity_b)^2 + (delta phi)^2`.
///
/// Reproduces vector's rapidity-azimuth squared distance (`(a.rapidity - b.rapidity)^2 + a.deltaphi(b)^2`).
#[inline]
pub fn delta_rapidity_phi2(rapidity_a: f64, phi_a: f64, rapidity_b: f64, phi_b: f64) -> f64 {
    let dy = rapidity_a - rapidity_b;
    let dphi = delta_phi(phi_a, phi_b);
    dy * dy + dphi * dphi
}

/// The boost-invariant separation in the rapidity-azimuth plane:
/// the square root of `(rapidity_a - rapidity_b)^2 + (delta phi)^2`.
///
/// Reproduces FastJet's rapidity-azimuth distance and vector's rapidity-based `deltaR`.
#[inline]
pub fn delta_rapidity_phi(rapidity_a: f64, phi_a: f64, rapidity_b: f64, phi_b: f64) -> f64 {
    delta_rapidity_phi2(rapidity_a, phi_a, rapidity_b, phi_b).sqrt()
}

/// Elementwise [`delta_phi`] over equal-length slices `a` and `b`, widening `f32` inputs
/// losslessly to `f64` in registers.
///
/// Evaluates 256-element chunks with a range check so chunks whose values fall inside the
/// standard `[-2*pi, 4*pi)` shifted domain run a branchless auto-vectorized loop, yielding
/// results bit-for-bit identical (`0 ULP`) to scalar [`delta_phi`].
///
/// Reproduces elementwise `a.delta_phi(b)` in coffea and `a.deltaphi(b)` in vector, with
/// 64-bit intermediate precision even for `f32` NanoAOD slices.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
pub fn delta_phi_slice<F: Float>(a: &[F], b: &[F]) -> Vec<f64> {
    assert_eq!(
        a.len(),
        b.len(),
        "delta_phi_slice: length mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    let mut out = vec![0.0; a.len()];
    for ((ca, cb), co) in a
        .chunks(SIMD_CHUNK)
        .zip(b.chunks(SIMD_CHUNK))
        .zip(out.chunks_mut(SIMD_CHUNK))
    {
        let mut all_in_range = true;
        for (&va, &vb) in ca.iter().zip(cb.iter()) {
            let x = va.to_f64() - vb.to_f64() + PI;
            all_in_range &= in_fast_range(x);
        }
        if all_in_range {
            for ((&va, &vb), o) in ca.iter().zip(cb.iter()).zip(co.iter_mut()) {
                let x = va.to_f64() - vb.to_f64() + PI;
                *o = delta_phi_in_range(x);
            }
        } else {
            for ((&va, &vb), o) in ca.iter().zip(cb.iter()).zip(co.iter_mut()) {
                *o = delta_phi(va.to_f64(), vb.to_f64());
            }
        }
    }
    out
}

/// Elementwise [`delta_r`] over four equal-length slices, widening `f32` inputs losslessly
/// to `f64` in registers.
///
/// Uses 256-element chunked range checking for branchless SIMD auto-vectorization and is
/// bit-for-bit identical (`0 ULP`) to scalar [`delta_r`].
///
/// Reproduces elementwise `a.delta_r(b)` in coffea and `a.deltaR(b)` in vector.
///
/// # Panics
///
/// Panics if the four slices do not all have the same length.
pub fn delta_r_slice<F: Float>(eta_a: &[F], phi_a: &[F], eta_b: &[F], phi_b: &[F]) -> Vec<f64> {
    let n = eta_a.len();
    assert!(
        phi_a.len() == n && eta_b.len() == n && phi_b.len() == n,
        "delta_r_slice: slice length mismatch ({}, {}, {}, {})",
        eta_a.len(),
        phi_a.len(),
        eta_b.len(),
        phi_b.len()
    );
    let mut out = vec![0.0; n];
    for ((((cea, cpa), ceb), cpb), co) in eta_a
        .chunks(SIMD_CHUNK)
        .zip(phi_a.chunks(SIMD_CHUNK))
        .zip(eta_b.chunks(SIMD_CHUNK))
        .zip(phi_b.chunks(SIMD_CHUNK))
        .zip(out.chunks_mut(SIMD_CHUNK))
    {
        let mut all_in_range = true;
        for (&pa, &pb) in cpa.iter().zip(cpb.iter()) {
            let x = pa.to_f64() - pb.to_f64() + PI;
            all_in_range &= in_fast_range(x);
        }
        if all_in_range {
            for ((((ea, pa), eb), pb), o) in cea
                .iter()
                .zip(cpa.iter())
                .zip(ceb.iter())
                .zip(cpb.iter())
                .zip(co.iter_mut())
            {
                let de = ea.to_f64() - eb.to_f64();
                let x = pa.to_f64() - pb.to_f64() + PI;
                let dp = delta_phi_in_range(x);
                *o = (de * de + dp * dp).sqrt();
            }
        } else {
            for ((((ea, pa), eb), pb), o) in cea
                .iter()
                .zip(cpa.iter())
                .zip(ceb.iter())
                .zip(cpb.iter())
                .zip(co.iter_mut())
            {
                *o = delta_r(ea.to_f64(), pa.to_f64(), eb.to_f64(), pb.to_f64());
            }
        }
    }
    out
}

/// Elementwise [`delta_r2`] over four equal-length slices, widening `f32` inputs losslessly
/// to `f64` in registers.
///
/// Uses 256-element chunked range checking for branchless SIMD auto-vectorization and is
/// bit-for-bit identical (`0 ULP`) to scalar [`delta_r2`].
///
/// Reproduces elementwise `a.delta_r2(b)` in coffea and `a.deltaR2(b)` in vector.
///
/// # Panics
///
/// Panics if the four slices do not all have the same length.
pub fn delta_r2_slice<F: Float>(eta_a: &[F], phi_a: &[F], eta_b: &[F], phi_b: &[F]) -> Vec<f64> {
    let n = eta_a.len();
    assert!(
        phi_a.len() == n && eta_b.len() == n && phi_b.len() == n,
        "delta_r2_slice: slice length mismatch ({}, {}, {}, {})",
        eta_a.len(),
        phi_a.len(),
        eta_b.len(),
        phi_b.len()
    );
    let mut out = vec![0.0; n];
    for ((((cea, cpa), ceb), cpb), co) in eta_a
        .chunks(SIMD_CHUNK)
        .zip(phi_a.chunks(SIMD_CHUNK))
        .zip(eta_b.chunks(SIMD_CHUNK))
        .zip(phi_b.chunks(SIMD_CHUNK))
        .zip(out.chunks_mut(SIMD_CHUNK))
    {
        let mut all_in_range = true;
        for (&pa, &pb) in cpa.iter().zip(cpb.iter()) {
            let x = pa.to_f64() - pb.to_f64() + PI;
            all_in_range &= in_fast_range(x);
        }
        if all_in_range {
            for ((((ea, pa), eb), pb), o) in cea
                .iter()
                .zip(cpa.iter())
                .zip(ceb.iter())
                .zip(cpb.iter())
                .zip(co.iter_mut())
            {
                let de = ea.to_f64() - eb.to_f64();
                let x = pa.to_f64() - pb.to_f64() + PI;
                let dp = delta_phi_in_range(x);
                *o = de * de + dp * dp;
            }
        } else {
            for ((((ea, pa), eb), pb), o) in cea
                .iter()
                .zip(cpa.iter())
                .zip(ceb.iter())
                .zip(cpb.iter())
                .zip(co.iter_mut())
            {
                *o = delta_r2(ea.to_f64(), pa.to_f64(), eb.to_f64(), pb.to_f64());
            }
        }
    }
    out
}

/// Elementwise [`delta_eta`] (`eta_a - eta_b`) over equal-length slices, widening `f32`
/// inputs losslessly to `f64` in registers.
///
/// Reproduces elementwise `a.deltaeta(b)` in vector and `a.eta - b.eta` in coffea.
///
/// # Panics
///
/// Panics if `eta_a.len() != eta_b.len()`.
pub fn delta_eta_slice<F: Float>(eta_a: &[F], eta_b: &[F]) -> Vec<f64> {
    assert_eq!(
        eta_a.len(),
        eta_b.len(),
        "delta_eta_slice: length mismatch ({} vs {})",
        eta_a.len(),
        eta_b.len()
    );
    eta_a
        .iter()
        .zip(eta_b.iter())
        .map(|(&a, &b)| a.to_f64() - b.to_f64())
        .collect()
}

/// Internal helper supporting mixed `Float` types between jagged objects and event scalars
/// (used by [`crate::tables::Directions::delta_phi_to_event`]).
pub(crate) fn delta_phi_to_event_mixed<F: Float, G: Float>(
    offsets: &[usize],
    obj_phi: &[F],
    event_phi: &[G],
) -> Jagged<f64> {
    let n_events = events(offsets);
    assert_eq!(
        n_events,
        event_phi.len(),
        "delta_phi_to_event: event count mismatch ({} vs {})",
        n_events,
        event_phi.len()
    );
    if offsets.is_empty() {
        return Jagged::default();
    }
    validate_offsets(offsets, obj_phi.len())
        .unwrap_or_else(|err| panic!("delta_phi_to_event: invalid offsets: {err}"));
    let out_offsets = normalize_offsets(offsets);
    let active = *offsets.last().unwrap() - offsets[0];
    let mut values = Vec::with_capacity(active);
    for (event, &ep_raw) in event_phi.iter().enumerate() {
        let ep = ep_raw.to_f64();
        for &op in &obj_phi[members(offsets, event)] {
            values.push(delta_phi(op.to_f64(), ep));
        }
    }
    Jagged {
        offsets: out_offsets,
        values,
    }
}

/// Internal helper supporting mixed `Float` types for jagged-vs-event `delta_r` / `delta_r2`.
pub(crate) fn delta_r_to_event_mixed<F: Float, G: Float>(
    offsets: &[usize],
    obj_eta: &[F],
    obj_phi: &[F],
    event_eta: &[G],
    event_phi: &[G],
    take_sqrt: bool,
) -> Jagged<f64> {
    let fn_name = if take_sqrt {
        "delta_r_to_event"
    } else {
        "delta_r2_to_event"
    };
    assert_eq!(
        obj_eta.len(),
        obj_phi.len(),
        "{fn_name}: object eta/phi length mismatch ({} vs {})",
        obj_eta.len(),
        obj_phi.len()
    );
    assert_eq!(
        event_eta.len(),
        event_phi.len(),
        "{fn_name}: event eta/phi length mismatch ({} vs {})",
        event_eta.len(),
        event_phi.len()
    );
    let n_events = events(offsets);
    assert_eq!(
        n_events,
        event_eta.len(),
        "{fn_name}: event count mismatch ({} vs {})",
        n_events,
        event_eta.len()
    );
    if offsets.is_empty() {
        return Jagged::default();
    }
    validate_offsets(offsets, obj_eta.len())
        .unwrap_or_else(|err| panic!("{fn_name}: invalid offsets: {err}"));
    let out_offsets = normalize_offsets(offsets);
    let active = *offsets.last().unwrap() - offsets[0];
    let mut values = Vec::with_capacity(active);
    if take_sqrt {
        for (event, (&ee_raw, &ep_raw)) in event_eta.iter().zip(event_phi.iter()).enumerate() {
            let ee = ee_raw.to_f64();
            let ep = ep_raw.to_f64();
            let r = members(offsets, event);
            for (&oe, &op) in obj_eta[r.clone()].iter().zip(&obj_phi[r]) {
                values.push(delta_r(oe.to_f64(), op.to_f64(), ee, ep));
            }
        }
    } else {
        for (event, (&ee_raw, &ep_raw)) in event_eta.iter().zip(event_phi.iter()).enumerate() {
            let ee = ee_raw.to_f64();
            let ep = ep_raw.to_f64();
            let r = members(offsets, event);
            for (&oe, &op) in obj_eta[r.clone()].iter().zip(&obj_phi[r]) {
                values.push(delta_r2(oe.to_f64(), op.to_f64(), ee, ep));
            }
        }
    }
    Jagged {
        offsets: out_offsets,
        values,
    }
}

/// Broadcasts a per-event azimuth `event_phi` (such as `MET_phi`) against a jagged object
/// azimuth column `(offsets, obj_phi)`, computing `delta_phi(obj_phi, event_phi)` for every
/// object in each event.
///
/// Supports sliced Awkward arrays where `offsets[0] > 0` and always returns a normalized
/// [`Jagged<f64>`] whose offsets start at `0`.
///
/// Reproduces coffea's `jets.delta_phi(events.MET)`.
///
/// # Panics
///
/// Panics if `events(offsets) != event_phi.len()` or if `offsets` is non-monotonic or exceeds
/// `obj_phi.len()`.
pub fn delta_phi_to_event<F: Float>(
    offsets: &[usize],
    obj_phi: &[F],
    event_phi: &[F],
) -> Jagged<f64> {
    delta_phi_to_event_mixed(offsets, obj_phi, event_phi)
}

/// Broadcasts a per-event direction `(event_eta, event_phi)` against a jagged object
/// direction column `(offsets, obj_eta, obj_phi)`, computing [`delta_r`] for every object
/// in each event.
///
/// Supports sliced Awkward arrays where `offsets[0] > 0` and always returns a normalized
/// [`Jagged<f64>`] whose offsets start at `0`.
///
/// Reproduces coffea's `objs.delta_r(event_vec)`.
///
/// # Panics
///
/// Panics if `obj_eta.len() != obj_phi.len()`, `event_eta.len() != event_phi.len()`,
/// `events(offsets) != event_eta.len()`, or `offsets` is non-monotonic or exceeds
/// `obj_eta.len()`.
pub fn delta_r_to_event<F: Float>(
    offsets: &[usize],
    obj_eta: &[F],
    obj_phi: &[F],
    event_eta: &[F],
    event_phi: &[F],
) -> Jagged<f64> {
    delta_r_to_event_mixed(offsets, obj_eta, obj_phi, event_eta, event_phi, true)
}

/// Broadcasts a per-event direction `(event_eta, event_phi)` against a jagged object
/// direction column `(offsets, obj_eta, obj_phi)`, computing [`delta_r2`] for every object
/// in each event.
///
/// Supports sliced Awkward arrays where `offsets[0] > 0` and always returns a normalized
/// [`Jagged<f64>`] whose offsets start at `0`.
///
/// Reproduces coffea's `objs.delta_r2(event_vec)`.
///
/// # Panics
///
/// Panics if `obj_eta.len() != obj_phi.len()`, `event_eta.len() != event_phi.len()`,
/// `events(offsets) != event_eta.len()`, or `offsets` is non-monotonic or exceeds
/// `obj_eta.len()`.
pub fn delta_r2_to_event<F: Float>(
    offsets: &[usize],
    obj_eta: &[F],
    obj_phi: &[F],
    event_eta: &[F],
    event_phi: &[F],
) -> Jagged<f64> {
    delta_r_to_event_mixed(offsets, obj_eta, obj_phi, event_eta, event_phi, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta_phi_reference(a: f64, b: f64) -> f64 {
        (a - b + PI).rem_euclid(TAU) - PI
    }

    fn same_bits_or_nan(a: f64, b: f64) -> bool {
        (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
    }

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
    fn delta_phi_branchless_matches_reference_zero_ulp() {
        let specials = [
            0.0,
            -0.0,
            PI,
            -PI,
            TAU,
            -TAU,
            2.0 * TAU,
            -2.0 * TAU,
            3.1415926535897936,
            -3.1415926535897936,
            f64::from_bits(PI.to_bits() - 1),
            f64::from_bits(PI.to_bits() + 1),
            f64::from_bits(TAU.to_bits() - 1),
            f64::from_bits(TAU.to_bits() + 1),
            f64::from_bits((2.0 * TAU).to_bits() - 1),
            f64::from_bits((2.0 * TAU).to_bits() + 1),
            1e-16,
            -1e-16,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
            1e6,
            -1e6,
            1e12,
            -1e12,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &a in &specials {
            for &b in &specials {
                let got = delta_phi(a, b);
                let expected = delta_phi_reference(a, b);
                assert!(
                    same_bits_or_nan(got, expected),
                    "special mismatch for ({a:e}, {b:e}): got={got:e} ({:#x}) expected={expected:e} ({:#x})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        }

        // Deterministic xorshift64 over 120,000 random 53-bit f64 pairs across [-pi, pi] and wider.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut next_unit = || (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);

        for i in 0..120_000 {
            let scale = if i < 100_000 { PI } else { 5.0 * TAU };
            let a = (next_unit() * 2.0 - 1.0) * scale;
            let b = (next_unit() * 2.0 - 1.0) * scale;
            let got = delta_phi(a, b);
            let expected = delta_phi_reference(a, b);
            assert!(
                same_bits_or_nan(got, expected),
                "random mismatch #{i} ({a:e}, {b:e}): got={:#x} expected={:#x}",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn delta_r_r2_eta_and_rapidity_phi_scalars() {
        // A 3-4-5 triangle in the plane, with the azimuth gap given across the seam.
        assert!((delta_r(0.0, 0.0, 0.3, 0.4 - TAU) - 0.5).abs() < 1e-12);
        assert!((delta_r2(0.0, 0.0, 0.3, 0.4 - TAU) - 0.25).abs() < 1e-12);
        assert_eq!(delta_r(1.0, 2.0, 1.0, 2.0), 0.0);
        assert_eq!(delta_r2(1.0, 2.0, 1.0, 2.0), 0.0);

        assert_eq!(delta_eta(0.5, 1.5), -1.0);
        assert_eq!(delta_eta(2.0, -1.0), 3.0);

        assert!((delta_rapidity_phi(1.0, 3.0, 1.0 - 0.3, 3.0 - TAU + 0.4) - 0.5).abs() < 1e-12);
        assert!((delta_rapidity_phi2(1.0, 3.0, 1.0 - 0.3, 3.0 - TAU + 0.4) - 0.25).abs() < 1e-12);
        assert!(delta_r(f64::INFINITY, f64::NAN, 0.0, 0.0).is_nan());
    }

    #[test]
    fn slice_kernels_match_scalar_across_chunks_and_f32_widening() {
        // Span > 2 full 256-element SIMD chunks, mixing in-range and out-of-range/NaN chunks.
        let n = 600;
        let mut eta_a = Vec::with_capacity(n);
        let mut phi_a = Vec::with_capacity(n);
        let mut eta_b = Vec::with_capacity(n);
        let mut phi_b = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 * 0.037;
            eta_a.push((t.sin()) * 2.5);
            eta_b.push((t.cos()) * 2.5);
            phi_a.push(((i as f64 * 0.13) % TAU) - PI);
            phi_b.push(((i as f64 * 0.29) % TAU) - PI);
        }
        // Force the second chunk (256..512) onto the slow path via huge values and NaN.
        phi_a[300] = 1e6;
        phi_b[301] = -1e6;
        phi_a[302] = f64::NAN;
        eta_b[303] = f64::NAN;
        phi_a[304] = f64::INFINITY;

        let dp = delta_phi_slice(&phi_a, &phi_b);
        let dr = delta_r_slice(&eta_a, &phi_a, &eta_b, &phi_b);
        let dr2 = delta_r2_slice(&eta_a, &phi_a, &eta_b, &phi_b);
        let de = delta_eta_slice(&eta_a, &eta_b);

        for i in 0..n {
            assert!(same_bits_or_nan(dp[i], delta_phi(phi_a[i], phi_b[i])));
            assert!(same_bits_or_nan(
                dr[i],
                delta_r(eta_a[i], phi_a[i], eta_b[i], phi_b[i])
            ));
            assert!(same_bits_or_nan(
                dr2[i],
                delta_r2(eta_a[i], phi_a[i], eta_b[i], phi_b[i])
            ));
            assert!(same_bits_or_nan(de[i], delta_eta(eta_a[i], eta_b[i])));
        }

        // f32 slice parity against widening f32 -> f64 upfront.
        let ea32: Vec<f32> = eta_a.iter().map(|&x| x as f32).collect();
        let pa32: Vec<f32> = phi_a.iter().map(|&x| x as f32).collect();
        let eb32: Vec<f32> = eta_b.iter().map(|&x| x as f32).collect();
        let pb32: Vec<f32> = phi_b.iter().map(|&x| x as f32).collect();
        let ea64: Vec<f64> = ea32.iter().map(|&x| x as f64).collect();
        let pa64: Vec<f64> = pa32.iter().map(|&x| x as f64).collect();
        let eb64: Vec<f64> = eb32.iter().map(|&x| x as f64).collect();
        let pb64: Vec<f64> = pb32.iter().map(|&x| x as f64).collect();

        let dp32 = delta_phi_slice(&pa32, &pb32);
        let dp64 = delta_phi_slice(&pa64, &pb64);
        let dr32 = delta_r_slice(&ea32, &pa32, &eb32, &pb32);
        let dr64 = delta_r_slice(&ea64, &pa64, &eb64, &pb64);
        let dr2_32 = delta_r2_slice(&ea32, &pa32, &eb32, &pb32);
        let dr2_64 = delta_r2_slice(&ea64, &pa64, &eb64, &pb64);
        let de32 = delta_eta_slice(&ea32, &eb32);
        let de64 = delta_eta_slice(&ea64, &eb64);
        for i in 0..n {
            assert!(same_bits_or_nan(dp32[i], dp64[i]));
            assert!(same_bits_or_nan(dr32[i], dr64[i]));
            assert!(same_bits_or_nan(dr2_32[i], dr2_64[i]));
            assert!(same_bits_or_nan(de32[i], de64[i]));
        }
    }

    #[test]
    fn to_event_broadcast_handles_empty_f32_and_nonzero_base_offsets() {
        // Empty offsets and zero-event offsets.
        assert_eq!(delta_phi_to_event::<f64>(&[], &[], &[]), Jagged::default());
        assert_eq!(
            delta_r_to_event::<f64>(&[0], &[], &[], &[], &[]),
            Jagged::default()
        );
        assert_eq!(
            delta_r2_to_event::<f64>(&[0], &[], &[], &[], &[]),
            Jagged::default()
        );

        // Backing array has 2 prefix elements and 1 trailing element outside sliced offsets [2, 4, 4, 5].
        let offsets = [2, 4, 4, 5];
        let obj_eta: [f32; 6] = [9.0, 9.0, 0.0, 0.3, -1.0, 9.0];
        let obj_phi: [f32; 6] = [9.0, 9.0, 3.1, 0.0, 0.5, 9.0];
        let event_eta: [f32; 3] = [0.0, 0.0, -1.0];
        let event_phi: [f32; 3] = [-3.1, 1.0, 0.5];

        let dphi = delta_phi_to_event(&offsets, &obj_phi, &event_phi);
        assert_eq!(dphi.offsets, [0, 2, 2, 3]);
        assert_eq!(dphi.values.len(), 3);
        assert!(same_bits_or_nan(
            dphi.values[0],
            delta_phi(3.1_f32 as f64, -3.1_f32 as f64)
        ));
        assert!(same_bits_or_nan(
            dphi.values[1],
            delta_phi(0.0, -3.1_f32 as f64)
        ));
        assert_eq!(dphi.values[2], 0.0);

        let dr = delta_r_to_event(&offsets, &obj_eta, &obj_phi, &event_eta, &event_phi);
        let dr2 = delta_r2_to_event(&offsets, &obj_eta, &obj_phi, &event_eta, &event_phi);
        assert_eq!(dr.offsets, [0, 2, 2, 3]);
        assert_eq!(dr2.offsets, [0, 2, 2, 3]);
        for i in 0..3 {
            assert!(same_bits_or_nan(dr.values[i], dr2.values[i].sqrt()));
        }
        assert_eq!(dr.values[2], 0.0);
        assert_eq!(dr2.values[2], 0.0);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn delta_phi_slice_panics_on_length_mismatch() {
        let _ = delta_phi_slice(&[0.0, 1.0], &[0.0]);
    }

    #[test]
    #[should_panic(expected = "event count mismatch")]
    fn delta_phi_to_event_panics_on_event_mismatch() {
        let _ = delta_phi_to_event(&[0, 1, 2], &[0.0, 1.0], &[0.0]);
    }
}
