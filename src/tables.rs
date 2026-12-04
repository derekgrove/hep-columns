//! Each member of one list against every member of another list of the same event: the
//! nearest, the farthest, overlap-removal predicates, self-matching, injective 1-to-1
//! matching, and the zero-copy [`Directions`] view.
//!
//! No `O(|A| * |B|)` distance matrix is ever materialized: every kernel streams candidates
//! event-by-event in registers or tiny per-event scratch buffers, widening `f32` NanoAOD
//! slices to `f64` losslessly in registers.

use crate::angles::{delta_phi, delta_phi_to_event_mixed, delta_r, delta_r_to_event_mixed};
use crate::lists::compare;
use crate::{events, members, normalize_offsets, validate_offsets, Float, Jagged, LayoutError};

/// A matched member of the target list and its angular separation `ΔR`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Match {
    /// Zero-based position of the matched member within its event's target list.
    pub index: usize,
    /// Angular separation `sqrt((delta eta)^2 + (delta phi)^2)` to the matched member.
    pub delta_r: f64,
}

/// Estimated pair-work threshold above which optional `rayon` event-chunked parallelism kicks in.
#[cfg(feature = "rayon")]
const PARALLEL_PAIR_THRESHOLD: usize = 500_000;

/// Returns the number of active elements covered by `offsets` (`last - first`, or `0` if empty).
#[inline]
fn active_len(offsets: &[usize]) -> usize {
    match (offsets.first(), offsets.last()) {
        (Some(&first), Some(&last)) => last.saturating_sub(first),
        _ => 0,
    }
}

/// Validates event counts, slice lengths, and non-empty offsets for two jagged direction lists.
fn validate_pair_inputs<FA: Float, FB: Float>(
    fn_name: &str,
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
) {
    assert_eq!(
        a_eta.len(),
        a_phi.len(),
        "{fn_name}: list A eta/phi length mismatch ({} vs {})",
        a_eta.len(),
        a_phi.len()
    );
    assert_eq!(
        b_eta.len(),
        b_phi.len(),
        "{fn_name}: list B eta/phi length mismatch ({} vs {})",
        b_eta.len(),
        b_phi.len()
    );
    assert_eq!(
        events(a_offsets),
        events(b_offsets),
        "{fn_name}: event count mismatch ({} vs {})",
        events(a_offsets),
        events(b_offsets)
    );
    if !a_offsets.is_empty() {
        validate_offsets(a_offsets, a_eta.len())
            .unwrap_or_else(|err| panic!("{fn_name}: invalid list A offsets: {err}"));
    }
    if !b_offsets.is_empty() {
        validate_offsets(b_offsets, b_eta.len())
            .unwrap_or_else(|err| panic!("{fn_name}: invalid list B offsets: {err}"));
    }
}

/// Validates slice lengths and non-empty offsets for a single jagged direction list.
fn validate_single_inputs<F: Float>(fn_name: &str, offsets: &[usize], eta: &[F], phi: &[F]) {
    assert_eq!(
        eta.len(),
        phi.len(),
        "{fn_name}: eta/phi length mismatch ({} vs {})",
        eta.len(),
        phi.len()
    );
    if !offsets.is_empty() {
        validate_offsets(offsets, eta.len())
            .unwrap_or_else(|err| panic!("{fn_name}: invalid offsets: {err}"));
    }
}

/// Estimates total pair evaluations across all events, exiting early once the parallel
/// threshold is reached.
#[cfg(feature = "rayon")]
fn should_parallelize_pairs(a_offsets: &[usize], b_offsets: &[usize]) -> bool {
    let n_ev = events(a_offsets);
    if n_ev <= 1 {
        return false;
    }
    let mut total = 0usize;
    for ev in 0..n_ev {
        let na = a_offsets[ev + 1] - a_offsets[ev];
        let nb = b_offsets[ev + 1] - b_offsets[ev];
        total = total.saturating_add(na.saturating_mul(nb));
        if total >= PARALLEL_PAIR_THRESHOLD {
            return true;
        }
    }
    false
}

/// Executes `chunk_fn` over coarse contiguous event chunks via `rayon` and stitches the
/// flat per-element outputs in exact event order (`0 ULP` identical to 1-thread execution).
#[cfg(feature = "rayon")]
fn run_event_chunks<T, F>(a_offsets: &[usize], b_offsets: &[usize], chunk_fn: F) -> Vec<T>
where
    T: Copy + Send,
    F: Fn(&[usize], &[usize]) -> Vec<T> + Sync,
{
    use rayon::prelude::*;

    let n_ev = events(a_offsets);
    let chunk_ev = (n_ev / 64).max(64);
    let n_chunks = n_ev.div_ceil(chunk_ev);
    let chunks: Vec<Vec<T>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let first_ev = c * chunk_ev;
            let end_ev = (first_ev + chunk_ev).min(n_ev);
            chunk_fn(&a_offsets[first_ev..=end_ev], &b_offsets[first_ev..=end_ev])
        })
        .collect();
    let mut out = Vec::with_capacity(active_len(a_offsets));
    for chunk in chunks {
        out.extend_from_slice(&chunk);
    }
    out
}

/// Zero-`sqrt` boundary-exact predicate for `dr2.sqrt() <= max_dr`.
///
/// Outside a narrow `±4 ULP` guard band around `max_dr * max_dr`, monotonicity of IEEE-754
/// `sqrt` settles `dr <= max_dr` with a single `f64` comparison and zero `sqrt` calls; inside
/// the guard band it evaluates `dr2.sqrt() <= max_dr` so the decision matches [`delta_r`]
/// bit-for-bit (`0 ULP`).
#[derive(Clone, Copy)]
enum WithinThreshold {
    Never,
    Zero,
    AllNonNan,
    AllFinite,
    Tiny(f64),
    Normal { max_dr: f64, t2_lo: f64, t2_hi: f64 },
}

impl WithinThreshold {
    #[inline]
    fn new(max_dr: f64) -> Self {
        if max_dr.is_nan() || max_dr < 0.0 {
            Self::Never
        } else if max_dr == 0.0 {
            Self::Zero
        } else if max_dr.is_infinite() {
            Self::AllNonNan
        } else {
            let t2 = max_dr * max_dr;
            if t2.is_infinite() {
                Self::AllFinite
            } else if t2 < 1e-300 {
                Self::Tiny(max_dr)
            } else {
                let bits = t2.to_bits();
                let t2_lo = f64::from_bits(bits.saturating_sub(4));
                let t2_hi = f64::from_bits(bits.saturating_add(4).min(f64::INFINITY.to_bits()));
                Self::Normal {
                    max_dr,
                    t2_lo,
                    t2_hi,
                }
            }
        }
    }

    #[inline(always)]
    fn matches(self, dr2: f64) -> bool {
        match self {
            Self::Never => false,
            Self::Zero => dr2 == 0.0,
            Self::AllNonNan => !dr2.is_nan(),
            Self::AllFinite => dr2 < f64::INFINITY,
            Self::Tiny(max_dr) => dr2 == 0.0 || dr2.sqrt() <= max_dr,
            Self::Normal {
                max_dr,
                t2_lo,
                t2_hi,
            } => dr2 < t2_hi && (dr2 <= t2_lo || dr2.sqrt() <= max_dr),
        }
    }
}

/// Serial 0-ULP bit-exact ranked-distance scan supporting mixed `Float` inputs.
#[allow(clippy::too_many_arguments)]
fn ranked_serial<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    rank: usize,
    farthest: bool,
) -> Vec<Option<Match>> {
    let n_ev = events(a_offsets);
    let mut out = Vec::with_capacity(active_len(a_offsets));

    if rank == 0 {
        if !farthest {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len == 0 {
                    out.resize(out.len() + a_range.len(), None);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(None);
                        continue;
                    }
                    let mut best_idx = usize::MAX;
                    let mut best_dr2 = f64::INFINITY;
                    let mut best_dr = f64::NAN;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if dr2 < best_dr2 {
                            if best_idx == usize::MAX {
                                best_dr2 = dr2;
                                best_idx = j;
                            } else {
                                if best_dr.is_nan() {
                                    best_dr = best_dr2.sqrt();
                                }
                                let dr = dr2.sqrt();
                                if dr < best_dr {
                                    best_dr = dr;
                                    best_dr2 = dr2;
                                    best_idx = j;
                                }
                            }
                        } else if best_idx == usize::MAX && !dr2.is_nan() {
                            best_dr2 = dr2;
                            best_dr = dr2.sqrt();
                            best_idx = j;
                        }
                    }
                    if best_idx == usize::MAX {
                        out.push(None);
                    } else {
                        let dr = if best_dr.is_nan() {
                            best_dr2.sqrt()
                        } else {
                            best_dr
                        };
                        out.push(Some(Match {
                            index: best_idx,
                            delta_r: dr,
                        }));
                    }
                }
            }
        } else {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len == 0 {
                    out.resize(out.len() + a_range.len(), None);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(None);
                        continue;
                    }
                    let mut best_idx = usize::MAX;
                    let mut best_dr2 = -1.0_f64;
                    let mut best_dr = f64::NAN;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if dr2 > best_dr2 {
                            if best_idx == usize::MAX {
                                best_dr2 = dr2;
                                best_idx = j;
                            } else {
                                if best_dr.is_nan() {
                                    best_dr = best_dr2.sqrt();
                                }
                                let dr = dr2.sqrt();
                                if dr > best_dr {
                                    best_dr = dr;
                                    best_dr2 = dr2;
                                    best_idx = j;
                                }
                            }
                        }
                    }
                    if best_idx == usize::MAX {
                        out.push(None);
                    } else {
                        let dr = if best_dr.is_nan() {
                            best_dr2.sqrt()
                        } else {
                            best_dr
                        };
                        out.push(Some(Match {
                            index: best_idx,
                            delta_r: dr,
                        }));
                    }
                }
            }
        }
        return out;
    }

    if rank == 1 {
        if !farthest {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len <= 1 {
                    out.resize(out.len() + a_range.len(), None);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(None);
                        continue;
                    }
                    let mut b0_idx = usize::MAX;
                    let mut b0_dr2 = f64::INFINITY;
                    let mut b0_dr = f64::NAN;
                    let mut b1_idx = usize::MAX;
                    let mut b1_dr2 = f64::INFINITY;
                    let mut b1_dr = f64::NAN;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if dr2 < b1_dr2 {
                            if b0_idx == usize::MAX {
                                b0_idx = j;
                                b0_dr2 = dr2;
                            } else if b1_idx == usize::MAX {
                                if dr2 < b0_dr2 {
                                    if b0_dr.is_nan() {
                                        b0_dr = b0_dr2.sqrt();
                                    }
                                    let dr = dr2.sqrt();
                                    if dr < b0_dr {
                                        b1_idx = b0_idx;
                                        b1_dr2 = b0_dr2;
                                        b1_dr = b0_dr;
                                        b0_idx = j;
                                        b0_dr2 = dr2;
                                        b0_dr = dr;
                                    } else {
                                        b1_idx = j;
                                        b1_dr2 = dr2;
                                        b1_dr = dr;
                                    }
                                } else {
                                    b1_idx = j;
                                    b1_dr2 = dr2;
                                }
                            } else {
                                if b1_dr.is_nan() {
                                    b1_dr = b1_dr2.sqrt();
                                }
                                let dr = dr2.sqrt();
                                if dr < b1_dr {
                                    if b0_dr.is_nan() {
                                        b0_dr = b0_dr2.sqrt();
                                    }
                                    if dr < b0_dr {
                                        b1_idx = b0_idx;
                                        b1_dr2 = b0_dr2;
                                        b1_dr = b0_dr;
                                        b0_idx = j;
                                        b0_dr2 = dr2;
                                        b0_dr = dr;
                                    } else {
                                        b1_idx = j;
                                        b1_dr2 = dr2;
                                        b1_dr = dr;
                                    }
                                }
                            }
                        } else if b1_idx == usize::MAX && !dr2.is_nan() {
                            if b0_idx == usize::MAX {
                                b0_idx = j;
                                b0_dr2 = dr2;
                                b0_dr = dr2.sqrt();
                            } else {
                                b1_idx = j;
                                b1_dr2 = dr2;
                                b1_dr = dr2.sqrt();
                            }
                        }
                    }
                    if b1_idx == usize::MAX {
                        out.push(None);
                    } else {
                        let dr = if b1_dr.is_nan() { b1_dr2.sqrt() } else { b1_dr };
                        out.push(Some(Match {
                            index: b1_idx,
                            delta_r: dr,
                        }));
                    }
                }
            }
        } else {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len <= 1 {
                    out.resize(out.len() + a_range.len(), None);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(None);
                        continue;
                    }
                    let mut b0_idx = usize::MAX;
                    let mut b0_dr2 = -1.0_f64;
                    let mut b0_dr = f64::NAN;
                    let mut b1_idx = usize::MAX;
                    let mut b1_dr2 = -1.0_f64;
                    let mut b1_dr = f64::NAN;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if dr2 > b1_dr2 {
                            if b0_idx == usize::MAX {
                                b0_idx = j;
                                b0_dr2 = dr2;
                            } else if b1_idx == usize::MAX {
                                if dr2 > b0_dr2 {
                                    if b0_dr.is_nan() {
                                        b0_dr = b0_dr2.sqrt();
                                    }
                                    let dr = dr2.sqrt();
                                    if dr > b0_dr {
                                        b1_idx = b0_idx;
                                        b1_dr2 = b0_dr2;
                                        b1_dr = b0_dr;
                                        b0_idx = j;
                                        b0_dr2 = dr2;
                                        b0_dr = dr;
                                    } else {
                                        b1_idx = j;
                                        b1_dr2 = dr2;
                                        b1_dr = dr;
                                    }
                                } else {
                                    b1_idx = j;
                                    b1_dr2 = dr2;
                                }
                            } else {
                                if b1_dr.is_nan() {
                                    b1_dr = b1_dr2.sqrt();
                                }
                                let dr = dr2.sqrt();
                                if dr > b1_dr {
                                    if b0_dr.is_nan() {
                                        b0_dr = b0_dr2.sqrt();
                                    }
                                    if dr > b0_dr {
                                        b1_idx = b0_idx;
                                        b1_dr2 = b0_dr2;
                                        b1_dr = b0_dr;
                                        b0_idx = j;
                                        b0_dr2 = dr2;
                                        b0_dr = dr;
                                    } else {
                                        b1_idx = j;
                                        b1_dr2 = dr2;
                                        b1_dr = dr;
                                    }
                                }
                            }
                        }
                    }
                    if b1_idx == usize::MAX {
                        out.push(None);
                    } else {
                        let dr = if b1_dr.is_nan() { b1_dr2.sqrt() } else { b1_dr };
                        out.push(Some(Match {
                            index: b1_idx,
                            delta_r: dr,
                        }));
                    }
                }
            }
        }
        return out;
    }

    // General rank >= 2: reuse one scratch buffer across all events with exact stable sort.
    let mut distances: Vec<(usize, f64)> = Vec::new();
    for ev in 0..n_ev {
        let a_range = members(a_offsets, ev);
        let b_range = members(b_offsets, ev);
        let b_len = b_range.len();
        if b_len <= rank {
            out.resize(out.len() + a_range.len(), None);
            continue;
        }
        let be = &b_eta[b_range.clone()];
        let bp = &b_phi[b_range];
        for a in a_range {
            let ae = a_eta[a].to_f64();
            let ap = a_phi[a].to_f64();
            if ae.is_nan() || !ap.is_finite() {
                out.push(None);
                continue;
            }
            distances.clear();
            for j in 0..b_len {
                let d = delta_r(ae, ap, be[j].to_f64(), bp[j].to_f64());
                if !d.is_nan() {
                    distances.push((j, d));
                }
            }
            distances.sort_by(|x, y| compare(x.1, y.1, farthest));
            out.push(
                distances
                    .get(rank)
                    .map(|&(index, delta_r)| Match { index, delta_r }),
            );
        }
    }
    out
}

/// Dispatches `ranked_serial` with optional thresholded `rayon` parallelism.
#[allow(clippy::too_many_arguments)]
fn ranked_values_mixed<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    rank: usize,
    farthest: bool,
) -> Vec<Option<Match>> {
    #[cfg(feature = "rayon")]
    if should_parallelize_pairs(a_offsets, b_offsets) {
        return run_event_chunks(a_offsets, b_offsets, |a_sub, b_sub| {
            ranked_serial(a_sub, a_eta, a_phi, b_sub, b_eta, b_phi, rank, farthest)
        });
    }
    ranked_serial(
        a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, rank, farthest,
    )
}

/// Internal helper for `ranked` supporting mixed `Float` inputs.
#[allow(clippy::too_many_arguments)]
fn ranked_mixed<FA: Float, FB: Float>(
    fn_name: &str,
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    rank: usize,
    farthest: bool,
) -> Jagged<Option<Match>> {
    validate_pair_inputs(fn_name, a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi);
    Jagged {
        offsets: normalize_offsets(a_offsets),
        values: ranked_values_mixed(
            a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, rank, farthest,
        ),
    }
}

/// For each member of list A, the `rank`-th nearest member of list B in the same event
/// (`rank == 0` is nearest, `1` is second nearest, …), returned as a normalized
/// [`Jagged<Option<Match>>`].
///
/// Widens `f32` NanoAOD slices to `f64` in registers, skips `NaN` distances, breaks ties in
/// favor of smaller event-local index in B, and handles sliced Awkward arrays
/// (`a_offsets[0] > 0`) cleanly. Uses branchless [`delta_phi`], register-only scans with lazy
/// tie-safe `sqrt` for `rank == 0` and `rank == 1` (`0 ULP` identical even on 1-ULP `sqrt`
/// ties), and optional thresholded `rayon` event-chunked parallelism (`0 ULP` identical to
/// single-threaded execution).
///
/// Reproduces coffea's `a.nearest(b, return_metric=True)` (for `rank == 0`) and
/// `ak.argsort(a.metric_table(b))[:, :, rank]` for higher ranks (except `NaN` distances are
/// skipped rather than sorted first).
/// <https://coffea-hep.readthedocs.io/en/latest/api/coffea.nanoevents.methods.vector.LorentzVector.html>
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn ranked_nearest<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
    rank: usize,
) -> Jagged<Option<Match>> {
    ranked_mixed(
        "ranked_nearest",
        a_offsets,
        a_eta,
        a_phi,
        b_offsets,
        b_eta,
        b_phi,
        rank,
        false,
    )
}

/// For each member of list A, the `rank`-th farthest member of list B in the same event
/// (`rank == 0` is farthest, `1` is second farthest, …), returned as a normalized
/// [`Jagged<Option<Match>>`].
///
/// Widens `f32` NanoAOD slices to `f64` in registers, skips `NaN` distances, breaks ties in
/// favor of smaller event-local index in B, and handles sliced Awkward arrays
/// (`a_offsets[0] > 0`) cleanly. Uses branchless [`delta_phi`], register-only scans with lazy
/// tie-safe `sqrt` for `rank == 0` and `rank == 1` (`0 ULP` identical even on 1-ULP `sqrt`
/// ties), and optional thresholded `rayon` event-chunked parallelism (`0 ULP` identical to
/// single-threaded execution).
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn ranked_farthest<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
    rank: usize,
) -> Jagged<Option<Match>> {
    ranked_mixed(
        "ranked_farthest",
        a_offsets,
        a_eta,
        a_phi,
        b_offsets,
        b_eta,
        b_phi,
        rank,
        true,
    )
}

/// For each member of list A, the nearest member of list B in the same event, returned as a
/// normalized [`Jagged<Option<Match>>`].
///
/// Ties keep the smaller event-local index in B; `NaN` distances are skipped. Reproduces
/// coffea's `a.nearest(b, return_metric=True)` without failing when the first member of B is
/// `NaN`.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
pub fn nearest<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
) -> Jagged<Option<Match>> {
    ranked_mixed(
        "nearest", a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, 0, false,
    )
}

/// Internal helper for `nearest_within` supporting mixed `Float` inputs.
#[allow(clippy::too_many_arguments)]
fn nearest_within_mixed<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    max_dr: f64,
) -> Jagged<Option<Match>> {
    validate_pair_inputs(
        "nearest_within",
        a_offsets,
        a_eta,
        a_phi,
        b_offsets,
        b_eta,
        b_phi,
    );
    let out_offsets = normalize_offsets(a_offsets);
    if max_dr.is_nan() || max_dr < 0.0 {
        return Jagged {
            offsets: out_offsets,
            values: vec![None; active_len(a_offsets)],
        };
    }
    let values = ranked_values_mixed(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, 0, false)
        .into_iter()
        .map(|opt| opt.filter(|m| m.delta_r <= max_dr))
        .collect();
    Jagged {
        offsets: out_offsets,
        values,
    }
}

/// For each member of list A, the nearest member of list B in the same event whose angular
/// separation satisfies `delta_r <= max_dr` (inclusive), or `None` if no member of B is
/// within `max_dr`.
///
/// Unlike coffea's `a.nearest(b, threshold=max_dr, return_metric=True)` — which masks the
/// matched object to `None` while leaving the returned metric unmasked — exceeding `max_dr`
/// produces `None` for the entire [`Option<Match>`]. Returns all `None` when `max_dr < 0.0`
/// or `max_dr.is_nan()`.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn nearest_within<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
    max_dr: f64,
) -> Jagged<Option<Match>> {
    nearest_within_mixed(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, max_dr)
}

/// For each member of list A, the farthest member of list B in the same event, returned as a
/// normalized [`Jagged<Option<Match>>`].
///
/// Ties keep the smaller event-local index in B; `NaN` distances are skipped.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
pub fn farthest<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
) -> Jagged<Option<Match>> {
    ranked_mixed(
        "farthest", a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, 0, true,
    )
}

/// Serial early-exit zero-`sqrt` predicate for `any_within_dr` / `none_within_dr`.
#[allow(clippy::too_many_arguments)]
fn any_within_dr_serial<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    threshold: WithinThreshold,
    invert: bool,
) -> Vec<bool> {
    let n_ev = events(a_offsets);
    let active = active_len(a_offsets);
    if matches!(threshold, WithinThreshold::Never) {
        return vec![invert; active];
    }
    let mut out = Vec::with_capacity(active);
    match threshold {
        WithinThreshold::Normal {
            max_dr,
            t2_lo,
            t2_hi,
        } => {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len == 0 {
                    out.resize(out.len() + a_range.len(), invert);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(invert);
                        continue;
                    }
                    let mut found = false;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if dr2 < t2_hi && (dr2 <= t2_lo || dr2.sqrt() <= max_dr) {
                            found = true;
                            break;
                        }
                    }
                    out.push(found ^ invert);
                }
            }
        }
        other => {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len == 0 {
                    out.resize(out.len() + a_range.len(), invert);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(invert);
                        continue;
                    }
                    let mut found = false;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if other.matches(dr2) {
                            found = true;
                            break;
                        }
                    }
                    out.push(found ^ invert);
                }
            }
        }
    }
    out
}

/// Internal dispatcher for `any_within_dr` / `none_within_dr` supporting mixed `Float` inputs.
#[allow(clippy::too_many_arguments)]
fn any_within_dr_mixed<FA: Float, FB: Float>(
    fn_name: &str,
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    max_dr: f64,
    invert: bool,
) -> Jagged<bool> {
    validate_pair_inputs(fn_name, a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi);
    let threshold = WithinThreshold::new(max_dr);
    let out_offsets = normalize_offsets(a_offsets);
    if matches!(threshold, WithinThreshold::Never) {
        return Jagged {
            offsets: out_offsets,
            values: vec![invert; active_len(a_offsets)],
        };
    }
    #[cfg(feature = "rayon")]
    let values = if should_parallelize_pairs(a_offsets, b_offsets) {
        run_event_chunks(a_offsets, b_offsets, |a_sub, b_sub| {
            any_within_dr_serial(a_sub, a_eta, a_phi, b_sub, b_eta, b_phi, threshold, invert)
        })
    } else {
        any_within_dr_serial(
            a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, threshold, invert,
        )
    };
    #[cfg(not(feature = "rayon"))]
    let values = any_within_dr_serial(
        a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, threshold, invert,
    );
    Jagged {
        offsets: out_offsets,
        values,
    }
}

/// Early-exit zero-`sqrt` overlap-removal mask: for each member of list A, returns `true` iff
/// **no** member of list B in the same event has a non-`NaN` separation `delta_r <= max_dr`.
///
/// Returns `true` when list B is empty, when `max_dr < 0.0` or `max_dr.is_nan()`, or when a
/// member of A has `NaN` `eta`/`phi` (exact negation of [`any_within_dr`]). Exits the inner
/// scan on the first overlapping member of B without evaluating `sqrt` (except within a
/// `±4 ULP` boundary guard band around `max_dr^2`).
///
/// Reproduces coffea's overlap-removal idiom `ak.all(jets.metric_table(leptons) > max_dr, axis=2)`
/// without allocating the `O(|A| * |B|)` metric table.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn none_within_dr<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
    max_dr: f64,
) -> Jagged<bool> {
    any_within_dr_mixed(
        "none_within_dr",
        a_offsets,
        a_eta,
        a_phi,
        b_offsets,
        b_eta,
        b_phi,
        max_dr,
        true,
    )
}

/// Early-exit zero-`sqrt` proximity predicate: for each member of list A, returns `true` iff
/// **at least one** member of list B in the same event has a non-`NaN` separation
/// `delta_r <= max_dr`.
///
/// Returns `false` when list B is empty, when `max_dr < 0.0` or `max_dr.is_nan()`, or when a
/// member of A has `NaN` `eta`/`phi`. Reproduces
/// `ak.any(a.metric_table(b) <= max_dr, axis=2)` without allocating the metric table.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn any_within_dr<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
    max_dr: f64,
) -> Jagged<bool> {
    any_within_dr_mixed(
        "any_within_dr",
        a_offsets,
        a_eta,
        a_phi,
        b_offsets,
        b_eta,
        b_phi,
        max_dr,
        false,
    )
}

/// Serial zero-`sqrt` count of B members within `max_dr` for each member of A.
#[allow(clippy::too_many_arguments)]
fn count_within_dr_serial<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    threshold: WithinThreshold,
) -> Vec<usize> {
    let n_ev = events(a_offsets);
    let active = active_len(a_offsets);
    if matches!(threshold, WithinThreshold::Never) {
        return vec![0; active];
    }
    let mut out = Vec::with_capacity(active);
    match threshold {
        WithinThreshold::Normal {
            max_dr,
            t2_lo,
            t2_hi,
        } => {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len == 0 {
                    out.resize(out.len() + a_range.len(), 0);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(0);
                        continue;
                    }
                    let mut count = 0usize;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if dr2 < t2_hi && (dr2 <= t2_lo || dr2.sqrt() <= max_dr) {
                            count += 1;
                        }
                    }
                    out.push(count);
                }
            }
        }
        other => {
            for ev in 0..n_ev {
                let a_range = members(a_offsets, ev);
                let b_range = members(b_offsets, ev);
                let b_len = b_range.len();
                if b_len == 0 {
                    out.resize(out.len() + a_range.len(), 0);
                    continue;
                }
                let be = &b_eta[b_range.clone()];
                let bp = &b_phi[b_range];
                for a in a_range {
                    let ae = a_eta[a].to_f64();
                    let ap = a_phi[a].to_f64();
                    if ae.is_nan() || !ap.is_finite() {
                        out.push(0);
                        continue;
                    }
                    let mut count = 0usize;
                    for j in 0..b_len {
                        let de = ae - be[j].to_f64();
                        let dp = delta_phi(ap, bp[j].to_f64());
                        let dr2 = de * de + dp * dp;
                        if other.matches(dr2) {
                            count += 1;
                        }
                    }
                    out.push(count);
                }
            }
        }
    }
    out
}

/// Internal dispatcher for `count_within_dr` supporting mixed `Float` inputs.
#[allow(clippy::too_many_arguments)]
fn count_within_dr_mixed<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    max_dr: f64,
) -> Jagged<usize> {
    validate_pair_inputs(
        "count_within_dr",
        a_offsets,
        a_eta,
        a_phi,
        b_offsets,
        b_eta,
        b_phi,
    );
    let threshold = WithinThreshold::new(max_dr);
    let out_offsets = normalize_offsets(a_offsets);
    if matches!(threshold, WithinThreshold::Never) {
        return Jagged {
            offsets: out_offsets,
            values: vec![0; active_len(a_offsets)],
        };
    }
    #[cfg(feature = "rayon")]
    let values = if should_parallelize_pairs(a_offsets, b_offsets) {
        run_event_chunks(a_offsets, b_offsets, |a_sub, b_sub| {
            count_within_dr_serial(a_sub, a_eta, a_phi, b_sub, b_eta, b_phi, threshold)
        })
    } else {
        count_within_dr_serial(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, threshold)
    };
    #[cfg(not(feature = "rayon"))]
    let values =
        count_within_dr_serial(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, threshold);
    Jagged {
        offsets: out_offsets,
        values,
    }
}

/// For each member of list A, counts how many members of list B in the same event have a
/// non-`NaN` angular separation `delta_r <= max_dr`.
///
/// Returns `0` when list B is empty, when `max_dr < 0.0` or `max_dr.is_nan()`, or when a
/// member of A has `NaN` `eta`/`phi`. Reproduces
/// `ak.sum(a.metric_table(b) <= max_dr, axis=2)` without allocating the metric table.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn count_within_dr<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
    max_dr: f64,
) -> Jagged<usize> {
    count_within_dr_mixed(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, max_dr)
}

/// Serial single-`sqrt` minimum `ΔR` scan.
fn min_dr_serial<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
) -> Vec<Option<f64>> {
    let n_ev = events(a_offsets);
    let mut out = Vec::with_capacity(active_len(a_offsets));
    for ev in 0..n_ev {
        let a_range = members(a_offsets, ev);
        let b_range = members(b_offsets, ev);
        let b_len = b_range.len();
        if b_len == 0 {
            out.resize(out.len() + a_range.len(), None);
            continue;
        }
        let be = &b_eta[b_range.clone()];
        let bp = &b_phi[b_range];
        for a in a_range {
            let ae = a_eta[a].to_f64();
            let ap = a_phi[a].to_f64();
            if ae.is_nan() || !ap.is_finite() {
                out.push(None);
                continue;
            }
            let mut found = false;
            let mut best_dr2 = f64::INFINITY;
            for j in 0..b_len {
                let de = ae - be[j].to_f64();
                let dp = delta_phi(ap, bp[j].to_f64());
                let dr2 = de * de + dp * dp;
                if dr2 < best_dr2 || (!found && !dr2.is_nan()) {
                    best_dr2 = dr2;
                    found = true;
                }
            }
            out.push(if found { Some(best_dr2.sqrt()) } else { None });
        }
    }
    out
}

/// Internal dispatcher for `min_dr` supporting mixed `Float` inputs.
fn min_dr_mixed<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
) -> Jagged<Option<f64>> {
    validate_pair_inputs("min_dr", a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi);
    #[cfg(feature = "rayon")]
    let values = if should_parallelize_pairs(a_offsets, b_offsets) {
        run_event_chunks(a_offsets, b_offsets, |a_sub, b_sub| {
            min_dr_serial(a_sub, a_eta, a_phi, b_sub, b_eta, b_phi)
        })
    } else {
        min_dr_serial(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi)
    };
    #[cfg(not(feature = "rayon"))]
    let values = min_dr_serial(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi);
    Jagged {
        offsets: normalize_offsets(a_offsets),
        values,
    }
}

/// For each member of list A, the minimum non-`NaN` angular separation `ΔR` to any member
/// of list B in the same event, or `None` when list B has no non-`NaN` distance to it.
///
/// Tracks `ΔR^2` in a single register and evaluates `sqrt` at most once per member of A;
/// guaranteed bit-for-bit identical (`0 ULP`) to `nearest(...).map(|m| m.map(|x| x.delta_r))`
/// by monotonicity of IEEE-754 `sqrt`.
///
/// Reproduces `ak.min(a.metric_table(b), axis=2)` without leaking `+inf` on all-`NaN` inputs
/// or allocating the metric table.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
pub fn min_dr<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
) -> Jagged<Option<f64>> {
    min_dr_mixed(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi)
}

/// Serial register-only self-matching scan excluding `i == j` with lazy tie-safe `sqrt`.
fn nearest_self_serial<F: Float>(offsets: &[usize], eta: &[F], phi: &[F]) -> Vec<Option<Match>> {
    let n_ev = events(offsets);
    let mut out = Vec::with_capacity(active_len(offsets));
    for ev in 0..n_ev {
        let range = members(offsets, ev);
        let len = range.len();
        if len <= 1 {
            out.resize(out.len() + len, None);
            continue;
        }
        let es = &eta[range.clone()];
        let ps = &phi[range];
        for i in 0..len {
            let ae = es[i].to_f64();
            let ap = ps[i].to_f64();
            if ae.is_nan() || !ap.is_finite() {
                out.push(None);
                continue;
            }
            let mut best_idx = usize::MAX;
            let mut best_dr2 = f64::INFINITY;
            let mut best_dr = f64::NAN;
            for j in 0..len {
                if j == i {
                    continue;
                }
                let de = ae - es[j].to_f64();
                let dp = delta_phi(ap, ps[j].to_f64());
                let dr2 = de * de + dp * dp;
                if dr2 < best_dr2 {
                    if best_idx == usize::MAX {
                        best_dr2 = dr2;
                        best_idx = j;
                    } else {
                        if best_dr.is_nan() {
                            best_dr = best_dr2.sqrt();
                        }
                        let dr = dr2.sqrt();
                        if dr < best_dr {
                            best_dr = dr;
                            best_dr2 = dr2;
                            best_idx = j;
                        }
                    }
                } else if best_idx == usize::MAX && !dr2.is_nan() {
                    best_dr2 = dr2;
                    best_dr = dr2.sqrt();
                    best_idx = j;
                }
            }
            if best_idx == usize::MAX {
                out.push(None);
            } else {
                let dr = if best_dr.is_nan() {
                    best_dr2.sqrt()
                } else {
                    best_dr
                };
                out.push(Some(Match {
                    index: best_idx,
                    delta_r: dr,
                }));
            }
        }
    }
    out
}

/// For each member `i` of an event's list, finds the nearest *other* member `j != i` in the
/// same event, returned as a normalized [`Jagged<Option<Match>>`].
///
/// Events with fewer than 2 members produce `None` for every entry; ties break toward smaller
/// event-local index `j`; `NaN` distances are skipped. Unlike running [`ranked_nearest`] with
/// `rank == 1` against self (which breaks down whenever two distinct objects have identical
/// `(eta, phi)` at `ΔR == 0`), `nearest_self` strictly excludes `i == j`.
///
/// # Panics
///
/// Panics if `eta.len() != phi.len()` or if `offsets` is non-monotonic or out of bounds.
pub fn nearest_self<F: Float>(offsets: &[usize], eta: &[F], phi: &[F]) -> Jagged<Option<Match>> {
    validate_single_inputs("nearest_self", offsets, eta, phi);
    #[cfg(feature = "rayon")]
    let values = if should_parallelize_pairs(offsets, offsets) {
        run_event_chunks(offsets, offsets, |sub, _| {
            nearest_self_serial(sub, eta, phi)
        })
    } else {
        nearest_self_serial(offsets, eta, phi)
    };
    #[cfg(not(feature = "rayon"))]
    let values = nearest_self_serial(offsets, eta, phi);
    Jagged {
        offsets: normalize_offsets(offsets),
        values,
    }
}

/// Serial greedy 1-to-1 closest-pair matcher within `max_dr`.
#[allow(clippy::too_many_arguments)]
fn match_unique_serial<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    threshold: WithinThreshold,
) -> Vec<Option<Match>> {
    let n_ev = events(a_offsets);
    let active = active_len(a_offsets);
    if matches!(threshold, WithinThreshold::Never) {
        return vec![None; active];
    }
    let mut out = vec![None; active];
    let base_a = a_offsets.first().copied().unwrap_or(0);
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    let mut used_a: Vec<bool> = Vec::new();
    let mut used_b: Vec<bool> = Vec::new();

    for ev in 0..n_ev {
        let a_range = members(a_offsets, ev);
        let b_range = members(b_offsets, ev);
        let na = a_range.len();
        let nb = b_range.len();
        if na == 0 || nb == 0 {
            continue;
        }
        let ae_slice = &a_eta[a_range.clone()];
        let ap_slice = &a_phi[a_range.clone()];
        let be_slice = &b_eta[b_range.clone()];
        let bp_slice = &b_phi[b_range];

        candidates.clear();
        for ai in 0..na {
            let ae = ae_slice[ai].to_f64();
            let ap = ap_slice[ai].to_f64();
            if ae.is_nan() || !ap.is_finite() {
                continue;
            }
            for bi in 0..nb {
                let de = ae - be_slice[bi].to_f64();
                let dp = delta_phi(ap, bp_slice[bi].to_f64());
                let dr2 = de * de + dp * dp;
                if threshold.matches(dr2) {
                    candidates.push((dr2.sqrt(), ai, bi));
                }
            }
        }

        if candidates.is_empty() {
            continue;
        }

        candidates.sort_by(|x, y| {
            x.0.total_cmp(&y.0)
                .then_with(|| x.1.cmp(&y.1))
                .then_with(|| x.2.cmp(&y.2))
        });

        used_a.clear();
        used_a.resize(na, false);
        used_b.clear();
        used_b.resize(nb, false);

        let out_start = a_range.start - base_a;
        let limit = na.min(nb);
        let mut matched = 0usize;
        for &(dr, ai, bi) in &candidates {
            if !used_a[ai] && !used_b[bi] {
                used_a[ai] = true;
                used_b[bi] = true;
                out[out_start + ai] = Some(Match {
                    index: bi,
                    delta_r: dr,
                });
                matched += 1;
                if matched == limit {
                    break;
                }
            }
        }
    }
    out
}

/// Internal dispatcher for `match_unique` supporting mixed `Float` inputs.
#[allow(clippy::too_many_arguments)]
fn match_unique_mixed<FA: Float, FB: Float>(
    a_offsets: &[usize],
    a_eta: &[FA],
    a_phi: &[FA],
    b_offsets: &[usize],
    b_eta: &[FB],
    b_phi: &[FB],
    max_dr: f64,
) -> Jagged<Option<Match>> {
    validate_pair_inputs(
        "match_unique",
        a_offsets,
        a_eta,
        a_phi,
        b_offsets,
        b_eta,
        b_phi,
    );
    let threshold = WithinThreshold::new(max_dr);
    let out_offsets = normalize_offsets(a_offsets);
    if matches!(threshold, WithinThreshold::Never) {
        return Jagged {
            offsets: out_offsets,
            values: vec![None; active_len(a_offsets)],
        };
    }
    #[cfg(feature = "rayon")]
    let values = if should_parallelize_pairs(a_offsets, b_offsets) {
        run_event_chunks(a_offsets, b_offsets, |a_sub, b_sub| {
            match_unique_serial(a_sub, a_eta, a_phi, b_sub, b_eta, b_phi, threshold)
        })
    } else {
        match_unique_serial(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, threshold)
    };
    #[cfg(not(feature = "rayon"))]
    let values = match_unique_serial(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, threshold);
    Jagged {
        offsets: out_offsets,
        values,
    }
}

/// Injective (1-to-1) greedy closest-pair matching between lists A and B within
/// `delta_r <= max_dr` (inclusive), returned as a normalized [`Jagged<Option<Match>>`]
/// aligned to list A.
///
/// Within each event, all valid non-`NaN` candidate pairs `(a_local, b_local)` with
/// `delta_r <= max_dr` are ordered by `(delta_r, a_local, b_local)` so ties break
/// deterministically by smaller `(a_local, b_local)`, and pairs are assigned greedily so
/// each member of A and each member of B is matched at most once. Returns all `None` when
/// `max_dr < 0.0` or `max_dr.is_nan()`.
///
/// Useful for recoil/gen-matching (e.g. reco jets to `GenJet` or `TrigObj` trigger matching)
/// where two objects in A must not share the same object in B.
///
/// # Panics
///
/// Panics if `events(a_offsets) != events(b_offsets)`, if `eta`/`phi` lengths disagree, or
/// if offsets are non-monotonic or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn match_unique<F: Float>(
    a_offsets: &[usize],
    a_eta: &[F],
    a_phi: &[F],
    b_offsets: &[usize],
    b_eta: &[F],
    b_phi: &[F],
    max_dr: f64,
) -> Jagged<Option<Match>> {
    match_unique_mixed(a_offsets, a_eta, a_phi, b_offsets, b_eta, b_phi, max_dr)
}

/// Zero-copy validated borrowed view over a jagged `(offsets, eta, phi)` collection of
/// detector directions.
///
/// Supports both `f64` and `f32` NanoAOD branches directly via [`Float`] and supports sliced
/// Awkward `ListOffsetArray`s where `offsets[0] > 0`. Every method delegates directly to the
/// plain-slice primitives in [`crate::angles`] and [`crate::tables`] with zero hidden
/// allocations.
#[derive(Debug)]
pub struct Directions<'a, F = f64> {
    offsets: &'a [usize],
    eta: &'a [F],
    phi: &'a [F],
}

impl<F> Clone for Directions<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Copy for Directions<'_, F> {}

impl<F: PartialEq> PartialEq for Directions<'_, F> {
    fn eq(&self, other: &Self) -> bool {
        if self.events() != other.events() {
            return false;
        }
        (0..self.events()).all(|ev| {
            let r1 = members(self.offsets, ev);
            let r2 = members(other.offsets, ev);
            self.eta[r1.clone()] == other.eta[r2.clone()] && self.phi[r1] == other.phi[r2]
        })
    }
}

impl<F: Eq> Eq for Directions<'_, F> {}

impl<'a, F> Directions<'a, F> {
    /// Validates `eta.len() == phi.len()` and `offsets` against `eta.len()`, constructing a
    /// zero-copy [`Directions`] view.
    pub fn try_new(offsets: &'a [usize], eta: &'a [F], phi: &'a [F]) -> Result<Self, LayoutError> {
        if eta.len() != phi.len() {
            return Err(LayoutError::ColumnLengthMismatch {
                expected: eta.len(),
                actual: phi.len(),
            });
        }
        validate_offsets(offsets, eta.len())?;
        Ok(Self { offsets, eta, phi })
    }

    /// Constructs a validated [`Directions`] view, panicking with a [`LayoutError`] message
    /// if invalid.
    pub fn new(offsets: &'a [usize], eta: &'a [F], phi: &'a [F]) -> Self {
        Self::try_new(offsets, eta, phi)
            .unwrap_or_else(|err| panic!("invalid Directions layout: {err}"))
    }

    /// Number of events covered by this view.
    #[inline]
    pub fn events(self) -> usize {
        events(self.offsets)
    }

    /// Total number of active directions across all events (`offsets.last() - offsets[0]`).
    #[inline]
    pub fn len(self) -> usize {
        *self.offsets.last().unwrap() - self.offsets[0]
    }

    /// Returns `true` if there are no active directions across any event.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns the underlying event `offsets` slice.
    #[inline]
    pub fn offsets(self) -> &'a [usize] {
        self.offsets
    }

    /// Returns the full backing `eta` slice indexed by [`Self::offsets`].
    #[inline]
    pub fn eta(self) -> &'a [F] {
        self.eta
    }

    /// Returns the full backing `phi` slice indexed by [`Self::offsets`].
    #[inline]
    pub fn phi(self) -> &'a [F] {
        self.phi
    }
}

impl<F: Float> Directions<'_, F> {
    /// Broadcasts per-event azimuth `event_phi` against every object in each event
    /// ([`crate::angles::delta_phi_to_event`]).
    pub fn delta_phi_to_event<G: Float>(self, event_phi: &[G]) -> Jagged<f64> {
        delta_phi_to_event_mixed(self.offsets, self.phi, event_phi)
    }

    /// Broadcasts per-event `(event_eta, event_phi)` against every object in each event
    /// ([`crate::angles::delta_r_to_event`]).
    pub fn delta_r_to_event<G: Float>(self, event_eta: &[G], event_phi: &[G]) -> Jagged<f64> {
        delta_r_to_event_mixed(self.offsets, self.eta, self.phi, event_eta, event_phi, true)
    }

    /// Finds the nearest member of `other` in each event ([`nearest`]).
    pub fn nearest<G: Float>(self, other: Directions<'_, G>) -> Jagged<Option<Match>> {
        ranked_mixed(
            "Directions::nearest",
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            0,
            false,
        )
    }

    /// Finds the nearest member of `other` within `delta_r <= max_dr` ([`nearest_within`]).
    pub fn nearest_within<G: Float>(
        self,
        other: Directions<'_, G>,
        max_dr: f64,
    ) -> Jagged<Option<Match>> {
        nearest_within_mixed(
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            max_dr,
        )
    }

    /// Finds the farthest member of `other` in each event ([`farthest`]).
    pub fn farthest<G: Float>(self, other: Directions<'_, G>) -> Jagged<Option<Match>> {
        ranked_mixed(
            "Directions::farthest",
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            0,
            true,
        )
    }

    /// Finds the `rank`-th nearest member of `other` in each event ([`ranked_nearest`]).
    pub fn ranked_nearest<G: Float>(
        self,
        other: Directions<'_, G>,
        rank: usize,
    ) -> Jagged<Option<Match>> {
        ranked_mixed(
            "Directions::ranked_nearest",
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            rank,
            false,
        )
    }

    /// Finds the `rank`-th farthest member of `other` in each event ([`ranked_farthest`]).
    pub fn ranked_farthest<G: Float>(
        self,
        other: Directions<'_, G>,
        rank: usize,
    ) -> Jagged<Option<Match>> {
        ranked_mixed(
            "Directions::ranked_farthest",
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            rank,
            true,
        )
    }

    /// Returns `true` for each member having no member of `other` within `max_dr`
    /// ([`none_within_dr`]).
    pub fn none_within_dr<G: Float>(self, other: Directions<'_, G>, max_dr: f64) -> Jagged<bool> {
        any_within_dr_mixed(
            "Directions::none_within_dr",
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            max_dr,
            true,
        )
    }

    /// Returns `true` for each member having at least one member of `other` within `max_dr`
    /// ([`any_within_dr`]).
    pub fn any_within_dr<G: Float>(self, other: Directions<'_, G>, max_dr: f64) -> Jagged<bool> {
        any_within_dr_mixed(
            "Directions::any_within_dr",
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            max_dr,
            false,
        )
    }

    /// Counts members of `other` within `max_dr` for each member ([`count_within_dr`]).
    pub fn count_within_dr<G: Float>(self, other: Directions<'_, G>, max_dr: f64) -> Jagged<usize> {
        count_within_dr_mixed(
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            max_dr,
        )
    }

    /// Computes the minimum `ΔR` to any member of `other` in each event ([`min_dr`]).
    pub fn min_dr<G: Float>(self, other: Directions<'_, G>) -> Jagged<Option<f64>> {
        min_dr_mixed(
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
        )
    }

    /// Finds the nearest *other* member `j != i` within the same collection ([`nearest_self`]).
    pub fn nearest_self(self) -> Jagged<Option<Match>> {
        nearest_self(self.offsets, self.eta, self.phi)
    }

    /// Computes 1-to-1 greedy closest-pair matching against `other` within `max_dr`
    /// ([`match_unique`]).
    pub fn match_unique<G: Float>(
        self,
        other: Directions<'_, G>,
        max_dr: f64,
    ) -> Jagged<Option<Match>> {
        match_unique_mixed(
            self.offsets,
            self.eta,
            self.phi,
            other.offsets,
            other.eta,
            other.phi,
            max_dr,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact naive sort reference for verifying 0-ULP bit-identity across all ranks.
    #[allow(clippy::too_many_arguments)]
    fn ranked_reference(
        a_offsets: &[usize],
        a_eta: &[f64],
        a_phi: &[f64],
        b_offsets: &[usize],
        b_eta: &[f64],
        b_phi: &[f64],
        rank: usize,
        farthest: bool,
    ) -> Vec<Option<Match>> {
        let mut out = Vec::with_capacity(active_len(a_offsets));
        let mut distances: Vec<(usize, f64)> = Vec::new();
        for event in 0..events(a_offsets) {
            let others = members(b_offsets, event);
            for a in members(a_offsets, event) {
                distances.clear();
                for b in others.clone() {
                    let d = delta_r(a_eta[a], a_phi[a], b_eta[b], b_phi[b]);
                    if !d.is_nan() {
                        distances.push((b - others.start, d));
                    }
                }
                distances.sort_by(|x, y| compare(x.1, y.1, farthest));
                out.push(
                    distances
                        .get(rank)
                        .map(|&(index, delta_r)| Match { index, delta_r }),
                );
            }
        }
        out
    }

    fn same_match_opt(a: Option<Match>, b: Option<Match>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(ma), Some(mb)) => {
                ma.index == mb.index && ma.delta_r.to_bits() == mb.delta_r.to_bits()
            }
            _ => false,
        }
    }

    #[test]
    fn nearest_second_nearest_and_farthest_are_found_for_each_member() {
        // One event: two jets at eta 0 and 1; three muons at eta 0.1, 0.5 and 5.
        let (a_offsets, a_eta, a_phi) = ([0, 2], [0.0, 1.0], [0.0, 0.0]);
        let (b_offsets, b_eta, b_phi) = ([0, 3], [0.1, 0.5, 5.0], [0.0, 0.0, 0.0]);
        let run_near =
            |rank| ranked_nearest(&a_offsets, &a_eta, &a_phi, &b_offsets, &b_eta, &b_phi, rank);
        let run_far =
            |rank| ranked_farthest(&a_offsets, &a_eta, &a_phi, &b_offsets, &b_eta, &b_phi, rank);
        let at = |found: Jagged<Option<Match>>| {
            assert_eq!(found.offsets, [0, 2]);
            found
                .values
                .into_iter()
                .map(|f| f.map(|m| m.index))
                .collect::<Vec<_>>()
        };
        assert_eq!(at(run_near(0)), [Some(0), Some(1)]);
        assert_eq!(at(run_near(1)), [Some(1), Some(0)]);
        assert_eq!(at(run_near(2)), [Some(2), Some(2)]);
        assert_eq!(at(run_far(0)), [Some(2), Some(2)]);
        assert_eq!(at(run_far(1)), [Some(1), Some(0)]);
        assert_eq!(at(run_far(2)), [Some(0), Some(1)]);
        assert_eq!(at(run_near(3)), [None, None]);
        assert_eq!(at(run_far(3)), [None, None]);
        let found = run_near(0);
        assert!((found.values[0].unwrap().delta_r - 0.1).abs() < 1e-12);
    }

    #[test]
    fn a_member_with_no_direction_is_passed_over() {
        let run = |rank| {
            ranked_nearest(
                &[0, 1],
                &[0.0],
                &[0.0],
                &[0, 2],
                &[f64::NAN, 0.5],
                &[0.0, 0.0],
                rank,
            )
            .values
        };
        assert_eq!(
            run(0),
            [Some(Match {
                index: 1,
                delta_r: 0.5
            })]
        );
        assert_eq!(run(1), [None]);

        // NaN or Inf on A yields None.
        assert_eq!(
            ranked_nearest(
                &[0, 3],
                &[f64::NAN, 0.0, 0.0],
                &[0.0, f64::NAN, f64::INFINITY],
                &[0, 1],
                &[0.0],
                &[0.0],
                0,
            )
            .values,
            [None, None, None]
        );
    }

    #[test]
    fn an_event_with_no_others_has_no_nearest() {
        let found = ranked_nearest(
            &[0, 1, 2],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0, 0, 1],
            &[0.0],
            &[0.0],
            0,
        );
        assert_eq!(found.offsets, [0, 1, 2]);
        assert_eq!(found.values[0], None);
        assert_eq!(
            found.values[1],
            Some(Match {
                index: 0,
                delta_r: 0.0
            })
        );
    }

    #[test]
    fn lazy_tie_safe_sqrt_matches_reference_on_one_ulp_ties_and_infinities() {
        // Construct B points whose dr2 values differ by 1 ULP around 1.0 yet share identical
        // IEEE-754 sqrt == 1.0!
        // Specifically:
        //   b0: deta = 1.0, dphi = 1.4901161193847656e-8 (2^-26) -> dr2 = 1.0 + 2^-52 -> sqrt = 1.0
        //   b1: deta = 1.0, dphi = 0.0                           -> dr2 = 1.0         -> sqrt = 1.0
        let eps_hi = f64::from_bits(0x3e50_0000_0000_0000); // 2^-26; eps_hi^2 = 2^-52
        let dr2_hi = 1.0_f64 * 1.0 + eps_hi * eps_hi;
        assert_eq!(dr2_hi, f64::from_bits(1.0_f64.to_bits() + 1));
        assert_eq!(dr2_hi.sqrt(), 1.0_f64);

        // Permutations of (dr2_hi, 1.0, 0.25, 4.0, +inf, NaN) to exercise every tie and inf path
        // for rank 0, rank 1, rank 2, nearest and farthest!
        let cases: &[(&[f64], &[f64])] = &[
            // b0 has dr2 = 1 + 2^-52 (sqrt=1), b1 has dr2 = 1.0 (sqrt=1): b0 MUST win tie!
            (&[1.0, 1.0], &[eps_hi, 0.0]),
            // Reverse order: b0 has dr2 = 1.0, b1 has dr2 = 1 + 2^-52: b0 MUST win both nearest & farthest!
            (&[1.0, 1.0], &[0.0, eps_hi]),
            // Three-way 1-ULP tie plus strictly smaller/larger elements:
            (&[1.0, 1.0, 0.5, 1.0, 2.0], &[eps_hi, 0.0, 0.0, eps_hi, 0.0]),
            (&[2.0, 1.0, 1.0, 0.5], &[0.0, 0.0, eps_hi, 0.0]),
            // Infinite eta distances (finite phi -> dr = +inf, valid candidate!):
            (&[f64::INFINITY, f64::INFINITY, 1.0], &[0.0, 0.0, 0.0]),
            (&[1.0, f64::INFINITY, f64::INFINITY], &[0.0, 0.0, 0.0]),
            (
                &[f64::NAN, f64::INFINITY, 1.0, f64::NAN],
                &[0.0, 0.0, 0.0, 0.0],
            ),
        ];

        for &(b_eta, b_phi) in cases {
            let b_off = [0, b_eta.len()];
            let a_off = [0, 1];
            let a_eta = [0.0];
            let a_phi = [0.0];
            for rank in 0..=3 {
                for farthest in [false, true] {
                    let expected = ranked_reference(
                        &a_off, &a_eta, &a_phi, &b_off, b_eta, b_phi, rank, farthest,
                    );
                    let got = if farthest {
                        ranked_farthest(&a_off, &a_eta, &a_phi, &b_off, b_eta, b_phi, rank).values
                    } else {
                        ranked_nearest(&a_off, &a_eta, &a_phi, &b_off, b_eta, b_phi, rank).values
                    };
                    assert_eq!(got.len(), expected.len());
                    for (g, e) in got.into_iter().zip(expected) {
                        assert!(
                            same_match_opt(g, e),
                            "mismatch for b_eta={b_eta:?}, b_phi={b_phi:?}, rank={rank}, farthest={farthest}: got={g:?} expected={e:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nearest_within_overlap_predicates_and_boundary_exactness() {
        // Test boundary precision around max_dr = 0.4, 0.0, negative, NaN, +inf, tiny, huge.
        let b_eta = [
            0.0,
            0.3,
            0.4,
            f64::from_bits(0.4_f64.to_bits() + 1),
            f64::NAN,
        ];
        let b_phi = [0.0, 0.0, 0.0, 0.0, 0.0];
        let a_eta = [0.0];
        let a_phi = [0.0];
        let a_off = [0, 1];
        let b_off = [0, b_eta.len()];

        // At max_dr = 0.4: distances are [0.0, 0.3, 0.4, nextafter(0.4, +inf), NaN].
        // Exact count <= 0.4 is 3!
        assert_eq!(
            count_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4).values,
            [3]
        );
        assert_eq!(
            any_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4).values,
            [true]
        );
        assert_eq!(
            none_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4).values,
            [false]
        );

        // At max_dr = nextafter(0.4, 0.0): exact count <= max_dr is 2 (excludes 0.4).
        let just_below = f64::from_bits(0.4_f64.to_bits() - 1);
        assert_eq!(
            count_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, just_below).values,
            [2]
        );

        // Test exact boundary with single B at dr = 0.4 and dr = nextafter(0.4, +inf).
        for &(target_eta, max_dr, expect_hit) in &[
            (0.4_f64, 0.4_f64, true),
            (f64::from_bits(0.4_f64.to_bits() + 1), 0.4_f64, false),
            (0.4_f64, just_below, false),
            (0.0_f64, 0.0_f64, true),
            (1e-100_f64, 0.0_f64, false),
            (f64::MIN_POSITIVE, 0.0_f64, true), // de^2 underflows to 0.0 -> delta_r == 0.0 <= 0.0
            (0.0_f64, -0.1_f64, false),
            (0.0_f64, f64::NAN, false),
            (f64::INFINITY, f64::INFINITY, true),
            (f64::INFINITY, 1e200, false),
            (1.0, 1e200, true),
            (1e-160, 1e-155, true),
            (1e-155, 1e-160, false),
        ] {
            let nw = nearest_within(
                &[0, 1],
                &[0.0],
                &[0.0],
                &[0, 1],
                &[target_eta],
                &[0.0],
                max_dr,
            );
            let any = any_within_dr(
                &[0, 1],
                &[0.0],
                &[0.0],
                &[0, 1],
                &[target_eta],
                &[0.0],
                max_dr,
            );
            let none = none_within_dr(
                &[0, 1],
                &[0.0],
                &[0.0],
                &[0, 1],
                &[target_eta],
                &[0.0],
                max_dr,
            );
            let cnt = count_within_dr(
                &[0, 1],
                &[0.0],
                &[0.0],
                &[0, 1],
                &[target_eta],
                &[0.0],
                max_dr,
            );
            assert_eq!(
                nw.values[0].is_some(),
                expect_hit,
                "nw ({target_eta:e}, {max_dr:e})"
            );
            assert_eq!(
                any.values[0], expect_hit,
                "any ({target_eta:e}, {max_dr:e})"
            );
            assert_eq!(
                none.values[0], !expect_hit,
                "none ({target_eta:e}, {max_dr:e})"
            );
            assert_eq!(
                cnt.values[0],
                usize::from(expect_hit),
                "cnt ({target_eta:e}, {max_dr:e})"
            );
        }

        // Empty B event keeps A clean (`none_within_dr == true`, `any_within_dr == false`, `min_dr == None`).
        assert_eq!(
            none_within_dr(&[0, 2], &[0.0, 1.0], &[0.0, 0.0], &[0, 0], &[], &[], 0.4).values,
            [true, true]
        );
        assert_eq!(
            min_dr(&[0, 2], &[0.0, 1.0], &[0.0, 0.0], &[0, 0], &[], &[]).values,
            [None, None]
        );
    }

    #[test]
    fn nearest_self_and_match_unique_semantics() {
        // Event 0: two coincident jets at (0, 0) + third jet at (0.5, 0) -> nearest_self excludes i == j!
        // Event 1: single jet -> None.
        // Event 2: empty.
        let offsets = [0, 3, 4, 4];
        let eta = [0.0, 0.0, 0.5, 1.0];
        let phi = [0.0, 0.0, 0.0, 0.0];
        let self_m = nearest_self(&offsets, &eta, &phi);
        assert_eq!(self_m.offsets, [0, 3, 4, 4]);
        assert_eq!(
            self_m.values,
            [
                Some(Match {
                    index: 1,
                    delta_r: 0.0
                }),
                Some(Match {
                    index: 0,
                    delta_r: 0.0
                }),
                Some(Match {
                    index: 0,
                    delta_r: 0.5
                }),
                None,
            ]
        );

        // Greedy 1-to-1 matching:
        // A = [0.0, 0.25], B = [0.2, 0.5], max_dr = 0.4
        // Distances: (a0,b0)=0.2, (a1,b0)=0.05, (a1,b1)=0.25, (a0,b1)=0.5 (>0.4)
        // Closest pair is (a1, b0) at 0.05 -> b0 is taken by a1!
        // Remaining for a0: b1 is at 0.5 > 0.4 -> a0 gets None!
        let m = match_unique(
            &[0, 2],
            &[0.0, 0.25],
            &[0.0, 0.0],
            &[0, 2],
            &[0.2, 0.5],
            &[0.0, 0.0],
            0.4,
        );
        assert_eq!(m.offsets, [0, 2]);
        assert_eq!(m.values[0], None);
        assert_eq!(m.values[1].unwrap().index, 0);
        assert!((m.values[1].unwrap().delta_r - 0.05).abs() < 1e-12);

        // Deterministic tie-breaking by (a_local, b_local):
        // A = [0.0, 0.0], B = [0.1, 0.1] -> all 4 pairs have dr == 0.1.
        // (0, 0) beats (0, 1), (1, 0), (1, 1) -> a0 gets b0, then a1 gets b1!
        let tied = match_unique(
            &[0, 2],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0, 2],
            &[0.1, 0.1],
            &[0.0, 0.0],
            0.5,
        );
        assert_eq!(
            tied.values[0],
            Some(Match {
                index: 0,
                delta_r: 0.1
            })
        );
        assert_eq!(
            tied.values[1],
            Some(Match {
                index: 1,
                delta_r: 0.1
            })
        );

        // Negative / NaN max_dr gives all None.
        assert_eq!(
            match_unique(&[0, 1], &[0.0], &[0.0], &[0, 1], &[0.0], &[0.0], -1.0).values,
            [None]
        );
        assert_eq!(
            match_unique(&[0, 1], &[0.0], &[0.0], &[0, 1], &[0.0], &[0.0], f64::NAN).values,
            [None]
        );
    }

    #[test]
    fn nonzero_base_offsets_f32_parity_and_directions_view() {
        // Sliced Awkward layout: offsets[0] > 0 AND trailing backing elements beyond offsets.last().
        let a_off = [2, 4, 4, 5];
        let a_eta32: [f32; 6] = [9.0, 9.0, 0.0, 1.0, -0.5, 9.0];
        let a_phi32: [f32; 6] = [9.0, 9.0, 0.1, -3.1, 0.2, 9.0];
        let b_off = [1, 3, 4, 6];
        let b_eta32: [f32; 7] = [8.0, 0.2, 1.1, 0.0, -0.4, 2.0, 8.0];
        let b_phi32: [f32; 7] = [8.0, 0.1, 3.1, 0.0, 0.2, -1.0, 8.0];

        let a_eta64: Vec<f64> = a_eta32.iter().map(|&x| x as f64).collect();
        let a_phi64: Vec<f64> = a_phi32.iter().map(|&x| x as f64).collect();
        let b_eta64: Vec<f64> = b_eta32.iter().map(|&x| x as f64).collect();
        let b_phi64: Vec<f64> = b_phi32.iter().map(|&x| x as f64).collect();

        // Layer 1 f32 vs f64 bit-exact parity + normalized offsets [0, 2, 2, 3].
        let n32 = nearest(&a_off, &a_eta32, &a_phi32, &b_off, &b_eta32, &b_phi32);
        let n64 = nearest(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64);
        assert_eq!(n32.offsets, [0, 2, 2, 3]);
        assert_eq!(n32, n64);

        let f32_far = farthest(&a_off, &a_eta32, &a_phi32, &b_off, &b_eta32, &b_phi32);
        let f64_far = farthest(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64);
        assert_eq!(f32_far, f64_far);

        let nw32 = nearest_within(&a_off, &a_eta32, &a_phi32, &b_off, &b_eta32, &b_phi32, 0.3);
        let nw64 = nearest_within(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64, 0.3);
        assert_eq!(nw32, nw64);

        let mu32 = match_unique(&a_off, &a_eta32, &a_phi32, &b_off, &b_eta32, &b_phi32, 0.5);
        let mu64 = match_unique(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64, 0.5);
        assert_eq!(mu32.offsets, [0, 2, 2, 3]);
        assert_eq!(mu32, mu64);

        let md32 = min_dr(&a_off, &a_eta32, &a_phi32, &b_off, &b_eta32, &b_phi32);
        assert_eq!(md32.offsets, [0, 2, 2, 3]);
        for (m, d) in n32.values.iter().zip(&md32.values) {
            assert_eq!(m.map(|x| x.delta_r.to_bits()), d.map(f64::to_bits));
        }

        // Layer 2 Directions view: Copy, validation errors, semantic PartialEq, and all methods.
        let dirs_a = Directions::new(&a_off, &a_eta32, &a_phi32);
        let dirs_b = Directions::new(&b_off, &b_eta64, &b_phi64); // mixed f32/f64!
        let dirs_a_copy = dirs_a; // Copy
        assert_eq!(dirs_a, dirs_a_copy);
        assert_eq!(dirs_a.events(), 3);
        assert_eq!(dirs_a.len(), 3);
        assert!(!dirs_a.is_empty());
        assert_eq!(dirs_a.offsets(), &a_off);
        assert_eq!(dirs_a.eta(), &a_eta32);
        assert_eq!(dirs_a.phi(), &a_phi32);

        // Semantic equality against a rebased normalized copy.
        let norm_a = Directions::new(&[0, 2, 2, 3], &a_eta32[2..5], &a_phi32[2..5]);
        assert_eq!(dirs_a, norm_a);

        // Exercise every Directions method.
        assert_eq!(dirs_a.nearest(dirs_b), n64);
        assert_eq!(dirs_a.nearest_within(dirs_b, 0.3), nw64);
        assert_eq!(dirs_a.farthest(dirs_b), f64_far);
        assert_eq!(
            dirs_a.ranked_nearest(dirs_b, 1),
            ranked_nearest(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64, 1)
        );
        assert_eq!(
            dirs_a.ranked_farthest(dirs_b, 1),
            ranked_farthest(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64, 1)
        );
        assert_eq!(
            dirs_a.none_within_dr(dirs_b, 0.3),
            none_within_dr(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64, 0.3)
        );
        assert_eq!(
            dirs_a.any_within_dr(dirs_b, 0.3),
            any_within_dr(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64, 0.3)
        );
        assert_eq!(
            dirs_a.count_within_dr(dirs_b, 0.3),
            count_within_dr(&a_off, &a_eta64, &a_phi64, &b_off, &b_eta64, &b_phi64, 0.3)
        );
        assert_eq!(dirs_a.min_dr(dirs_b), md32);
        assert_eq!(
            dirs_a.nearest_self(),
            nearest_self(&a_off, &a_eta32, &a_phi32)
        );
        assert_eq!(dirs_a.match_unique(dirs_b, 0.5), mu64);

        let met_eta = [0.0_f64, 0.0, 0.0];
        let met_phi = [0.1_f64, 0.0, 0.2];
        assert_eq!(
            dirs_a.delta_phi_to_event(&met_phi),
            crate::angles::delta_phi_to_event(&a_off, &a_phi64, &met_phi)
        );
        assert_eq!(
            dirs_a.delta_r_to_event(&met_eta, &met_phi),
            crate::angles::delta_r_to_event(&a_off, &a_eta64, &a_phi64, &met_eta, &met_phi)
        );

        // Validation error checks on Directions::try_new.
        assert_eq!(
            Directions::try_new(&[0, 1], &[0.0_f64, 1.0], &[0.0]),
            Err(LayoutError::ColumnLengthMismatch {
                expected: 2,
                actual: 1
            })
        );
    }

    #[test]
    fn directions_try_new_validates_offsets() {
        assert_eq!(
            Directions::<f64>::try_new(&[], &[], &[]),
            Err(LayoutError::EmptyOffsets)
        );
        assert_eq!(
            Directions::try_new(&[0, 2, 1], &[0.0, 1.0], &[0.0, 1.0]),
            Err(LayoutError::NonMonotonicOffset {
                event: 1,
                start: 2,
                end: 1
            })
        );
        assert_eq!(
            Directions::try_new(&[0, 3], &[0.0, 1.0], &[0.0, 1.0]),
            Err(LayoutError::OffsetOutOfBounds { offset: 3, len: 2 })
        );
        let empty = Directions::new(&[0], &[] as &[f64], &[]);
        assert!(empty.is_empty());
        assert_eq!(empty.events(), 0);
    }

    #[test]
    #[should_panic(expected = "event count mismatch")]
    fn ranked_nearest_panics_on_event_count_mismatch() {
        let _ = ranked_nearest(
            &[0, 1, 2],
            &[0.0, 1.0],
            &[0.0, 0.0],
            &[0, 1],
            &[0.0],
            &[0.0],
            0,
        );
    }

    #[test]
    #[should_panic(expected = "event count mismatch")]
    fn ranked_farthest_panics_on_event_count_mismatch() {
        let _ = ranked_farthest(
            &[0, 1, 2],
            &[0.0, 1.0],
            &[0.0, 0.0],
            &[0, 1],
            &[0.0],
            &[0.0],
            0,
        );
    }

    #[test]
    fn rayon_parallel_paths_are_zero_ulp_identical_to_serial() {
        // Construct > 500,000 pair evaluations (2,000 events * 16 A * 16 B = 512,000 pairs)
        // with non-zero base offsets and a mix of NaNs, seam wraps, and close pairs.
        let n_ev = 2_000usize;
        let per_ev = 16usize;
        let base_a = 3usize;
        let base_b = 5usize;
        let mut a_off = Vec::with_capacity(n_ev + 1);
        let mut b_off = Vec::with_capacity(n_ev + 1);
        for e in 0..=n_ev {
            a_off.push(base_a + e * per_ev);
            b_off.push(base_b + e * per_ev);
        }
        let mut state: u64 = 0xfeed_face_cafe_beef;
        let mut next_f64 = |scale: f64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 11) as f64 / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * scale
        };
        let mut a_eta: Vec<f64> = (0..base_a + n_ev * per_ev).map(|_| next_f64(3.0)).collect();
        let mut a_phi: Vec<f64> = (0..base_a + n_ev * per_ev)
            .map(|_| next_f64(std::f64::consts::PI))
            .collect();
        let mut b_eta: Vec<f64> = (0..base_b + n_ev * per_ev).map(|_| next_f64(3.0)).collect();
        let b_phi: Vec<f64> = (0..base_b + n_ev * per_ev)
            .map(|_| next_f64(std::f64::consts::PI))
            .collect();
        a_eta[base_a + 7] = f64::NAN;
        a_phi[base_a + 19] = f64::NAN;
        b_eta[base_b + 11] = f64::NAN;

        for (rank, farthest) in [
            (0, false),
            (0, true),
            (1, false),
            (1, true),
            (2, false),
            (2, true),
        ] {
            let par = if farthest {
                ranked_farthest(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, rank)
            } else {
                ranked_nearest(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, rank)
            };
            let ser = ranked_serial(
                &a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, rank, farthest,
            );
            assert_eq!(par.values.len(), ser.len());
            for (p, s) in par.values.iter().zip(&ser) {
                assert_eq!(
                    p.map(|m| (m.index, m.delta_r.to_bits())),
                    s.map(|m| (m.index, m.delta_r.to_bits()))
                );
            }
        }

        let thresh = WithinThreshold::new(0.4);
        assert_eq!(
            none_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4).values,
            any_within_dr_serial(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, thresh, true)
        );
        assert_eq!(
            any_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4).values,
            any_within_dr_serial(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, thresh, false)
        );
        assert_eq!(
            count_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4).values,
            count_within_dr_serial(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, thresh)
        );
        let par_min = min_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi).values;
        let ser_min = min_dr_serial(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi);
        for (p, s) in par_min.iter().zip(&ser_min) {
            assert_eq!(p.map(f64::to_bits), s.map(f64::to_bits));
        }

        let par_self = nearest_self(&a_off, &a_eta, &a_phi).values;
        let ser_self = nearest_self_serial(&a_off, &a_eta, &a_phi);
        for (p, s) in par_self.iter().zip(&ser_self) {
            assert_eq!(
                p.map(|m| (m.index, m.delta_r.to_bits())),
                s.map(|m| (m.index, m.delta_r.to_bits()))
            );
        }

        let par_uniq = match_unique(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4).values;
        let ser_uniq = match_unique_serial(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, thresh);
        for (p, s) in par_uniq.iter().zip(&ser_uniq) {
            assert_eq!(
                p.map(|m| (m.index, m.delta_r.to_bits())),
                s.map(|m| (m.index, m.delta_r.to_bits()))
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn match_implements_serde() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
        assert_serde::<Match>();
    }
}
