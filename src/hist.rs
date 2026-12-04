//! Deterministic histogramming and bin-search utilities using HEP half-open `[low, high)` bins.
//!
//! All core binning and filling functions have zero external dependencies and follow the exact
//! UHI / `hep-hist` `flow=True` cell layout:
//! - 1D histograms have length `n_bins + 2`: `[underflow, bin_0, ..., bin_{n-1}, overflow]`.
//! - 2D histograms have length `(nx + 2) * (ny + 2)` in row-major (C) order (`ix * (ny + 2) + iy`).
//! - `NaN` values are ignored (never placed into underflow or overflow), matching `boost-histogram`
//!   and `numpy.histogram`.
//! - All fill functions accumulate into caller-provided buffers without zeroing them, supporting
//!   streaming or chunked fills across ROOT baskets.
//!
//! When the optional `hist` feature is enabled, this module also provides direct filling helpers
//! for [`hep_hist::Histogram`] that respect every `AxisKind` flow and circularity flag as well as
//! `Int`, `Double`, `Weighted`, and `Empty` storages.

use crate::Float;

#[cfg(feature = "hist")]
use std::collections::HashMap;
#[cfg(feature = "hist")]
use std::fmt;

/// Finds insertion indices in sorted `edges` to maintain order, placing equal elements on the left.
///
/// Reproduces `numpy.searchsorted(edges, values, side="left")` exactly, including NumPy's
/// ordering of `NaN` after `+inf` (`NaN` maps to `edges.len()` when `edges` contains no `NaN`).
///
/// ```
/// use hep_columns::hist::searchsorted_left;
///
/// let edges = [0.0, 1.0, 1.0, 2.0];
/// assert_eq!(
///     searchsorted_left(&edges, &[-1.0, 0.0, 1.0, 1.5, 2.0, 3.0, f64::NAN]),
///     vec![0, 0, 1, 3, 3, 4, 4]
/// );
/// ```
pub fn searchsorted_left<F: Float>(edges: &[f64], values: &[F]) -> Vec<usize> {
    values
        .iter()
        .map(|&raw| {
            let v = raw.to_f64();
            edges.partition_point(|&e| e < v || (!e.is_nan() && v.is_nan()))
        })
        .collect()
}

/// Finds insertion indices in sorted `edges` to maintain order, placing equal elements on the right.
///
/// Reproduces `numpy.searchsorted(edges, values, side="right")` exactly, including `NaN` mapping
/// to `edges.len()`.
///
/// ```
/// use hep_columns::hist::searchsorted_right;
///
/// let edges = [0.0, 1.0, 1.0, 2.0];
/// assert_eq!(
///     searchsorted_right(&edges, &[-1.0, 0.0, 1.0, 1.5, 2.0, 3.0, f64::NAN]),
///     vec![0, 1, 3, 3, 4, 4, 4]
/// );
/// ```
pub fn searchsorted_right<F: Float>(edges: &[f64], values: &[F]) -> Vec<usize> {
    values
        .iter()
        .map(|&raw| {
            let v = raw.to_f64();
            edges.partition_point(|&e| e <= v || v.is_nan())
        })
        .collect()
}

/// Computes the exact edge `i` of a regular axis matching `hep_hist::Axis::edges` / boost-histogram:
/// `(1 - z) * lower + z * upper` with `z = i / bins`.
#[inline]
fn regular_edge(bins: usize, lower: f64, upper: f64, i: usize) -> f64 {
    let z = i as f64 / bins as f64;
    (1.0 - z) * lower + z * upper
}

#[inline]
fn validate_regular(bins: usize, lower: f64, upper: f64) {
    assert!(bins > 0, "regular axis must have at least 1 bin");
    assert!(
        lower.is_finite() && upper.is_finite() && lower < upper,
        "regular axis requires finite bounds with lower < upper (got [{lower}, {upper}))"
    );
}

fn validate_edges(edges: &[f64]) {
    assert!(
        edges.len() >= 2,
        "variable axis requires at least 2 edges (got {})",
        edges.len()
    );
    for (i, &e) in edges.iter().enumerate() {
        assert!(e.is_finite(), "variable axis edge {i} is not finite ({e})");
    }
    for (i, pair) in edges.windows(2).enumerate() {
        assert!(
            pair[0] < pair[1],
            "variable axis edges must be strictly increasing (edge {i} = {} >= edge {} = {})",
            pair[0],
            i + 1,
            pair[1]
        );
    }
}

/// Computes the 0-based in-range bin index (`0..bins`) for a value already known to satisfy
/// `lower <= value < upper` with `bins > 0` and finite `lower < upper`.
#[inline]
fn regular_in_range_bin(bins: usize, lower: f64, upper: f64, value: f64) -> usize {
    let span = upper - lower;
    let z = if span.is_finite() {
        (value - lower) / span
    } else {
        let half_span = 0.5 * upper - 0.5 * lower;
        (0.5 * value - 0.5 * lower) / half_span
    };
    let mut idx = ((z * bins as f64) as usize).min(bins - 1);
    while idx + 1 < bins && value >= regular_edge(bins, lower, upper, idx + 1) {
        idx += 1;
    }
    while idx > 0 && value < regular_edge(bins, lower, upper, idx) {
        idx -= 1;
    }
    idx
}

/// Maps `value` into the `flow=True` cell index of a regular `[lower, upper)` axis.
///
/// Returns:
/// - `None` if `value` is `NaN`.
/// - `Some(0)` if `value < lower` (underflow).
/// - `Some(1..=bins)` if `lower <= value < upper` (half-open in-range bins).
/// - `Some(bins + 1)` if `value >= upper` (overflow).
///
/// Boundary comparisons are exact against the boost-histogram / `hep-hist` regular edge formula
/// `(1 - i / bins) * lower + (i / bins) * upper`, so `value < upper` never rounds into overflow
/// and `value < lower` is always underflow.
///
/// # Panics
///
/// Panics if `bins == 0`, if `lower` or `upper` is not finite, or if `lower >= upper`.
///
/// ```
/// use hep_columns::hist::bin_index_regular;
///
/// assert_eq!(bin_index_regular(4, 0.0, 10.0, -0.1), Some(0));
/// assert_eq!(bin_index_regular(4, 0.0, 10.0, 0.0), Some(1));
/// assert_eq!(bin_index_regular(4, 0.0, 10.0, 2.5), Some(2));
/// assert_eq!(bin_index_regular(4, 0.0, 10.0, 10.0_f64.next_down()), Some(4));
/// assert_eq!(bin_index_regular(4, 0.0, 10.0, 10.0), Some(5));
/// assert_eq!(bin_index_regular(4, 0.0, 10.0, f64::NAN), None);
/// ```
#[inline]
pub fn bin_index_regular(bins: usize, lower: f64, upper: f64, value: f64) -> Option<usize> {
    validate_regular(bins, lower, upper);
    if value.is_nan() {
        return None;
    }
    if value < lower {
        return Some(0);
    }
    if value >= upper {
        return Some(bins + 1);
    }
    Some(1 + regular_in_range_bin(bins, lower, upper, value))
}

/// Maps `value` into the `flow=True` cell index of a variable-width axis with strictly increasing
/// finite `edges`.
///
/// With `n_bins = edges.len() - 1`, returns:
/// - `None` if `value` is `NaN`.
/// - `Some(0)` if `value < edges[0]` (underflow).
/// - `Some(1..=n_bins)` if `edges[0] <= value < edges[n_bins]` (half-open `[edges[i], edges[i+1])`).
/// - `Some(edges.len())` (`n_bins + 1`) if `value >= edges[n_bins]` (overflow).
///
/// # Panics
///
/// Panics if `edges.len() < 2`.
///
/// ```
/// use hep_columns::hist::bin_index_variable;
///
/// let edges = [0.0, 10.0, 30.0, 100.0];
/// assert_eq!(bin_index_variable(&edges, -1.0), Some(0));
/// assert_eq!(bin_index_variable(&edges, 0.0), Some(1));
/// assert_eq!(bin_index_variable(&edges, 10.0), Some(2));
/// assert_eq!(bin_index_variable(&edges, 99.9), Some(3));
/// assert_eq!(bin_index_variable(&edges, 100.0), Some(4));
/// assert_eq!(bin_index_variable(&edges, f64::NAN), None);
/// ```
#[inline]
pub fn bin_index_variable(edges: &[f64], value: f64) -> Option<usize> {
    assert!(
        edges.len() >= 2,
        "variable axis requires at least 2 edges (got {})",
        edges.len()
    );
    if value.is_nan() {
        return None;
    }
    if value < edges[0] {
        return Some(0);
    }
    if value >= edges[edges.len() - 1] {
        return Some(edges.len());
    }
    Some(edges.partition_point(|&e| e <= value))
}

/// Accumulates unweighted integer counts into a 1D regular-axis `flow=True` buffer (`bins + 2`).
///
/// `NaN` values are ignored. Existing entries in `counts` are incremented (not reset).
///
/// # Panics
///
/// Panics if the regular axis parameters are invalid or `counts.len() != bins + 2`.
pub fn fill_1d_regular<F: Float>(
    bins: usize,
    lower: f64,
    upper: f64,
    values: &[F],
    counts: &mut [i64],
) {
    validate_regular(bins, lower, upper);
    assert_eq!(
        counts.len(),
        bins + 2,
        "fill_1d_regular: counts length {} must equal bins + 2 ({})",
        counts.len(),
        bins + 2
    );
    for &raw in values {
        if let Some(idx) = bin_index_regular(bins, lower, upper, raw.to_f64()) {
            counts[idx] += 1;
        }
    }
}

/// Accumulates unweighted integer counts into a 1D variable-axis `flow=True` buffer
/// (`edges.len() + 1`).
///
/// `NaN` values are ignored. Existing entries in `counts` are incremented (not reset).
///
/// # Panics
///
/// Panics if `edges` is invalid (fewer than 2 edges, non-finite, or not strictly increasing) or
/// `counts.len() != edges.len() + 1`.
pub fn fill_1d_variable<F: Float>(edges: &[f64], values: &[F], counts: &mut [i64]) {
    validate_edges(edges);
    assert_eq!(
        counts.len(),
        edges.len() + 1,
        "fill_1d_variable: counts length {} must equal edges.len() + 1 ({})",
        counts.len(),
        edges.len() + 1
    );
    for &raw in values {
        if let Some(idx) = bin_index_variable(edges, raw.to_f64()) {
            counts[idx] += 1;
        }
    }
}

/// Accumulates weighted `sumw` and `sumw2` (`Σ w`, `Σ w²`) into 1D regular-axis `flow=True`
/// buffers (`bins + 2`).
///
/// `NaN` values are ignored. Existing entries in `sumw` and `sumw2` are incremented (not reset).
///
/// # Panics
///
/// Panics if axis parameters are invalid, `values.len() != weights.len()`, or buffer lengths do
/// not equal `bins + 2`.
pub fn fill_weighted_1d_regular<F: Float>(
    bins: usize,
    lower: f64,
    upper: f64,
    values: &[F],
    weights: &[f64],
    sumw: &mut [f64],
    sumw2: &mut [f64],
) {
    validate_regular(bins, lower, upper);
    assert_eq!(
        values.len(),
        weights.len(),
        "fill_weighted_1d_regular: values length {} != weights length {}",
        values.len(),
        weights.len()
    );
    let cells = bins + 2;
    assert_eq!(
        sumw.len(),
        cells,
        "fill_weighted_1d_regular: sumw length {} != {cells}",
        sumw.len()
    );
    assert_eq!(
        sumw2.len(),
        cells,
        "fill_weighted_1d_regular: sumw2 length {} != {cells}",
        sumw2.len()
    );
    for (&raw, &w) in values.iter().zip(weights.iter()) {
        if let Some(idx) = bin_index_regular(bins, lower, upper, raw.to_f64()) {
            sumw[idx] += w;
            sumw2[idx] += w * w;
        }
    }
}

/// Accumulates weighted `sumw` and `sumw2` (`Σ w`, `Σ w²`) into 1D variable-axis `flow=True`
/// buffers (`edges.len() + 1`).
///
/// `NaN` values are ignored. Existing entries in `sumw` and `sumw2` are incremented (not reset).
///
/// # Panics
///
/// Panics if `edges` is invalid, `values.len() != weights.len()`, or buffer lengths do not equal
/// `edges.len() + 1`.
pub fn fill_weighted_1d_variable<F: Float>(
    edges: &[f64],
    values: &[F],
    weights: &[f64],
    sumw: &mut [f64],
    sumw2: &mut [f64],
) {
    validate_edges(edges);
    assert_eq!(
        values.len(),
        weights.len(),
        "fill_weighted_1d_variable: values length {} != weights length {}",
        values.len(),
        weights.len()
    );
    let cells = edges.len() + 1;
    assert_eq!(
        sumw.len(),
        cells,
        "fill_weighted_1d_variable: sumw length {} != {cells}",
        sumw.len()
    );
    assert_eq!(
        sumw2.len(),
        cells,
        "fill_weighted_1d_variable: sumw2 length {} != {cells}",
        sumw2.len()
    );
    for (&raw, &w) in values.iter().zip(weights.iter()) {
        if let Some(idx) = bin_index_variable(edges, raw.to_f64()) {
            sumw[idx] += w;
            sumw2[idx] += w * w;
        }
    }
}

/// Bins each value once on a 1D regular axis and accumulates all `K` systematic weight columns
/// into `sumw[0..K]` and `sumw2[0..K]` (`flow=True`, length `bins + 2` each).
///
/// # Panics
///
/// Panics if axis parameters are invalid, `sumw.len() != weights.len()`,
/// `sumw2.len() != weights.len()`, any weight slice length differs from `values.len()`, or any
/// output vector length differs from `bins + 2`.
pub fn fill_multi_weight_1d_regular<F: Float>(
    bins: usize,
    lower: f64,
    upper: f64,
    values: &[F],
    weights: &[&[f64]],
    sumw: &mut [Vec<f64>],
    sumw2: &mut [Vec<f64>],
) {
    validate_regular(bins, lower, upper);
    let n_sys = weights.len();
    let cells = bins + 2;
    assert_eq!(
        sumw.len(),
        n_sys,
        "fill_multi_weight_1d_regular: sumw count {} != weights count {n_sys}",
        sumw.len()
    );
    assert_eq!(
        sumw2.len(),
        n_sys,
        "fill_multi_weight_1d_regular: sumw2 count {} != weights count {n_sys}",
        sumw2.len()
    );
    for k in 0..n_sys {
        assert_eq!(
            weights[k].len(),
            values.len(),
            "fill_multi_weight_1d_regular: weights[{k}] length {} != values length {}",
            weights[k].len(),
            values.len()
        );
        assert_eq!(
            sumw[k].len(),
            cells,
            "fill_multi_weight_1d_regular: sumw[{k}] length {} != {cells}",
            sumw[k].len()
        );
        assert_eq!(
            sumw2[k].len(),
            cells,
            "fill_multi_weight_1d_regular: sumw2[{k}] length {} != {cells}",
            sumw2[k].len()
        );
    }

    for (i, &raw) in values.iter().enumerate() {
        if let Some(idx) = bin_index_regular(bins, lower, upper, raw.to_f64()) {
            for k in 0..n_sys {
                let w = weights[k][i];
                sumw[k][idx] += w;
                sumw2[k][idx] += w * w;
            }
        }
    }
}

/// Bins each value once on a 1D variable axis and accumulates all `K` systematic weight columns
/// into `sumw[0..K]` and `sumw2[0..K]` (`flow=True`, length `edges.len() + 1` each).
///
/// # Panics
///
/// Panics if `edges` is invalid, `sumw.len() != weights.len()`, `sumw2.len() != weights.len()`,
/// any weight slice length differs from `values.len()`, or any output vector length differs from
/// `edges.len() + 1`.
pub fn fill_multi_weight_1d_variable<F: Float>(
    edges: &[f64],
    values: &[F],
    weights: &[&[f64]],
    sumw: &mut [Vec<f64>],
    sumw2: &mut [Vec<f64>],
) {
    validate_edges(edges);
    let n_sys = weights.len();
    let cells = edges.len() + 1;
    assert_eq!(
        sumw.len(),
        n_sys,
        "fill_multi_weight_1d_variable: sumw count {} != weights count {n_sys}",
        sumw.len()
    );
    assert_eq!(
        sumw2.len(),
        n_sys,
        "fill_multi_weight_1d_variable: sumw2 count {} != weights count {n_sys}",
        sumw2.len()
    );
    for k in 0..n_sys {
        assert_eq!(
            weights[k].len(),
            values.len(),
            "fill_multi_weight_1d_variable: weights[{k}] length {} != values length {}",
            weights[k].len(),
            values.len()
        );
        assert_eq!(
            sumw[k].len(),
            cells,
            "fill_multi_weight_1d_variable: sumw[{k}] length {} != {cells}",
            sumw[k].len()
        );
        assert_eq!(
            sumw2[k].len(),
            cells,
            "fill_multi_weight_1d_variable: sumw2[{k}] length {} != {cells}",
            sumw2[k].len()
        );
    }

    for (i, &raw) in values.iter().enumerate() {
        if let Some(idx) = bin_index_variable(edges, raw.to_f64()) {
            for k in 0..n_sys {
                let w = weights[k][i];
                sumw[k][idx] += w;
                sumw2[k][idx] += w * w;
            }
        }
    }
}

/// Accumulates 2D regular-axis fills into row-major `flow=True` buffers of length
/// `(x_bins + 2) * (y_bins + 2)` (index `ix * (y_bins + 2) + iy`).
///
/// Entries where either `x` or `y` is `NaN` are ignored. When `weights` is `None`, each entry
/// contributes weight `1.0` to both `sumw` and `sumw2`.
///
/// # Panics
///
/// Panics if axis parameters are invalid, slice lengths disagree, or buffer lengths do not equal
/// `(x_bins + 2) * (y_bins + 2)`.
#[allow(clippy::too_many_arguments)]
pub fn fill_weighted_2d_regular<F: Float>(
    x_bins: usize,
    x_low: f64,
    x_up: f64,
    y_bins: usize,
    y_low: f64,
    y_up: f64,
    x: &[F],
    y: &[F],
    weights: Option<&[f64]>,
    sumw: &mut [f64],
    sumw2: &mut [f64],
) {
    validate_regular(x_bins, x_low, x_up);
    validate_regular(y_bins, y_low, y_up);
    assert_eq!(
        x.len(),
        y.len(),
        "fill_weighted_2d_regular: x length {} != y length {}",
        x.len(),
        y.len()
    );
    if let Some(ws) = weights {
        assert_eq!(
            ws.len(),
            x.len(),
            "fill_weighted_2d_regular: weights length {} != x length {}",
            ws.len(),
            x.len()
        );
    }
    let nx_ext = x_bins + 2;
    let ny_ext = y_bins + 2;
    let cells = nx_ext
        .checked_mul(ny_ext)
        .expect("fill_weighted_2d_regular: cell count overflow");
    assert_eq!(
        sumw.len(),
        cells,
        "fill_weighted_2d_regular: sumw length {} != {cells}",
        sumw.len()
    );
    assert_eq!(
        sumw2.len(),
        cells,
        "fill_weighted_2d_regular: sumw2 length {} != {cells}",
        sumw2.len()
    );

    match weights {
        Some(ws) => {
            for ((&rx, &ry), &w) in x.iter().zip(y.iter()).zip(ws.iter()) {
                if let (Some(ix), Some(iy)) = (
                    bin_index_regular(x_bins, x_low, x_up, rx.to_f64()),
                    bin_index_regular(y_bins, y_low, y_up, ry.to_f64()),
                ) {
                    let cell = ix * ny_ext + iy;
                    sumw[cell] += w;
                    sumw2[cell] += w * w;
                }
            }
        }
        None => {
            for (&rx, &ry) in x.iter().zip(y.iter()) {
                if let (Some(ix), Some(iy)) = (
                    bin_index_regular(x_bins, x_low, x_up, rx.to_f64()),
                    bin_index_regular(y_bins, y_low, y_up, ry.to_f64()),
                ) {
                    let cell = ix * ny_ext + iy;
                    sumw[cell] += 1.0;
                    sumw2[cell] += 1.0;
                }
            }
        }
    }
}

/// Accumulates 2D variable-axis fills into row-major `flow=True` buffers of length
/// `(x_edges.len() + 1) * (y_edges.len() + 1)` (index `ix * (y_edges.len() + 1) + iy`).
///
/// Entries where either `x` or `y` is `NaN` are ignored. When `weights` is `None`, each entry
/// contributes weight `1.0` to both `sumw` and `sumw2`.
///
/// # Panics
///
/// Panics if either edge array is invalid, slice lengths disagree, or buffer lengths do not equal
/// `(x_edges.len() + 1) * (y_edges.len() + 1)`.
#[allow(clippy::too_many_arguments)]
pub fn fill_weighted_2d_variable<F: Float>(
    x_edges: &[f64],
    y_edges: &[f64],
    x: &[F],
    y: &[F],
    weights: Option<&[f64]>,
    sumw: &mut [f64],
    sumw2: &mut [f64],
) {
    validate_edges(x_edges);
    validate_edges(y_edges);
    assert_eq!(
        x.len(),
        y.len(),
        "fill_weighted_2d_variable: x length {} != y length {}",
        x.len(),
        y.len()
    );
    if let Some(ws) = weights {
        assert_eq!(
            ws.len(),
            x.len(),
            "fill_weighted_2d_variable: weights length {} != x length {}",
            ws.len(),
            x.len()
        );
    }
    let nx_ext = x_edges.len() + 1;
    let ny_ext = y_edges.len() + 1;
    let cells = nx_ext
        .checked_mul(ny_ext)
        .expect("fill_weighted_2d_variable: cell count overflow");
    assert_eq!(
        sumw.len(),
        cells,
        "fill_weighted_2d_variable: sumw length {} != {cells}",
        sumw.len()
    );
    assert_eq!(
        sumw2.len(),
        cells,
        "fill_weighted_2d_variable: sumw2 length {} != {cells}",
        sumw2.len()
    );

    match weights {
        Some(ws) => {
            for ((&rx, &ry), &w) in x.iter().zip(y.iter()).zip(ws.iter()) {
                if let (Some(ix), Some(iy)) = (
                    bin_index_variable(x_edges, rx.to_f64()),
                    bin_index_variable(y_edges, ry.to_f64()),
                ) {
                    let cell = ix * ny_ext + iy;
                    sumw[cell] += w;
                    sumw2[cell] += w * w;
                }
            }
        }
        None => {
            for (&rx, &ry) in x.iter().zip(y.iter()) {
                if let (Some(ix), Some(iy)) = (
                    bin_index_variable(x_edges, rx.to_f64()),
                    bin_index_variable(y_edges, ry.to_f64()),
                ) {
                    let cell = ix * ny_ext + iy;
                    sumw[cell] += 1.0;
                    sumw2[cell] += 1.0;
                }
            }
        }
    }
}

/// Error returned when filling a [`hep_hist::Histogram`] fails validation or compatibility checks.
#[cfg(feature = "hist")]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HistFillError {
    /// Histogram axis count did not match the fill function's dimensionality.
    AxisCountMismatch {
        /// Expected number of axes.
        expected: usize,
        /// Actual number of axes on the histogram.
        actual: usize,
    },
    /// One of the histogram's axes is of a kind not supported by the fill function.
    UnsupportedAxis {
        /// Zero-based axis index.
        axis: usize,
        /// Schema type name of the unsupported axis (e.g. `"category_str"`).
        kind: &'static str,
    },
    /// The histogram's storage cannot accept the requested fill (for instance, weighted fills into
    /// `Int` storage or filling profile `Mean`/`WeightedMean` storages without sample values).
    UnsupportedStorage {
        /// Schema type name of the storage.
        storage: &'static str,
        /// Explanation of why the storage cannot be filled.
        reason: &'static str,
    },
    /// Input coordinate or weight slices have mismatched lengths.
    LengthMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// The histogram failed [`hep_hist::Histogram::validate`] or has a zero-bin regular axis.
    InvalidHistogram(String),
}

#[cfg(feature = "hist")]
impl fmt::Display for HistFillError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AxisCountMismatch { expected, actual } => {
                write!(f, "histogram has {actual} axes, expected {expected}")
            }
            Self::UnsupportedAxis { axis, kind } => {
                write!(f, "axis {axis} has unsupported kind {kind:?}")
            }
            Self::UnsupportedStorage { storage, reason } => {
                write!(f, "unsupported storage {storage:?}: {reason}")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "input slice length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidHistogram(reason) => write!(f, "invalid histogram: {reason}"),
        }
    }
}

#[cfg(feature = "hist")]
impl std::error::Error for HistFillError {}

#[cfg(feature = "hist")]
enum ContinuousAxis<'a> {
    Regular {
        bins: usize,
        lower: f64,
        upper: f64,
        underflow: bool,
        overflow: bool,
        circular: bool,
        integer_lower: Option<i64>,
    },
    Variable {
        edges: &'a [f64],
        underflow: bool,
        overflow: bool,
        circular: bool,
    },
}

#[cfg(feature = "hist")]
impl<'a> ContinuousAxis<'a> {
    fn from_axis(axis: &'a hep_hist::Axis, index: usize) -> Result<Self, HistFillError> {
        match &axis.kind {
            hep_hist::AxisKind::Regular {
                bins,
                lower,
                upper,
                underflow,
                overflow,
                circular,
            } => {
                if *bins == 0 {
                    return Err(HistFillError::InvalidHistogram(format!(
                        "axis {index}: regular axis has 0 bins"
                    )));
                }
                Ok(Self::Regular {
                    bins: *bins,
                    lower: *lower,
                    upper: *upper,
                    underflow: *underflow,
                    overflow: *overflow,
                    circular: *circular,
                    integer_lower: axis.integer_bounds().map(|(lo, _)| lo),
                })
            }
            hep_hist::AxisKind::Variable {
                edges,
                underflow,
                overflow,
                circular,
            } => Ok(Self::Variable {
                edges,
                underflow: *underflow,
                overflow: *overflow,
                circular: *circular,
            }),
            _ => Err(HistFillError::UnsupportedAxis {
                axis: index,
                kind: axis.type_name(),
            }),
        }
    }

    /// Maps `value` to its storage index along this axis, or `None` if `NaN` or dropped by
    /// disabled flow bins.
    #[inline]
    fn cell_index(&self, value: f64) -> Option<usize> {
        if value.is_nan() {
            return None;
        }
        match *self {
            Self::Regular {
                bins,
                lower,
                upper,
                underflow,
                overflow,
                circular,
                integer_lower,
            } => {
                // Normalize reversed axes (`upper < lower`, allowed by boost-histogram & hep-hist)
                // by negating bounds and value.
                let (v, lo, hi, int_lo) = if lower < upper {
                    (value, lower, upper, integer_lower)
                } else {
                    (-value, -lower, -upper, None)
                };

                if circular {
                    if !v.is_finite() {
                        return if v.is_sign_negative() {
                            underflow.then_some(0)
                        } else {
                            overflow.then_some(bins + underflow as usize)
                        };
                    }
                    let bin = wrap_regular_bin(bins, lo, hi, v, int_lo);
                    return Some(bin + underflow as usize);
                }

                if v < lo {
                    return underflow.then_some(0);
                }
                if v >= hi {
                    return overflow.then_some(bins + underflow as usize);
                }
                let bin = match int_lo {
                    Some(base) => {
                        let k = ((v - lo).floor() as usize).min(bins - 1);
                        let mut idx = k;
                        while idx + 1 < bins && v >= (base + (idx + 1) as i64) as f64 {
                            idx += 1;
                        }
                        while idx > 0 && v < (base + idx as i64) as f64 {
                            idx -= 1;
                        }
                        idx
                    }
                    None => regular_in_range_bin(bins, lo, hi, v),
                };
                Some(bin + underflow as usize)
            }
            Self::Variable {
                edges,
                underflow,
                overflow,
                circular,
            } => {
                let n_bins = edges.len() - 1;
                let lo = edges[0];
                let hi = edges[n_bins];

                if circular {
                    if !value.is_finite() {
                        return if value.is_sign_negative() {
                            underflow.then_some(0)
                        } else {
                            overflow.then_some(n_bins + underflow as usize)
                        };
                    }
                    let span = hi - lo;
                    let bin = if span.is_finite() {
                        let diff = value - lo;
                        let rem = if diff.is_finite() {
                            diff.rem_euclid(span)
                        } else {
                            (value.rem_euclid(span) - lo.rem_euclid(span)).rem_euclid(span)
                        };
                        let wrapped = lo + rem;
                        if rem >= span || wrapped >= hi {
                            n_bins - 1
                        } else {
                            edges
                                .partition_point(|&e| e <= wrapped)
                                .saturating_sub(1)
                                .min(n_bins - 1)
                        }
                    } else {
                        let half_span = 0.5 * hi - 0.5 * lo;
                        let rem = (0.5 * value - 0.5 * lo).rem_euclid(half_span);
                        let wrapped = 2.0 * (0.5 * lo + rem);
                        if rem >= half_span || wrapped >= hi {
                            n_bins - 1
                        } else {
                            edges
                                .partition_point(|&e| e <= wrapped)
                                .saturating_sub(1)
                                .min(n_bins - 1)
                        }
                    };
                    return Some(bin + underflow as usize);
                }

                if value < lo {
                    return underflow.then_some(0);
                }
                if value >= hi {
                    return overflow.then_some(n_bins + underflow as usize);
                }
                let bin = edges
                    .partition_point(|&e| e <= value)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                Some(bin + underflow as usize)
            }
        }
    }
}

/// Wraps a finite `value` modulo `(hi - lo)` into `[0..bins)` on a circular regular axis.
#[cfg(feature = "hist")]
#[inline]
fn wrap_regular_bin(bins: usize, lo: f64, hi: f64, value: f64, int_lo: Option<i64>) -> usize {
    let span = hi - lo;
    if span.is_finite() {
        let diff = value - lo;
        let rem = if diff.is_finite() {
            diff.rem_euclid(span)
        } else {
            (value.rem_euclid(span) - lo.rem_euclid(span)).rem_euclid(span)
        };
        if rem >= span {
            return bins - 1;
        }
        let wrapped = lo + rem;
        if wrapped >= hi {
            return bins - 1;
        }
        match int_lo {
            Some(base) => {
                let mut idx = ((wrapped - lo).floor() as usize).min(bins - 1);
                while idx + 1 < bins && wrapped >= (base + (idx + 1) as i64) as f64 {
                    idx += 1;
                }
                while idx > 0 && wrapped < (base + idx as i64) as f64 {
                    idx -= 1;
                }
                idx
            }
            None => regular_in_range_bin(bins, lo, hi, wrapped),
        }
    } else {
        let half_span = 0.5 * hi - 0.5 * lo;
        let rem = (0.5 * value - 0.5 * lo).rem_euclid(half_span);
        if rem >= half_span {
            return bins - 1;
        }
        let z = rem / half_span;
        ((z * bins as f64) as usize).min(bins - 1)
    }
}

/// Validates that `hist.storage` is compatible with `weighted` fills, upgrading `Storage::Empty`
/// into allocated zeroed storage on success. Never mutates `hist` on error.
#[cfg(feature = "hist")]
fn check_and_prepare_storage(
    hist: &mut hep_hist::Histogram,
    weighted: bool,
) -> Result<(), HistFillError> {
    let storage_type = hist.storage.storage_type();
    match storage_type {
        hep_hist::StorageType::Int => {
            if weighted {
                return Err(HistFillError::UnsupportedStorage {
                    storage: storage_type.name(),
                    reason: "weighted fill requires Double or Weighted storage",
                });
            }
        }
        hep_hist::StorageType::Double | hep_hist::StorageType::Weighted => {}
        hep_hist::StorageType::Mean | hep_hist::StorageType::WeightedMean => {
            return Err(HistFillError::UnsupportedStorage {
                storage: storage_type.name(),
                reason:
                    "profile storages (mean/weighted_mean) cannot be filled without sample values",
            });
        }
    }
    if let hep_hist::Storage::Empty(t) = hist.storage {
        let cells = hist.cells(true);
        hist.storage = hep_hist::Storage::zeros(t, cells);
    }
    Ok(())
}

/// Accumulates a stream of `(cell_index, weight)` fills into a prepared `hep_hist::Storage`.
#[cfg(feature = "hist")]
fn accumulate_cells(
    storage: &mut hep_hist::Storage,
    weights: Option<&[f64]>,
    mut cell_at: impl FnMut(usize) -> Option<usize>,
    len: usize,
) {
    match (storage, weights) {
        (hep_hist::Storage::Int { values }, None) => {
            for i in 0..len {
                if let Some(cell) = cell_at(i) {
                    values[cell] += 1;
                }
            }
        }
        (hep_hist::Storage::Double { values }, None) => {
            for i in 0..len {
                if let Some(cell) = cell_at(i) {
                    values[cell] += 1.0;
                }
            }
        }
        (hep_hist::Storage::Double { values }, Some(ws)) => {
            for (i, &w) in ws.iter().enumerate() {
                if let Some(cell) = cell_at(i) {
                    values[cell] += w;
                }
            }
        }
        (hep_hist::Storage::Weighted { values, variances }, None) => {
            for i in 0..len {
                if let Some(cell) = cell_at(i) {
                    values[cell] += 1.0;
                    variances[cell] += 1.0;
                }
            }
        }
        (hep_hist::Storage::Weighted { values, variances }, Some(ws)) => {
            for (i, &w) in ws.iter().enumerate() {
                if let Some(cell) = cell_at(i) {
                    values[cell] += w;
                    variances[cell] += w * w;
                }
            }
        }
        _ => unreachable!("storage validated and initialized by check_and_prepare_storage"),
    }
}

/// Fills a 1D [`hep_hist::Histogram`] whose axis is [`hep_hist::AxisKind::Regular`] or
/// [`hep_hist::AxisKind::Variable`].
///
/// Respects the axis's `underflow`, `overflow`, and `circular` flags. Supports `Int` (unweighted
/// only), `Double`, and `Weighted` storages; an `Empty` storage of one of those types is upgraded
/// to dense zeroed storage before filling. `NaN` values are ignored.
#[cfg(feature = "hist")]
pub fn fill_histogram_1d<F: Float>(
    hist: &mut hep_hist::Histogram,
    values: &[F],
    weights: Option<&[f64]>,
) -> Result<(), HistFillError> {
    hist.validate()
        .map_err(|e| HistFillError::InvalidHistogram(e.to_string()))?;
    if hist.axes.len() != 1 {
        return Err(HistFillError::AxisCountMismatch {
            expected: 1,
            actual: hist.axes.len(),
        });
    }
    if let Some(ws) = weights {
        if ws.len() != values.len() {
            return Err(HistFillError::LengthMismatch {
                expected: values.len(),
                actual: ws.len(),
            });
        }
    }
    // Validate axis before upgrading Empty storage so errors leave `hist` unmodified.
    let _ = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    check_and_prepare_storage(hist, weights.is_some())?;

    let axis = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let storage = &mut hist.storage;
    accumulate_cells(
        storage,
        weights,
        |i| axis.cell_index(values[i].to_f64()),
        values.len(),
    );
    Ok(())
}

/// Fills a 2D [`hep_hist::Histogram`] whose axes are [`hep_hist::AxisKind::Regular`] or
/// [`hep_hist::AxisKind::Variable`] (including mixed Regular × Variable histograms).
///
/// Respects each axis's `underflow`, `overflow`, and `circular` flags, using row-major indexing
/// (`ix * y_extent + iy`). Entries with `NaN` or dropped flow on either axis are ignored.
/// Supports `Int` (unweighted only), `Double`, `Weighted`, and `Empty` (auto-initialized)
/// storages.
#[cfg(feature = "hist")]
pub fn fill_histogram_2d<F: Float>(
    hist: &mut hep_hist::Histogram,
    x: &[F],
    y: &[F],
    weights: Option<&[f64]>,
) -> Result<(), HistFillError> {
    hist.validate()
        .map_err(|e| HistFillError::InvalidHistogram(e.to_string()))?;
    if hist.axes.len() != 2 {
        return Err(HistFillError::AxisCountMismatch {
            expected: 2,
            actual: hist.axes.len(),
        });
    }
    if x.len() != y.len() {
        return Err(HistFillError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    if let Some(ws) = weights {
        if ws.len() != x.len() {
            return Err(HistFillError::LengthMismatch {
                expected: x.len(),
                actual: ws.len(),
            });
        }
    }
    let _ = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let _ = ContinuousAxis::from_axis(&hist.axes[1], 1)?;
    check_and_prepare_storage(hist, weights.is_some())?;

    let y_extent = hist.axes[1].extent();
    let ax_x = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let ax_y = ContinuousAxis::from_axis(&hist.axes[1], 1)?;
    let storage = &mut hist.storage;
    accumulate_cells(
        storage,
        weights,
        |i| {
            let ix = ax_x.cell_index(x[i].to_f64())?;
            let iy = ax_y.cell_index(y[i].to_f64())?;
            Some(ix * y_extent + iy)
        },
        x.len(),
    );
    Ok(())
}

/// Fills a 1D [`hep_hist::Histogram`] with a [`hep_hist::AxisKind::CategoryInt`] axis.
///
/// Matches integer categories in their schema order (not requiring sorted categories). Values not
/// present in `categories` go into the trailing flow bin when `flow == true`, or are ignored when
/// `flow == false`.
#[cfg(feature = "hist")]
pub fn fill_histogram_category_int(
    hist: &mut hep_hist::Histogram,
    values: &[i64],
    weights: Option<&[f64]>,
) -> Result<(), HistFillError> {
    hist.validate()
        .map_err(|e| HistFillError::InvalidHistogram(e.to_string()))?;
    if hist.axes.len() != 1 {
        return Err(HistFillError::AxisCountMismatch {
            expected: 1,
            actual: hist.axes.len(),
        });
    }
    if let Some(ws) = weights {
        if ws.len() != values.len() {
            return Err(HistFillError::LengthMismatch {
                expected: values.len(),
                actual: ws.len(),
            });
        }
    }
    let (lookup, flow_bin) = match &hist.axes[0].kind {
        hep_hist::AxisKind::CategoryInt { categories, flow } => {
            let mut map = HashMap::with_capacity(categories.len());
            for (idx, &cat) in categories.iter().enumerate() {
                map.insert(cat, idx);
            }
            (map, flow.then_some(categories.len()))
        }
        _ => {
            return Err(HistFillError::UnsupportedAxis {
                axis: 0,
                kind: hist.axes[0].type_name(),
            });
        }
    };
    check_and_prepare_storage(hist, weights.is_some())?;

    accumulate_cells(
        &mut hist.storage,
        weights,
        |i| lookup.get(&values[i]).copied().or(flow_bin),
        values.len(),
    );
    Ok(())
}

/// Fills a 1D [`hep_hist::Histogram`] with a [`hep_hist::AxisKind::Boolean`] axis
/// (cell `0` for `false`, cell `1` for `true`).
#[cfg(feature = "hist")]
pub fn fill_histogram_bool(
    hist: &mut hep_hist::Histogram,
    values: &[bool],
    weights: Option<&[f64]>,
) -> Result<(), HistFillError> {
    hist.validate()
        .map_err(|e| HistFillError::InvalidHistogram(e.to_string()))?;
    if hist.axes.len() != 1 {
        return Err(HistFillError::AxisCountMismatch {
            expected: 1,
            actual: hist.axes.len(),
        });
    }
    if let Some(ws) = weights {
        if ws.len() != values.len() {
            return Err(HistFillError::LengthMismatch {
                expected: values.len(),
                actual: ws.len(),
            });
        }
    }
    if !matches!(hist.axes[0].kind, hep_hist::AxisKind::Boolean) {
        return Err(HistFillError::UnsupportedAxis {
            axis: 0,
            kind: hist.axes[0].type_name(),
        });
    }
    check_and_prepare_storage(hist, weights.is_some())?;

    accumulate_cells(
        &mut hist.storage,
        weights,
        |i| Some(usize::from(values[i])),
        values.len(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn searchsorted_matches_numpy_including_nan_and_duplicates() {
        let edges = [0.0, 1.0, 1.0, 2.0];
        let vals = [
            f64::NEG_INFINITY,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            5.0,
            f64::INFINITY,
            f64::NAN,
        ];
        assert_eq!(
            searchsorted_left(&edges, &vals),
            vec![0, 0, 0, 0, 1, 1, 3, 3, 4, 4, 4]
        );
        assert_eq!(
            searchsorted_right(&edges, &vals),
            vec![0, 0, 1, 1, 1, 3, 3, 4, 4, 4, 4]
        );
        // f32 inputs widen losslessly.
        assert_eq!(
            searchsorted_left(&edges, &[0.0_f32, 1.0, f32::NAN]),
            vec![0, 1, 4]
        );
        assert_eq!(searchsorted_left(&[], &[1.0_f64, f64::NAN]), vec![0, 0]);
    }

    #[test]
    fn bin_index_regular_handles_boundaries_and_precision() {
        // Exact precision test where naive (0.21 / 0.7) * 10 = 2.9999999999999996 would mis-bin.
        for i in 0..10 {
            let edge = regular_edge(10, 0.0, 0.7, i);
            assert_eq!(
                bin_index_regular(10, 0.0, 0.7, edge),
                Some(i + 1),
                "edge {i}"
            );
            assert_eq!(
                bin_index_regular(10, 0.0, 0.7, edge.next_down()),
                Some(i),
                "below edge {i}"
            );
        }
        assert_eq!(bin_index_regular(10, 0.0, 0.7, 0.7), Some(11));
        assert_eq!(
            bin_index_regular(10, 0.0, 0.7, 0.7_f64.next_down()),
            Some(10)
        );
        assert_eq!(
            bin_index_regular(10, 0.0, 0.7, 0.0_f64.next_down()),
            Some(0)
        );
        assert_eq!(bin_index_regular(10, 0.0, 0.7, f64::NEG_INFINITY), Some(0));
        assert_eq!(bin_index_regular(10, 0.0, 0.7, f64::INFINITY), Some(11));
        assert_eq!(bin_index_regular(10, 0.0, 0.7, f64::NAN), None);

        // Huge span where upper - lower overflows f64::MAX.
        assert_eq!(bin_index_regular(4, -1e308, 1e308, -0.5e308), Some(2));
        assert_eq!(bin_index_regular(4, -1e308, 1e308, 0.0), Some(3));
        assert_eq!(bin_index_regular(4, -1e308, 1e308, 1e308), Some(5));
        assert_eq!(
            bin_index_regular(4, -1e308, 1e308, (1e308_f64).next_down()),
            Some(4)
        );
    }

    #[test]
    fn zero_dep_1d_multi_weight_and_2d_fills() {
        // 1D regular unweighted + streaming accumulation
        let mut counts = vec![0i64; 5]; // 3 bins + underflow + overflow
        fill_1d_regular(
            3,
            0.0,
            3.0,
            &[-1.0_f32, 0.0, 0.9, 1.0, 2.9, 3.0, f32::NAN],
            &mut counts,
        );
        fill_1d_regular(3, 0.0, 3.0, &[1.5_f64], &mut counts);
        assert_eq!(counts, vec![1, 2, 2, 1, 1]);

        // 1D variable unweighted
        let edges = [0.0, 10.0, 30.0, 100.0];
        let mut vcounts = vec![0i64; 5];
        fill_1d_variable(
            &edges,
            &[-5.0, 0.0, 9.9, 10.0, 50.0, 100.0, f64::NAN],
            &mut vcounts,
        );
        assert_eq!(vcounts, vec![1, 2, 1, 1, 1]);

        // 1D weighted regular & variable
        let mut sumw = vec![0.0; 5];
        let mut sumw2 = vec![0.0; 5];
        fill_weighted_1d_regular(
            3,
            0.0,
            3.0,
            &[-0.1, 0.5, 0.7, 3.0, f64::NAN],
            &[2.0, 1.5, -0.5, 4.0, 99.0],
            &mut sumw,
            &mut sumw2,
        );
        assert_eq!(sumw, vec![2.0, 1.0, 0.0, 0.0, 4.0]);
        assert_eq!(sumw2, vec![4.0, 2.5, 0.0, 0.0, 16.0]);

        let mut vsumw = vec![0.0; 5];
        let mut vsumw2 = vec![0.0; 5];
        fill_weighted_1d_variable(
            &edges,
            &[5.0, 20.0, 25.0],
            &[1.0, 2.0, 3.0],
            &mut vsumw,
            &mut vsumw2,
        );
        assert_eq!(vsumw, vec![0.0, 1.0, 5.0, 0.0, 0.0]);
        assert_eq!(vsumw2, vec![0.0, 1.0, 13.0, 0.0, 0.0]);

        // Multi-weight regular & variable
        let vals = [0.5_f32, 1.5, 1.8, f32::NAN];
        let w_nom = [1.0, 2.0, 3.0, 10.0];
        let w_up = [1.1, 2.2, 3.3, 11.0];
        let mut mw_sw = vec![vec![0.0; 4]; 2];
        let mut mw_sw2 = vec![vec![0.0; 4]; 2];
        fill_multi_weight_1d_regular(
            2,
            0.0,
            2.0,
            &vals,
            &[&w_nom, &w_up],
            &mut mw_sw,
            &mut mw_sw2,
        );
        assert_eq!(mw_sw[0], vec![0.0, 1.0, 5.0, 0.0]);
        assert_eq!(mw_sw2[0], vec![0.0, 1.0, 13.0, 0.0]);
        assert!((mw_sw[1][2] - 5.5).abs() < 1e-12);
        assert!((mw_sw2[1][2] - (2.2 * 2.2 + 3.3 * 3.3)).abs() < 1e-12);

        let mut vmw_sw = vec![vec![0.0; 4]; 2];
        let mut vmw_sw2 = vec![vec![0.0; 4]; 2];
        fill_multi_weight_1d_variable(
            &[0.0, 1.0, 2.0],
            &vals,
            &[&w_nom, &w_up],
            &mut vmw_sw,
            &mut vmw_sw2,
        );
        assert_eq!(vmw_sw, mw_sw);
        assert_eq!(vmw_sw2, mw_sw2);

        // 2D regular & variable: 2x2 bins => 4x4 flow=True cells (row-major)
        let mut sw2d = vec![0.0; 16];
        let mut sw2d_sq = vec![0.0; 16];
        fill_weighted_2d_regular(
            2,
            0.0,
            2.0,
            2,
            0.0,
            2.0,
            &[-1.0, 0.5, 1.5, 2.0, f64::NAN],
            &[0.5, 1.5, 0.5, 2.5, 0.5],
            Some(&[1.0, 2.0, 3.0, 4.0, 100.0]),
            &mut sw2d,
            &mut sw2d_sq,
        );
        // (-1, 0.5) -> (0, 1) -> cell 1
        // (0.5, 1.5) -> (1, 2) -> cell 6
        // (1.5, 0.5) -> (2, 1) -> cell 9
        // (2.0, 2.5) -> (3, 3) -> cell 15
        assert_eq!(sw2d[1], 1.0);
        assert_eq!(sw2d[6], 2.0);
        assert_eq!(sw2d[9], 3.0);
        assert_eq!(sw2d[15], 4.0);
        assert_eq!(sw2d_sq[6], 4.0);
        assert_eq!(sw2d_sq[9], 9.0);
        assert_eq!(sw2d.iter().sum::<f64>(), 10.0);

        let mut vsw2d = vec![0.0; 16];
        let mut vsw2d_sq = vec![0.0; 16];
        fill_weighted_2d_variable(
            &[0.0, 1.0, 2.0],
            &[0.0, 1.0, 2.0],
            &[-1.0, 0.5, 1.5, 2.0, f64::NAN],
            &[0.5, 1.5, 0.5, 2.5, 0.5],
            None,
            &mut vsw2d,
            &mut vsw2d_sq,
        );
        assert_eq!(vsw2d[1], 1.0);
        assert_eq!(vsw2d[6], 1.0);
        assert_eq!(vsw2d[9], 1.0);
        assert_eq!(vsw2d[15], 1.0);
        assert_eq!(vsw2d, vsw2d_sq);
    }

    #[cfg(feature = "hist")]
    mod hep_hist_tests {
        use super::*;
        use hep_hist::{json, zip, Axis, AxisKind, Histogram, Storage, StorageType};
        use std::io::Cursor;

        #[test]
        fn fill_1d_regular_variable_flow_flags_and_circular() {
            // Regular with flow bins disabled
            let axis_no_flow = Axis::new(AxisKind::Regular {
                bins: 3,
                lower: 0.0,
                upper: 3.0,
                underflow: false,
                overflow: false,
                circular: false,
            });
            let mut h = Histogram::zeros(vec![axis_no_flow], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h, &[-5.0, 0.0, 1.2, 2.9, 3.0, f64::NAN], None).unwrap();
            assert_eq!(h.values(true), vec![1.0, 1.0, 1.0]);

            // Circular phi axis [-pi, pi) with no flow bins
            let pi = std::f64::consts::PI;
            let phi_axis = Axis::new(AxisKind::Regular {
                bins: 4,
                lower: -pi,
                upper: pi,
                underflow: false,
                overflow: false,
                circular: true,
            });
            let mut h_phi = Histogram::zeros(vec![phi_axis], StorageType::Double).unwrap();
            // (-pi).next_down() wraps to last bin (bin 3); +pi wraps to bin 0; 3*pi/2 wraps to -pi/2 (bin 1)
            fill_histogram_1d(
                &mut h_phi,
                &[
                    (-pi).next_down(),
                    pi,
                    1.5 * pi,
                    -0.25 * pi,
                    f64::INFINITY,
                    f64::NAN,
                ],
                Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            )
            .unwrap();
            // Bins: [-pi, -pi/2), [-pi/2, 0), [0, pi/2), [pi/2, pi)
            // pi -> -pi (bin 0, +2), 1.5*pi -> -0.5*pi (bin 1, +3), -0.25*pi (bin 1, +4), (-pi).next_down() -> bin 3 (+1)
            assert_eq!(h_phi.values(true), vec![2.0, 7.0, 0.0, 1.0]);

            // Tiny negative offset below 0.0 where (-1e-20_f64).rem_euclid(1.0) == 1.0 rounds to span
            let unit_circ = Axis::new(AxisKind::Regular {
                bins: 4,
                lower: 0.0,
                upper: 1.0,
                underflow: false,
                overflow: false,
                circular: true,
            });
            let mut h_unit = Histogram::zeros(vec![unit_circ], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h_unit, &[-1e-20, 0.0, 1.0, 1.75], None).unwrap();
            // -1e-20 -> bin 3, 0.0 -> bin 0, 1.0 -> bin 0, 1.75 -> bin 3
            assert_eq!(h_unit.values(true), vec![2.0, 0.0, 0.0, 2.0]);

            // Integer regular axis & reversed regular axis (upper < lower, allowed by boost-histogram)
            let mut h_int_axis =
                Histogram::zeros(vec![Axis::integer(-2, 2)], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h_int_axis, &[-3.0, -2.0, -0.5, 1.9, 2.0], None).unwrap();
            // underflow: -3, bin[-2,-1): -2, bin[-1,0): -0.5, bin[0,1): none, bin[1,2): 1.9, overflow: 2
            assert_eq!(h_int_axis.values(true), vec![1.0, 1.0, 1.0, 0.0, 1.0, 1.0]);

            let rev_axis = Axis::new(AxisKind::Regular {
                bins: 2,
                lower: 10.0,
                upper: 0.0,
                underflow: true,
                overflow: true,
                circular: false,
            });
            let mut h_rev = Histogram::zeros(vec![rev_axis], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h_rev, &[11.0, 10.0, 7.0, 5.0, 0.0, -1.0], None).unwrap();
            // underflow (>10): 11; bin0 (10..5]: 10, 7; bin1 (5..0]: 5; overflow (<=0): 0, -1
            assert_eq!(h_rev.values(true), vec![1.0, 2.0, 1.0, 2.0]);

            // Variable circular axis with flow bins enabled (for +-inf)
            let var_circ = Axis::new(AxisKind::Variable {
                edges: vec![0.0, 1.0, 4.0],
                underflow: true,
                overflow: true,
                circular: true,
            });
            let mut h_vc = Histogram::zeros(vec![var_circ], StorageType::Weighted).unwrap();
            fill_histogram_1d(
                &mut h_vc,
                &[f64::NEG_INFINITY, -0.5, 4.5, f64::INFINITY],
                Some(&[1.0, 2.0, 3.0, 4.0]),
            )
            .unwrap();
            // -0.5 wraps to 3.5 (bin 1 -> cell 2), 4.5 wraps to 0.5 (bin 0 -> cell 1)
            assert_eq!(h_vc.values(true), vec![1.0, 3.0, 2.0, 4.0]);
            assert_eq!(h_vc.variances(true).unwrap(), vec![1.0, 9.0, 4.0, 16.0]);
        }

        #[test]
        fn fill_2d_mixed_axes_and_empty_storage_upgrade() {
            // Empty(Weighted) storage automatically upgrades to dense zeros on fill!
            let mut h = Histogram::new(
                vec![
                    Axis::regular(2, 0.0, 2.0),
                    Axis::new(AxisKind::Variable {
                        edges: vec![0.0, 10.0, 50.0],
                        underflow: false,
                        overflow: true,
                        circular: false,
                    }),
                ],
                Storage::Empty(StorageType::Weighted),
            )
            .unwrap();
            // x extent = 4 (underflow, 0, 1, overflow); y extent = 3 (0, 1, overflow)
            fill_histogram_2d(
                &mut h,
                &[-1.0_f32, 0.5, 1.5, 1.5, 2.5],
                &[5.0_f32, 20.0, -5.0, 60.0, 5.0],
                Some(&[1.0, 2.0, 9.0, 3.0, 4.0]),
            )
            .unwrap();
            // (-1, 5) -> ix=0, iy=0 -> cell 0 (+1)
            // (0.5, 20) -> ix=1, iy=1 -> cell 4 (+2)
            // (1.5, -5) -> y underflow disabled -> dropped!
            // (1.5, 60) -> ix=2, iy=2 -> cell 8 (+3)
            // (2.5, 5) -> ix=3, iy=0 -> cell 9 (+4)
            let vals = h.values(true);
            let vars = h.variances(true).unwrap();
            assert_eq!(vals[h.position(&[0, 0], true).unwrap()], 1.0);
            assert_eq!(vals[h.position(&[1, 1], true).unwrap()], 2.0);
            assert_eq!(vals[h.position(&[2, 2], true).unwrap()], 3.0);
            assert_eq!(vals[h.position(&[3, 0], true).unwrap()], 4.0);
            assert_eq!(vars[h.position(&[2, 2], true).unwrap()], 9.0);
            assert_eq!(vals.iter().sum::<f64>(), 10.0);
        }

        #[test]
        fn fill_category_int_and_bool() {
            // Unsorted category_int with flow enabled
            let mut h_cat = Histogram::zeros(
                vec![Axis::category_int([211, -13, 13])],
                StorageType::Weighted,
            )
            .unwrap();
            fill_histogram_category_int(
                &mut h_cat,
                &[13, -13, 211, 22, 13],
                Some(&[1.0, 2.0, 3.0, 4.0, 5.0]),
            )
            .unwrap();
            // [211: 3.0, -13: 2.0, 13: 6.0, flow(22): 4.0]
            assert_eq!(h_cat.values(true), vec![3.0, 2.0, 6.0, 4.0]);
            assert_eq!(h_cat.variances(true).unwrap(), vec![9.0, 4.0, 26.0, 16.0]);

            // CategoryInt without flow drops unknown categories
            let mut h_noflow = Histogram::zeros(
                vec![Axis::new(AxisKind::CategoryInt {
                    categories: vec![1, 2],
                    flow: false,
                })],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_category_int(&mut h_noflow, &[1, 99, 2, 1], None).unwrap();
            assert_eq!(h_noflow.values(true), vec![2.0, 1.0]);

            // Boolean axis
            let mut h_bool =
                Histogram::zeros(vec![Axis::boolean()], StorageType::Weighted).unwrap();
            fill_histogram_bool(
                &mut h_bool,
                &[false, true, true, false],
                Some(&[0.5, 2.0, 3.0, 1.5]),
            )
            .unwrap();
            assert_eq!(h_bool.values(true), vec![2.0, 5.0]);
            assert_eq!(h_bool.variances(true).unwrap(), vec![2.5, 13.0]);
        }

        #[test]
        fn error_cases_do_not_mutate_histogram() {
            let mut h_int = Histogram::new(
                vec![Axis::regular(3, 0.0, 3.0)],
                Storage::Empty(StorageType::Int),
            )
            .unwrap();
            let err = fill_histogram_1d(&mut h_int, &[1.0], Some(&[2.0])).unwrap_err();
            assert!(matches!(err, HistFillError::UnsupportedStorage { .. }));
            // Storage was not upgraded on error!
            assert_eq!(h_int.storage, Storage::Empty(StorageType::Int));

            let mut h_mean =
                Histogram::zeros(vec![Axis::regular(2, 0.0, 2.0)], StorageType::Mean).unwrap();
            assert!(matches!(
                fill_histogram_1d(&mut h_mean, &[0.5], None),
                Err(HistFillError::UnsupportedStorage { .. })
            ));

            assert!(matches!(
                fill_histogram_2d(&mut h_int, &[1.0], &[1.0], None),
                Err(HistFillError::AxisCountMismatch {
                    expected: 2,
                    actual: 1
                })
            ));

            assert!(matches!(
                fill_histogram_bool(&mut h_int, &[true], None),
                Err(HistFillError::UnsupportedAxis {
                    axis: 0,
                    kind: "regular"
                })
            ));

            let mut h_bool = Histogram::zeros(vec![Axis::boolean()], StorageType::Double).unwrap();
            assert!(matches!(
                fill_histogram_bool(&mut h_bool, &[true, false], Some(&[1.0])),
                Err(HistFillError::LengthMismatch {
                    expected: 2,
                    actual: 1
                })
            ));
        }

        #[test]
        fn round_trip_filled_histogram_through_json_and_zip() {
            let mut h = Histogram::zeros(
                vec![
                    Axis::regular(5, 0.0, 100.0).with_metadata("name", "pt"),
                    Axis::variable([0.0, 1.2, 2.4]).with_metadata("name", "abs_eta"),
                ],
                StorageType::Weighted,
            )
            .unwrap()
            .with_metadata("label", "ttbar jets");

            fill_histogram_2d(
                &mut h,
                &[10.0_f32, 25.0, 55.0, 120.0],
                &[0.3_f32, 1.5, 0.8, 2.0],
                Some(&[1.25, 0.75, 2.0, 0.5]),
            )
            .unwrap();

            // JSON round-trip
            let json_text = json::to_string(&h).unwrap();
            let from_json = json::from_str(&json_text).unwrap();
            assert_eq!(from_json, h);

            // Zip round-trip
            let bytes = zip::write(Cursor::new(Vec::new()), [("jets_pt_eta", &h)])
                .unwrap()
                .into_inner();
            let from_zip = zip::read(Cursor::new(bytes)).unwrap();
            assert_eq!(from_zip["jets_pt_eta"], h);
        }
    }
}
