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
//! for [`hep_hist::Histogram`] that respect every `AxisKind` flow and circularity flag across
//! `Regular` (including `Integer`), `Variable`, `CategoryStr`, `CategoryInt`, and `Boolean` axes
//! as well as `Int`, `Double`, `Weighted`, `Mean`, `WeightedMean`, and `Empty` storages. Enabling
//! both `hist` and `rayon` additionally exposes deterministic chunked parallel fill helpers
//! ([`fill_histogram_1d_par`], [`fill_histogram_2d_par`]) backed by [`hep_hist::Histogram::merge`].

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
    /// `Int` or `Mean` storage, count fills into profile `Mean`/`WeightedMean` storages without
    /// sample values, or profile fills into `Int`/`Double`/`Weighted` storages).
    UnsupportedStorage {
        /// Schema type name of the storage.
        storage: &'static str,
        /// Explanation of why the storage cannot be filled.
        reason: &'static str,
    },
    /// Input coordinate, sample, or weight slices have mismatched lengths.
    LengthMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// The histogram failed [`hep_hist::Histogram::validate`], failed [`hep_hist::Histogram::merge`]
    /// (for example on `i64` count overflow), or has an invalid zero-bin regular axis.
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
                let integer_lower = axis.integer_bounds().map(|(lo, _)| lo);
                if *bins == 0 && integer_lower.is_none() {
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
                    integer_lower,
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
                // Valid zero-bin `Integer(k, k)` axis (`lower == upper`): no interior bins,
                // route strictly below `lower` to underflow and `>= lower` to overflow.
                if bins == 0 {
                    return if value < lower {
                        underflow.then_some(0)
                    } else {
                        overflow.then_some(underflow as usize)
                    };
                }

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

/// Upgrades [`hep_hist::Storage::Empty`] into dense zeroed storage in place; dense storages are
/// left untouched.
#[cfg(feature = "hist")]
fn ensure_dense_storage(hist: &mut hep_hist::Histogram) {
    if hist.storage.is_empty() {
        let cells = hist.cells(true);
        let placeholder = hep_hist::Storage::Empty(hist.storage.storage_type());
        let empty = std::mem::replace(&mut hist.storage, placeholder);
        hist.storage = empty.into_dense(cells);
    }
}

/// Validates that `storage_type` accepts count/weighted histogram fills.
#[cfg(feature = "hist")]
fn check_storage_for_counts(
    storage_type: hep_hist::StorageType,
    weighted: bool,
) -> Result<(), HistFillError> {
    match storage_type {
        hep_hist::StorageType::Int => {
            if weighted {
                return Err(HistFillError::UnsupportedStorage {
                    storage: storage_type.name(),
                    reason: "weighted fill requires Double or Weighted storage",
                });
            }
            Ok(())
        }
        hep_hist::StorageType::Double | hep_hist::StorageType::Weighted => Ok(()),
        hep_hist::StorageType::Mean | hep_hist::StorageType::WeightedMean => {
            Err(HistFillError::UnsupportedStorage {
                storage: storage_type.name(),
                reason:
                    "profile storages (mean/weighted_mean) cannot be filled without sample values",
            })
        }
    }
}

/// Validates that `hist.storage` is compatible with `weighted` fills, upgrading `Storage::Empty`
/// into allocated zeroed storage on success. Never mutates `hist` on error.
#[cfg(feature = "hist")]
fn check_and_prepare_storage(
    hist: &mut hep_hist::Histogram,
    weighted: bool,
) -> Result<(), HistFillError> {
    check_storage_for_counts(hist.storage.storage_type(), weighted)?;
    ensure_dense_storage(hist);
    Ok(())
}

/// Validates that `storage_type` accepts profile (`Mean`/`WeightedMean`) fills.
#[cfg(feature = "hist")]
fn check_storage_for_profile(
    storage_type: hep_hist::StorageType,
    weighted: bool,
) -> Result<(), HistFillError> {
    match storage_type {
        hep_hist::StorageType::Mean => {
            if weighted {
                return Err(HistFillError::UnsupportedStorage {
                    storage: storage_type.name(),
                    reason: "weighted profile fill requires WeightedMean storage",
                });
            }
            Ok(())
        }
        hep_hist::StorageType::WeightedMean => Ok(()),
        hep_hist::StorageType::Int
        | hep_hist::StorageType::Double
        | hep_hist::StorageType::Weighted => Err(HistFillError::UnsupportedStorage {
            storage: storage_type.name(),
            reason: "profile fill requires Mean or WeightedMean storage",
        }),
    }
}

/// Validates that `hist.storage` is compatible with profile fills, upgrading `Storage::Empty`
/// into allocated zeroed storage on success. Never mutates `hist` on error.
#[cfg(feature = "hist")]
fn check_and_prepare_profile_storage(
    hist: &mut hep_hist::Histogram,
    weighted: bool,
) -> Result<(), HistFillError> {
    check_storage_for_profile(hist.storage.storage_type(), weighted)?;
    ensure_dense_storage(hist);
    Ok(())
}

/// Reliability-weights variance denominator `(w * w - w2) / w` (with overflow fallback `w - w2 / w`),
/// matching `hep-hist::Histogram::merge` and `boost-histogram` so single-fill non-dyadic weights
/// yield exact `0.0` (and therefore `NaN` variance).
#[cfg(feature = "hist")]
#[inline]
fn wm_denom(w: f64, w2: f64) -> f64 {
    if w == 0.0 {
        0.0
    } else {
        let ww = w * w;
        if ww.is_finite() {
            (ww - w2) / w
        } else {
            w - w2 / w
        }
    }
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

#[cfg(feature = "hist")]
#[inline]
fn update_mean_cell(count: &mut f64, mean: &mut f64, m2: &mut f64, y: f64) {
    if *count == 0.0 {
        *count = 1.0;
        *mean = y;
        *m2 = 0.0;
    } else {
        let n_new = *count + 1.0;
        let delta = y - *mean;
        let mean_new = *mean + delta / n_new;
        let delta2 = y - mean_new;
        *count = n_new;
        *mean = mean_new;
        *m2 += delta * delta2;
    }
}

#[cfg(feature = "hist")]
#[inline]
fn finalize_mean_variance(n: f64, m2: f64) -> f64 {
    if n == 0.0 {
        0.0
    } else if n > 1.0 {
        m2 / (n - 1.0)
    } else {
        f64::NAN
    }
}

#[cfg(feature = "hist")]
#[inline]
fn update_weighted_mean_cell(
    w: &mut f64,
    w2: &mut f64,
    mean: &mut f64,
    m2: &mut f64,
    y: f64,
    wi: f64,
) {
    if *w == 0.0 && *w2 == 0.0 {
        *w = wi;
        *w2 = wi * wi;
        *mean = y;
        *m2 = 0.0;
    } else {
        let w_new = *w + wi;
        let w2_new = *w2 + wi * wi;
        *w = w_new;
        *w2 = w2_new;
        if w_new != 0.0 {
            let delta = y - *mean;
            let mean_new = *mean + (wi / w_new) * delta;
            let delta2 = y - mean_new;
            *mean = mean_new;
            *m2 += wi * delta * delta2;
        } else {
            *mean = 0.0;
            *m2 = 0.0;
        }
    }
}

#[cfg(feature = "hist")]
#[inline]
fn finalize_weighted_mean_variance(w: f64, w2: f64, m2: f64) -> f64 {
    let d = wm_denom(w, w2);
    if d > 0.0 && d.is_finite() {
        m2 / d
    } else {
        f64::NAN
    }
}

/// Accumulates a stream of `(cell_index, sample, optional_weight)` fills into a prepared
/// `Mean` or `WeightedMean` storage using numerically stable Welford / West updates.
///
/// Untouched cells retain their exact prior values and variances.
#[cfg(feature = "hist")]
fn accumulate_profile_cells<S: Float>(
    storage: &mut hep_hist::Storage,
    samples: &[S],
    weights: Option<&[f64]>,
    mut cell_at: impl FnMut(usize) -> Option<usize>,
) {
    let len = samples.len();
    if len == 0 {
        return;
    }
    match (storage, weights) {
        (
            hep_hist::Storage::Mean {
                counts,
                values,
                variances,
            },
            None,
        ) => {
            let cells = counts.len();
            if len.saturating_mul(4) >= cells {
                let mut m2 = vec![0.0; cells];
                let mut touched = vec![false; cells];
                for (i, &raw_sample) in samples.iter().enumerate() {
                    if let Some(cell) = cell_at(i) {
                        if !touched[cell] {
                            touched[cell] = true;
                            let n_old = counts[cell];
                            let v_old = variances[cell];
                            m2[cell] = if n_old > 1.0 && v_old.is_finite() {
                                v_old * (n_old - 1.0)
                            } else {
                                0.0
                            };
                        }
                        update_mean_cell(
                            &mut counts[cell],
                            &mut values[cell],
                            &mut m2[cell],
                            raw_sample.to_f64(),
                        );
                    }
                }
                for cell in 0..cells {
                    if touched[cell] {
                        variances[cell] = finalize_mean_variance(counts[cell], m2[cell]);
                    }
                }
            } else {
                let mut touched_m2: HashMap<usize, f64> = HashMap::new();
                for (i, &raw_sample) in samples.iter().enumerate() {
                    if let Some(cell) = cell_at(i) {
                        let m2_entry = touched_m2.entry(cell).or_insert_with(|| {
                            let n_old = counts[cell];
                            let v_old = variances[cell];
                            if n_old > 1.0 && v_old.is_finite() {
                                v_old * (n_old - 1.0)
                            } else {
                                0.0
                            }
                        });
                        update_mean_cell(
                            &mut counts[cell],
                            &mut values[cell],
                            m2_entry,
                            raw_sample.to_f64(),
                        );
                    }
                }
                for (cell, m2_val) in touched_m2 {
                    variances[cell] = finalize_mean_variance(counts[cell], m2_val);
                }
            }
        }
        (
            hep_hist::Storage::WeightedMean {
                sum_of_weights,
                sum_of_weights_squared,
                values,
                variances,
            },
            ws,
        ) => {
            let cells = sum_of_weights.len();
            if len.saturating_mul(4) >= cells {
                let mut m2 = vec![0.0; cells];
                let mut touched = vec![false; cells];
                for (i, &raw_sample) in samples.iter().enumerate() {
                    let wi = ws.map_or(1.0, |w| w[i]);
                    if wi == 0.0 {
                        continue;
                    }
                    if let Some(cell) = cell_at(i) {
                        if !touched[cell] {
                            touched[cell] = true;
                            let d_old =
                                wm_denom(sum_of_weights[cell], sum_of_weights_squared[cell]);
                            let v_old = variances[cell];
                            m2[cell] = if d_old > 0.0 && d_old.is_finite() && v_old.is_finite() {
                                v_old * d_old
                            } else {
                                0.0
                            };
                        }
                        update_weighted_mean_cell(
                            &mut sum_of_weights[cell],
                            &mut sum_of_weights_squared[cell],
                            &mut values[cell],
                            &mut m2[cell],
                            raw_sample.to_f64(),
                            wi,
                        );
                    }
                }
                for cell in 0..cells {
                    if touched[cell] {
                        variances[cell] = finalize_weighted_mean_variance(
                            sum_of_weights[cell],
                            sum_of_weights_squared[cell],
                            m2[cell],
                        );
                    }
                }
            } else {
                let mut touched_m2: HashMap<usize, f64> = HashMap::new();
                for (i, &raw_sample) in samples.iter().enumerate() {
                    let wi = ws.map_or(1.0, |w| w[i]);
                    if wi == 0.0 {
                        continue;
                    }
                    if let Some(cell) = cell_at(i) {
                        let m2_entry = touched_m2.entry(cell).or_insert_with(|| {
                            let d_old =
                                wm_denom(sum_of_weights[cell], sum_of_weights_squared[cell]);
                            let v_old = variances[cell];
                            if d_old > 0.0 && d_old.is_finite() && v_old.is_finite() {
                                v_old * d_old
                            } else {
                                0.0
                            }
                        });
                        update_weighted_mean_cell(
                            &mut sum_of_weights[cell],
                            &mut sum_of_weights_squared[cell],
                            &mut values[cell],
                            m2_entry,
                            raw_sample.to_f64(),
                            wi,
                        );
                    }
                }
                for (cell, m2_val) in touched_m2 {
                    variances[cell] = finalize_weighted_mean_variance(
                        sum_of_weights[cell],
                        sum_of_weights_squared[cell],
                        m2_val,
                    );
                }
            }
        }
        _ => unreachable!("storage validated and initialized by check_and_prepare_profile_storage"),
    }
}

/// Fills a 1D [`hep_hist::Histogram`] whose axis is [`hep_hist::AxisKind::Regular`] (including
/// `Integer`) or [`hep_hist::AxisKind::Variable`].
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

/// Fills a 2D [`hep_hist::Histogram`] whose axes are [`hep_hist::AxisKind::Regular`] (including
/// `Integer`) or [`hep_hist::AxisKind::Variable`] (including mixed Regular × Variable histograms).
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

/// Fills a 1D [`hep_hist::Histogram`] with a [`hep_hist::AxisKind::CategoryStr`] axis.
///
/// Matches string categories in their schema order. Values not present in `categories` go into
/// the trailing flow bin when `flow == true`, or are ignored when `flow == false`. Accepts any
/// slice of string-like items (`&[&str]`, `&[String]`, etc.).
#[cfg(feature = "hist")]
pub fn fill_histogram_category_str<S: AsRef<str>>(
    hist: &mut hep_hist::Histogram,
    values: &[S],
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
    if !matches!(hist.axes[0].kind, hep_hist::AxisKind::CategoryStr { .. }) {
        return Err(HistFillError::UnsupportedAxis {
            axis: 0,
            kind: hist.axes[0].type_name(),
        });
    }
    check_and_prepare_storage(hist, weights.is_some())?;

    let hep_hist::AxisKind::CategoryStr { categories, flow } = &hist.axes[0].kind else {
        unreachable!("axis kind checked above");
    };
    let mut lookup: HashMap<&str, usize> = HashMap::with_capacity(categories.len());
    for (idx, cat) in categories.iter().enumerate() {
        lookup.insert(cat.as_str(), idx);
    }
    let flow_bin = flow.then_some(categories.len());
    let storage = &mut hist.storage;
    accumulate_cells(
        storage,
        weights,
        |i| lookup.get(values[i].as_ref()).copied().or(flow_bin),
        values.len(),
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

/// Fills a 1D profile [`hep_hist::Histogram`] (`Mean` or `WeightedMean` storage) whose axis is
/// [`hep_hist::AxisKind::Regular`] (including `Integer`) or [`hep_hist::AxisKind::Variable`].
///
/// Uses numerically stable Welford / West online updates matching [`hep_hist::Histogram::merge`]
/// and `boost-histogram`:
/// - `Mean` storage accepts unweighted fills (`weights == None`) and stores sample variance
///   `M2 / (n - 1)` (`NaN` for 1-fill cells, `0.0` for empty cells).
/// - `WeightedMean` storage accepts weighted (`weights == Some(_)`) or unweighted (`weights == None`,
///   unit weight `1.0`) fills and stores reliability-weighted sample variance `M2 / ((W^2 - W2) / W)`
///   (`NaN` when the denominator is non-positive, including empty and single-fill cells).
/// - `Empty(Mean)` and `Empty(WeightedMean)` storages are automatically upgraded to dense storage.
/// - Entries with `NaN` coordinate or dropped flow are ignored; streaming across multiple calls
///   accumulates cleanly onto existing bin statistics.
#[cfg(feature = "hist")]
pub fn fill_profile_1d<F: Float, S: Float>(
    hist: &mut hep_hist::Histogram,
    values: &[F],
    samples: &[S],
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
    if samples.len() != values.len() {
        return Err(HistFillError::LengthMismatch {
            expected: values.len(),
            actual: samples.len(),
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
    let _ = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    check_and_prepare_profile_storage(hist, weights.is_some())?;

    let axis = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let storage = &mut hist.storage;
    accumulate_profile_cells(storage, samples, weights, |i| {
        axis.cell_index(values[i].to_f64())
    });
    Ok(())
}

/// Fills a 2D profile [`hep_hist::Histogram`] (`Mean` or `WeightedMean` storage) whose axes are
/// [`hep_hist::AxisKind::Regular`] (including `Integer`) or [`hep_hist::AxisKind::Variable`].
///
/// Uses row-major cell indexing (`ix * y_extent + iy`) and numerically stable Welford / West
/// online updates matching [`hep_hist::Histogram::merge`] and `boost-histogram`. Entries with
/// `NaN` or dropped flow on either axis are ignored; `Empty(Mean)` and `Empty(WeightedMean)`
/// storages are automatically upgraded to dense storage.
#[cfg(feature = "hist")]
pub fn fill_profile_2d<F: Float, S: Float>(
    hist: &mut hep_hist::Histogram,
    x: &[F],
    y: &[F],
    samples: &[S],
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
    if samples.len() != x.len() {
        return Err(HistFillError::LengthMismatch {
            expected: x.len(),
            actual: samples.len(),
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
    check_and_prepare_profile_storage(hist, weights.is_some())?;

    let y_extent = hist.axes[1].extent();
    let ax_x = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let ax_y = ContinuousAxis::from_axis(&hist.axes[1], 1)?;
    let storage = &mut hist.storage;
    accumulate_profile_cells(storage, samples, weights, |i| {
        let ix = ax_x.cell_index(x[i].to_f64())?;
        let iy = ax_y.cell_index(y[i].to_f64())?;
        Some(ix * y_extent + iy)
    });
    Ok(())
}

/// Minimum number of entries per parallel chunk in [`fill_histogram_1d_par`] /
/// [`fill_histogram_2d_par`]. Fixed independently of thread count so chunk boundaries and merge
/// order are bit-for-bit deterministic across thread pools.
#[cfg(all(feature = "hist", feature = "rayon"))]
const HIST_PAR_MIN_CHUNK: usize = 65_536;

/// Maximum number of deterministic partial histograms allocated during a parallel fill.
#[cfg(all(feature = "hist", feature = "rayon"))]
const HIST_PAR_MAX_CHUNKS: usize = 64;

/// Deterministic memory cap (64 MiB) on partial histograms during a parallel fill.
#[cfg(all(feature = "hist", feature = "rayon"))]
const HIST_PAR_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Computes the deterministic chunk size for parallel histogram fills as a pure function of
/// `(len, cells, storage_type)`, independent of hardware thread count. Returns `None` when the
/// input is small enough (or the histogram too large) to run serially in place.
#[cfg(all(feature = "hist", feature = "rayon"))]
fn par_chunk_size(len: usize, cells: usize, storage_type: hep_hist::StorageType) -> Option<usize> {
    if len <= HIST_PAR_MIN_CHUNK || cells == 0 {
        return None;
    }
    let bytes_per_cell = match storage_type {
        hep_hist::StorageType::Int | hep_hist::StorageType::Double => 8,
        hep_hist::StorageType::Weighted => 16,
        hep_hist::StorageType::Mean => 24,
        hep_hist::StorageType::WeightedMean => 32,
    };
    let hist_bytes = cells.saturating_mul(bytes_per_cell).max(1);
    let max_chunks = (HIST_PAR_MAX_BYTES / hist_bytes).clamp(1, HIST_PAR_MAX_CHUNKS);
    if max_chunks <= 1 {
        return None;
    }
    let chunk_size = len.div_ceil(max_chunks).max(HIST_PAR_MIN_CHUNK);
    (chunk_size < len).then_some(chunk_size)
}

/// Deterministic chunked parallel 1D fill for [`hep_hist::Histogram`].
///
/// Splits `values` into fixed-size chunks (determined solely by input length and histogram shape,
/// independent of the Rayon thread count), fills thread-local zeroed histograms in parallel, and
/// reduces them in exact chunk order via [`hep_hist::Histogram::merge`]. This guarantees
/// bit-for-bit deterministic outputs across thread counts and runs while matching
/// [`fill_histogram_1d`] exactly for `Int` storage and within floating-point associativity for
/// `Double` / `Weighted` storages.
///
/// Small inputs run serially in place with zero extra allocation. Pre-existing bin contents,
/// `metadata`, and `writer_info` are preserved; `Empty` storages are upgraded to dense storage;
/// errors leave `hist` unmodified.
#[cfg(all(feature = "hist", feature = "rayon"))]
pub fn fill_histogram_1d_par<F: Float>(
    hist: &mut hep_hist::Histogram,
    values: &[F],
    weights: Option<&[f64]>,
) -> Result<(), HistFillError> {
    use rayon::prelude::*;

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
    let _ = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let storage_type = hist.storage.storage_type();
    check_storage_for_counts(storage_type, weights.is_some())?;

    let cells = hist.cells(true);
    let Some(chunk_size) = par_chunk_size(values.len(), cells, storage_type) else {
        ensure_dense_storage(hist);
        let axis = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
        accumulate_cells(
            &mut hist.storage,
            weights,
            |i| axis.cell_index(values[i].to_f64()),
            values.len(),
        );
        return Ok(());
    };

    let axis = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let n_chunks = values.len().div_ceil(chunk_size);
    let partials: Vec<hep_hist::Histogram> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(values.len());
            let mut local = hep_hist::Histogram {
                axes: hist.axes.clone(),
                storage: hep_hist::Storage::zeros(storage_type, cells),
                metadata: hep_hist::Metadata::new(),
                writer_info: hep_hist::WriterInfo::new(),
            };
            let chunk_weights = weights.map(|ws| &ws[start..end]);
            accumulate_cells(
                &mut local.storage,
                chunk_weights,
                |i| axis.cell_index(values[start + i].to_f64()),
                end - start,
            );
            local
        })
        .collect();

    let merged = hep_hist::Histogram::merge(std::iter::once(&*hist).chain(partials.iter()))
        .map_err(|e| HistFillError::InvalidHistogram(e.to_string()))?;
    *hist = merged;
    Ok(())
}

/// Deterministic chunked parallel 2D fill for [`hep_hist::Histogram`].
///
/// Splits `(x, y)` into fixed-size chunks (determined solely by input length and histogram shape,
/// independent of the Rayon thread count), fills thread-local zeroed histograms in parallel, and
/// reduces them in exact chunk order via [`hep_hist::Histogram::merge`]. This guarantees
/// bit-for-bit deterministic outputs across thread counts and runs while matching
/// [`fill_histogram_2d`] exactly for `Int` storage and within floating-point associativity for
/// `Double` / `Weighted` storages.
///
/// Small inputs run serially in place with zero extra allocation. Pre-existing bin contents,
/// `metadata`, and `writer_info` are preserved; `Empty` storages are upgraded to dense storage;
/// errors leave `hist` unmodified.
#[cfg(all(feature = "hist", feature = "rayon"))]
pub fn fill_histogram_2d_par<F: Float>(
    hist: &mut hep_hist::Histogram,
    x: &[F],
    y: &[F],
    weights: Option<&[f64]>,
) -> Result<(), HistFillError> {
    use rayon::prelude::*;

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
    let storage_type = hist.storage.storage_type();
    check_storage_for_counts(storage_type, weights.is_some())?;

    let cells = hist.cells(true);
    let y_extent = hist.axes[1].extent();
    let Some(chunk_size) = par_chunk_size(x.len(), cells, storage_type) else {
        ensure_dense_storage(hist);
        let ax_x = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
        let ax_y = ContinuousAxis::from_axis(&hist.axes[1], 1)?;
        accumulate_cells(
            &mut hist.storage,
            weights,
            |i| {
                let ix = ax_x.cell_index(x[i].to_f64())?;
                let iy = ax_y.cell_index(y[i].to_f64())?;
                Some(ix * y_extent + iy)
            },
            x.len(),
        );
        return Ok(());
    };

    let ax_x = ContinuousAxis::from_axis(&hist.axes[0], 0)?;
    let ax_y = ContinuousAxis::from_axis(&hist.axes[1], 1)?;
    let n_chunks = x.len().div_ceil(chunk_size);
    let partials: Vec<hep_hist::Histogram> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(x.len());
            let mut local = hep_hist::Histogram {
                axes: hist.axes.clone(),
                storage: hep_hist::Storage::zeros(storage_type, cells),
                metadata: hep_hist::Metadata::new(),
                writer_info: hep_hist::WriterInfo::new(),
            };
            let chunk_weights = weights.map(|ws| &ws[start..end]);
            accumulate_cells(
                &mut local.storage,
                chunk_weights,
                |i| {
                    let ix = ax_x.cell_index(x[start + i].to_f64())?;
                    let iy = ax_y.cell_index(y[start + i].to_f64())?;
                    Some(ix * y_extent + iy)
                },
                end - start,
            );
            local
        })
        .collect();

    let merged = hep_hist::Histogram::merge(std::iter::once(&*hist).chain(partials.iter()))
        .map_err(|e| HistFillError::InvalidHistogram(e.to_string()))?;
    *hist = merged;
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
        use hep_hist::{json, zip, Axis, Histogram, Storage, StorageType};
        use std::io::Cursor;

        /// Reference unweighted sample mean & variance for test verification.
        fn ref_mean_var(xs: &[f64]) -> (f64, f64, f64) {
            let n = xs.len() as f64;
            if xs.is_empty() {
                return (0.0, 0.0, 0.0);
            }
            let mean = xs.iter().sum::<f64>() / n;
            let var = if xs.len() == 1 {
                f64::NAN
            } else {
                xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
            };
            (n, mean, var)
        }

        /// Reference weighted sample mean & reliability-weighted variance for test verification.
        fn ref_weighted_mean_var(xs: &[(f64, f64)]) -> (f64, f64, f64, f64) {
            let w: f64 = xs.iter().map(|&(_, wi)| wi).sum();
            let w2: f64 = xs.iter().map(|&(_, wi)| wi * wi).sum();
            if w == 0.0 {
                return (0.0, w2, 0.0, f64::NAN);
            }
            let mean = xs.iter().map(|&(xi, wi)| wi * xi).sum::<f64>() / w;
            let m2: f64 = xs.iter().map(|&(xi, wi)| wi * (xi - mean).powi(2)).sum();
            let d = (w * w - w2) / w;
            let var = if d > 0.0 { m2 / d } else { f64::NAN };
            (w, w2, mean, var)
        }

        #[test]
        fn fill_1d_regular_variable_flow_flags_and_circular() {
            // Regular with flow bins disabled
            let axis_no_flow = Axis::regular(3, 0.0, 3.0).without_flow();
            let mut h = Histogram::zeros(vec![axis_no_flow], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h, &[-5.0, 0.0, 1.2, 2.9, 3.0, f64::NAN], None).unwrap();
            assert_eq!(h.int_values(true).unwrap(), vec![1, 1, 1]);

            // Circular phi axis [-pi, pi) with no flow bins
            let pi = std::f64::consts::PI;
            let phi_axis = Axis::regular(4, -pi, pi).without_flow().with_circular(true);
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
            let unit_circ = Axis::regular(4, 0.0, 1.0)
                .without_flow()
                .with_circular(true);
            let mut h_unit = Histogram::zeros(vec![unit_circ], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h_unit, &[-1e-20, 0.0, 1.0, 1.75], None).unwrap();
            // -1e-20 -> bin 3, 0.0 -> bin 0, 1.0 -> bin 0, 1.75 -> bin 3
            assert_eq!(h_unit.int_values(true).unwrap(), vec![2, 0, 0, 2]);

            // Integer regular axis & reversed regular axis (upper < lower, allowed by boost-histogram)
            let mut h_int_axis =
                Histogram::zeros(vec![Axis::integer(-2, 2)], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h_int_axis, &[-3.0, -2.0, -0.5, 1.9, 2.0], None).unwrap();
            // underflow: -3, bin[-2,-1): -2, bin[-1,0): -0.5, bin[0,1): none, bin[1,2): 1.9, overflow: 2
            assert_eq!(h_int_axis.int_values(true).unwrap(), vec![1, 1, 1, 0, 1, 1]);

            let rev_axis = Axis::regular(2, 10.0, 0.0);
            let mut h_rev = Histogram::zeros(vec![rev_axis], StorageType::Int).unwrap();
            fill_histogram_1d(&mut h_rev, &[11.0, 10.0, 7.0, 5.0, 0.0, -1.0], None).unwrap();
            // underflow (>10): 11; bin0 (10..5]: 10, 7; bin1 (5..0]: 5; overflow (<=0): 0, -1
            assert_eq!(h_rev.int_values(true).unwrap(), vec![1, 2, 1, 2]);

            // Variable circular axis with flow bins enabled (for +-inf)
            let var_circ = Axis::variable([0.0, 1.0, 4.0]).with_circular(true);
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
        fn zero_bin_integer_axis_and_invalid_zero_bin_regular_axes() {
            // Valid zero-bin Integer(3, 3): 0 interior bins, 2 flow bins (<3 underflow, >=3 overflow).
            let mut h_both =
                Histogram::new(vec![Axis::integer(3, 3)], Storage::Empty(StorageType::Int))
                    .unwrap();
            fill_histogram_1d(
                &mut h_both,
                &[
                    f64::NEG_INFINITY,
                    2.0,
                    2.9,
                    3.0,
                    5.0,
                    f64::INFINITY,
                    f64::NAN,
                ],
                None,
            )
            .unwrap();
            assert_eq!(h_both.int_values(true).unwrap(), vec![3, 3]);
            assert_eq!(h_both.int_values(false).unwrap(), Vec::<i64>::new());

            // Underflow-only and overflow-only Integer(3, 3).
            let mut h_uf = Histogram::zeros(
                vec![Axis::integer(3, 3).with_overflow(false)],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_1d(&mut h_uf, &[1.0, 3.0, 4.0, f64::NAN], None).unwrap();
            assert_eq!(h_uf.int_values(true).unwrap(), vec![1]);

            let mut h_of = Histogram::zeros(
                vec![Axis::integer(3, 3).with_underflow(false)],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_1d(&mut h_of, &[1.0, 3.0, 4.0, f64::NAN], None).unwrap();
            assert_eq!(h_of.int_values(true).unwrap(), vec![2]);

            // Flowless Integer(3, 3) has 0 cells; filling drops all entries cleanly without panicking.
            let mut h_zero_cells = Histogram::new(
                vec![Axis::integer(3, 3).without_flow()],
                Storage::Empty(StorageType::Weighted),
            )
            .unwrap();
            fill_histogram_1d(&mut h_zero_cells, &[1.0, 3.0, 5.0], Some(&[1.0, 2.0, 3.0])).unwrap();
            assert!(!h_zero_cells.storage.is_empty());
            assert_eq!(h_zero_cells.values(true), Vec::<f64>::new());

            // Circular zero-bin Integer(3, 3) must not panic or divide by zero.
            let mut h_circ = Histogram::zeros(
                vec![Axis::integer(3, 3).with_circular(true)],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_1d(&mut h_circ, &[2.0, 3.0, 10.0, f64::NAN], None).unwrap();
            assert_eq!(h_circ.int_values(true).unwrap(), vec![1, 2]);

            // 2D histogram containing a zero-bin Integer(3, 3) axis.
            let mut h_2d = Histogram::zeros(
                vec![
                    Axis::integer(3, 3),
                    Axis::regular(2, 0.0, 2.0).without_flow(),
                ],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_2d(&mut h_2d, &[2.0, 3.0, 4.0], &[0.5, 1.5, 0.2], None).unwrap();
            // shape(true) = [2, 2]: (0,0)=1, (0,1)=0, (1,0)=1, (1,1)=1
            assert_eq!(h_2d.int_values(true).unwrap(), vec![1, 0, 1, 1]);

            // Invalid Integer(5, 3) and non-Integer bins == 0 regular axes fail cleanly.
            let mut bad_int = Histogram {
                axes: vec![Axis::integer(5, 3)],
                storage: Storage::Empty(StorageType::Int),
                metadata: hep_hist::Metadata::new(),
                writer_info: hep_hist::WriterInfo::new(),
            };
            assert!(matches!(
                fill_histogram_1d(&mut bad_int, &[4.0], None),
                Err(HistFillError::InvalidHistogram(_))
            ));
            assert!(bad_int.storage.is_empty());

            let mut bad_reg = Histogram {
                axes: vec![Axis::regular(0, 0.0, 1.0)],
                storage: Storage::Empty(StorageType::Double),
                metadata: hep_hist::Metadata::new(),
                writer_info: hep_hist::WriterInfo::new(),
            };
            assert!(matches!(
                fill_histogram_1d(&mut bad_reg, &[0.5], None),
                Err(HistFillError::InvalidHistogram(_))
            ));
            assert!(bad_reg.storage.is_empty());
        }

        #[test]
        fn fill_2d_mixed_axes_and_empty_storage_upgrade() {
            // Empty(Weighted) storage automatically upgrades to dense zeros on fill!
            let mut h = Histogram::new(
                vec![
                    Axis::regular(2, 0.0, 2.0),
                    Axis::variable([0.0, 10.0, 50.0]).with_underflow(false),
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
        fn fill_category_str_category_int_and_bool() {
            // CategoryStr with flow enabled and Empty storage upgrade (accepting &[&str] and &[String])
            let mut h_str = Histogram::new(
                vec![Axis::category_str(["ee", "mumu", "emu"])],
                Storage::Empty(StorageType::Weighted),
            )
            .unwrap();
            fill_histogram_category_str(
                &mut h_str,
                &["mumu", "ee", "tau", "mumu"],
                Some(&[1.5, 2.0, 0.5, 2.5]),
            )
            .unwrap();
            let owned = vec!["emu".to_string(), "ee".to_string()];
            fill_histogram_category_str(&mut h_str, &owned, Some(&[3.0, 1.0])).unwrap();
            // [ee: 2+1=3 (var 4+1=5), mumu: 1.5+2.5=4 (var 2.25+6.25=8.5), emu: 3 (var 9), flow(tau): 0.5 (var 0.25)]
            assert_eq!(h_str.values(true), vec![3.0, 4.0, 3.0, 0.5]);
            assert_eq!(h_str.variances(true).unwrap(), vec![5.0, 8.5, 9.0, 0.25]);

            // CategoryStr without flow drops unknown categories
            let mut h_str_noflow = Histogram::zeros(
                vec![Axis::category_str(["sig", "bkg"]).without_flow()],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_category_str(&mut h_str_noflow, &["sig", "other", "bkg", "sig"], None)
                .unwrap();
            assert_eq!(h_str_noflow.int_values(true).unwrap(), vec![2, 1]);

            // Empty CategoryStr with and without flow
            let mut h_str_empty_flow =
                Histogram::zeros(vec![Axis::category_str::<&str>([])], StorageType::Int).unwrap();
            fill_histogram_category_str(&mut h_str_empty_flow, &["a", "b"], None).unwrap();
            assert_eq!(h_str_empty_flow.int_values(true).unwrap(), vec![2]);

            let mut h_str_empty_noflow = Histogram::zeros(
                vec![Axis::category_str::<&str>([]).without_flow()],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_category_str(&mut h_str_empty_noflow, &["a", "b"], None).unwrap();
            assert_eq!(
                h_str_empty_noflow.int_values(true).unwrap(),
                Vec::<i64>::new()
            );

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
                vec![Axis::category_int([1, 2]).without_flow()],
                StorageType::Int,
            )
            .unwrap();
            fill_histogram_category_int(&mut h_noflow, &[1, 99, 2, 1], None).unwrap();
            assert_eq!(h_noflow.int_values(true).unwrap(), vec![2, 1]);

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
        fn fill_profile_1d_mean_and_weighted_mean_and_merge_parity() {
            // 1. Mean profile (Empty upgrade, 0-fill, 1-fill NaN var, multi-fill, huge offset stability, NaN coord ignored)
            let ax = Axis::regular(4, 0.0, 4.0).without_flow();
            let mut p_mean =
                Histogram::new(vec![ax.clone()], Storage::Empty(StorageType::Mean)).unwrap();
            // bin 0: empty
            // bin 1: single sample [42.0] -> var NaN
            // bin 2: [10.0, 12.0, 14.0, 16.0]
            // bin 3: huge-offset [1e9 + 1, 1e9 + 2, 1e9 + 3] -> var = 1.0 (catastrophic cancellation test)
            let xs = [1.5_f32, 2.5, 2.5, 2.5, 2.5, 3.5, 3.5, 3.5, f32::NAN, -5.0];
            let ys = [
                42.0_f64,
                10.0,
                12.0,
                14.0,
                16.0,
                1e9 + 1.0,
                1e9 + 2.0,
                1e9 + 3.0,
                999.0,
                888.0,
            ];
            fill_profile_1d(&mut p_mean, &xs, &ys, None).unwrap();

            let expected_groups: [&[f64]; 4] = [
                &[],
                &[42.0],
                &[10.0, 12.0, 14.0, 16.0],
                &[1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0],
            ];
            let counts = p_mean.counts(true).unwrap();
            let means = p_mean.values(true);
            let vars = p_mean.variances(true).unwrap();
            for i in 0..4 {
                let (ec, em, ev) = ref_mean_var(expected_groups[i]);
                assert_eq!(counts[i], ec, "mean bin {i} count");
                assert!((means[i] - em).abs() < 1e-12, "mean bin {i} mean");
                if ev.is_nan() {
                    assert!(vars[i].is_nan(), "mean bin {i} expected NaN");
                } else {
                    assert!((vars[i] - ev).abs() < 1e-12, "mean bin {i} var");
                }
            }

            // Streaming two batches on the same Mean histogram matches single-batch fill,
            // and splitting into two histograms + Histogram::merge matches too!
            let mut p_stream = Histogram::zeros(vec![ax.clone()], StorageType::Mean).unwrap();
            fill_profile_1d(&mut p_stream, &xs[..4], &ys[..4], None).unwrap();
            fill_profile_1d(&mut p_stream, &xs[4..], &ys[4..], None).unwrap();

            let mut p_a = Histogram::zeros(vec![ax.clone()], StorageType::Mean).unwrap();
            let mut p_b = Histogram::zeros(vec![ax.clone()], StorageType::Mean).unwrap();
            fill_profile_1d(&mut p_a, &xs[..4], &ys[..4], None).unwrap();
            fill_profile_1d(&mut p_b, &xs[4..], &ys[4..], None).unwrap();
            let p_merged = p_a.add(&p_b).unwrap();

            for other in [&p_stream, &p_merged] {
                assert_eq!(other.counts(true).unwrap(), counts);
                for i in 0..4 {
                    assert!((other.values(true)[i] - means[i]).abs() < 1e-11);
                    let ov = other.variances(true).unwrap()[i];
                    if vars[i].is_nan() {
                        assert!(ov.is_nan());
                    } else {
                        assert!((ov - vars[i]).abs() < 1e-11);
                    }
                }
            }

            // 2. WeightedMean profile with non-dyadic weights (0.1, 0.3, 0.7), zero weight, and Empty upgrade
            let mut p_wm =
                Histogram::new(vec![ax.clone()], Storage::Empty(StorageType::WeightedMean))
                    .unwrap();
            // bin 0: empty (only gets a zero-weight fill -> stays empty with NaN variance!)
            // bin 1: single non-dyadic fill (10.0, 0.3) -> denom = (0.3^2 - 0.09)/0.3 == 0 -> NaN var!
            // bin 2: [(10.0, 0.3), (20.0, 0.3)] -> equal weights, var = 50.0
            // bin 3: [(1.0, 0.1), (4.0, 0.3), (9.0, 0.7), (15.0, 1.1)]
            let wxs = [0.5, 1.5, 2.5, 2.5, 3.5, 3.5, 3.5, 3.5, f64::NAN];
            let wys = [99.0, 10.0, 10.0, 20.0, 1.0, 4.0, 9.0, 15.0, 123.0];
            let wws = [0.0, 0.3, 0.3, 0.3, 0.1, 0.3, 0.7, 1.1, 5.0];
            fill_profile_1d(&mut p_wm, &wxs, &wys, Some(&wws)).unwrap();

            let wm_groups: [&[(f64, f64)]; 4] = [
                &[],
                &[(10.0, 0.3)],
                &[(10.0, 0.3), (20.0, 0.3)],
                &[(1.0, 0.1), (4.0, 0.3), (9.0, 0.7), (15.0, 1.1)],
            ];
            let sw = p_wm.sum_of_weights(true).unwrap();
            let sw2 = p_wm.sum_of_weights_squared(true).unwrap();
            let wm = p_wm.values(true);
            let wv = p_wm.variances(true).unwrap();
            for i in 0..4 {
                let (ew, ew2, em, ev) = ref_weighted_mean_var(wm_groups[i]);
                assert!((sw[i] - ew).abs() < 1e-12, "wm bin {i} w");
                assert!((sw2[i] - ew2).abs() < 1e-12, "wm bin {i} w2");
                assert!((wm[i] - em).abs() < 1e-12, "wm bin {i} mean");
                if ev.is_nan() {
                    assert!(wv[i].is_nan(), "wm bin {i} expected NaN, got {}", wv[i]);
                } else {
                    assert!((wv[i] - ev).abs() < 1e-12, "wm bin {i} var");
                }
            }

            // Streaming + Histogram::merge parity for WeightedMean
            let mut wm_stream =
                Histogram::zeros(vec![ax.clone()], StorageType::WeightedMean).unwrap();
            fill_profile_1d(&mut wm_stream, &wxs[..5], &wys[..5], Some(&wws[..5])).unwrap();
            fill_profile_1d(&mut wm_stream, &wxs[5..], &wys[5..], Some(&wws[5..])).unwrap();

            let mut wm_a = Histogram::zeros(vec![ax.clone()], StorageType::WeightedMean).unwrap();
            let mut wm_b = Histogram::zeros(vec![ax.clone()], StorageType::WeightedMean).unwrap();
            fill_profile_1d(&mut wm_a, &wxs[..5], &wys[..5], Some(&wws[..5])).unwrap();
            fill_profile_1d(&mut wm_b, &wxs[5..], &wys[5..], Some(&wws[5..])).unwrap();
            let wm_merged = wm_a.add(&wm_b).unwrap();

            for other in [&wm_stream, &wm_merged] {
                for i in 0..4 {
                    assert!((other.sum_of_weights(true).unwrap()[i] - sw[i]).abs() < 1e-12);
                    assert!(
                        (other.sum_of_weights_squared(true).unwrap()[i] - sw2[i]).abs() < 1e-12
                    );
                    assert!((other.values(true)[i] - wm[i]).abs() < 1e-12);
                    let ov = other.variances(true).unwrap()[i];
                    if wv[i].is_nan() {
                        assert!(ov.is_nan());
                    } else {
                        assert!((ov - wv[i]).abs() < 1e-11);
                    }
                }
            }

            // WeightedMean with weights == None uses unit weight 1.0 and matches Mean.
            let mut wm_unweighted =
                Histogram::zeros(vec![ax.clone()], StorageType::WeightedMean).unwrap();
            fill_profile_1d(&mut wm_unweighted, &xs, &ys, None).unwrap();
            assert_eq!(wm_unweighted.sum_of_weights(true).unwrap(), counts);
            assert_eq!(wm_unweighted.sum_of_weights_squared(true).unwrap(), counts);
            for i in 0..4 {
                assert!((wm_unweighted.values(true)[i] - means[i]).abs() < 1e-12);
                let uv = wm_unweighted.variances(true).unwrap()[i];
                if i == 0 || vars[i].is_nan() {
                    assert!(uv.is_nan());
                } else {
                    assert!((uv - vars[i]).abs() < 1e-12);
                }
            }

            // Cancelling weights (+1.0 then -1.0 -> W == 0) yields mean 0.0 and NaN variance without panic.
            let mut wm_cancel = Histogram::zeros(
                vec![Axis::regular(1, 0.0, 1.0).without_flow()],
                StorageType::WeightedMean,
            )
            .unwrap();
            fill_profile_1d(
                &mut wm_cancel,
                &[0.5, 0.5],
                &[10.0, 20.0],
                Some(&[1.0, -1.0]),
            )
            .unwrap();
            assert_eq!(wm_cancel.sum_of_weights(true).unwrap(), vec![0.0]);
            assert_eq!(wm_cancel.sum_of_weights_squared(true).unwrap(), vec![2.0]);
            assert_eq!(wm_cancel.values(true), vec![0.0]);
            assert!(wm_cancel.variances(true).unwrap()[0].is_nan());
        }

        #[test]
        fn fill_profile_2d_and_sparse_batch_path_preserves_untouched_cells() {
            // 2D mixed Regular x Variable WeightedMean profile
            let mut p2d = Histogram::new(
                vec![
                    Axis::regular(2, 0.0, 2.0).without_flow(),
                    Axis::variable([0.0, 10.0, 50.0]).with_underflow(false),
                ],
                Storage::Empty(StorageType::WeightedMean),
            )
            .unwrap();
            // shape(true) = [2, 3] => 6 cells
            fill_profile_2d(
                &mut p2d,
                &[0.5_f32, 0.5, 1.5, 1.5, 1.5],
                &[5.0_f32, 8.0, 20.0, 60.0, -1.0],
                &[10.0_f64, 20.0, 7.0, 3.0, 99.0],
                Some(&[0.5, 1.5, 2.0, 4.0, 1.0]),
            )
            .unwrap();
            // (0.5, 5) & (0.5, 8) -> cell (0, 0): [(10, 0.5), (20, 1.5)]
            let c00 = p2d.position(&[0, 0], true).unwrap();
            let (ew, ew2, em, ev) = ref_weighted_mean_var(&[(10.0, 0.5), (20.0, 1.5)]);
            assert!((p2d.sum_of_weights(true).unwrap()[c00] - ew).abs() < 1e-12);
            assert!((p2d.sum_of_weights_squared(true).unwrap()[c00] - ew2).abs() < 1e-12);
            assert!((p2d.values(true)[c00] - em).abs() < 1e-12);
            assert!((p2d.variances(true).unwrap()[c00] - ev).abs() < 1e-12);
            // (1.5, 20) -> cell (1, 1): single fill (7, 2) -> mean=7, var=NaN
            let c11 = p2d.position(&[1, 1], true).unwrap();
            assert_eq!(p2d.values(true)[c11], 7.0);
            assert!(p2d.variances(true).unwrap()[c11].is_nan());
            // (1.5, -1) dropped by y underflow=false; (1.5, 60) -> cell (1, 2): single fill (3, 4)
            let c12 = p2d.position(&[1, 2], true).unwrap();
            assert_eq!(p2d.values(true)[c12], 3.0);
            assert!(p2d.variances(true).unwrap()[c12].is_nan());

            // Sparse batch (`len * 4 < cells`) into a larger Mean & WeightedMean profile must
            // exercise the HashMap path and match the dense path bit-for-bit while preserving untouched cells.
            let big_ax = Axis::regular(100, 0.0, 100.0).without_flow();
            let mut p_sparse = Histogram::zeros(vec![big_ax.clone()], StorageType::Mean).unwrap();
            fill_profile_1d(
                &mut p_sparse,
                &[10.5, 10.5, 10.5, 50.5],
                &[2.0, 4.0, 6.0, 9.0],
                None,
            )
            .unwrap();
            assert_eq!(p_sparse.counts(true).unwrap()[10], 3.0);
            assert_eq!(p_sparse.values(true)[10], 4.0);
            assert_eq!(p_sparse.variances(true).unwrap()[10], 4.0);
            assert_eq!(p_sparse.counts(true).unwrap()[50], 1.0);
            assert_eq!(p_sparse.values(true)[50], 9.0);
            assert!(p_sparse.variances(true).unwrap()[50].is_nan());
            assert_eq!(p_sparse.variances(true).unwrap()[0], 0.0); // untouched empty cell

            let mut p_wm_sparse =
                Histogram::zeros(vec![big_ax], StorageType::WeightedMean).unwrap();
            fill_profile_1d(
                &mut p_wm_sparse,
                &[25.5, 25.5, 75.5],
                &[10.0, 20.0, 5.0],
                Some(&[0.3, 0.7, 0.2]),
            )
            .unwrap();
            let (ew, ew2, em, ev) = ref_weighted_mean_var(&[(10.0, 0.3), (20.0, 0.7)]);
            assert!((p_wm_sparse.sum_of_weights(true).unwrap()[25] - ew).abs() < 1e-12);
            assert!((p_wm_sparse.sum_of_weights_squared(true).unwrap()[25] - ew2).abs() < 1e-12);
            assert!((p_wm_sparse.values(true)[25] - em).abs() < 1e-12);
            assert!((p_wm_sparse.variances(true).unwrap()[25] - ev).abs() < 1e-12);
            assert_eq!(p_wm_sparse.values(true)[75], 5.0);
            assert!(p_wm_sparse.variances(true).unwrap()[75].is_nan());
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

            let mut h_mean = Histogram::new(
                vec![Axis::regular(2, 0.0, 2.0)],
                Storage::Empty(StorageType::Mean),
            )
            .unwrap();
            assert!(matches!(
                fill_histogram_1d(&mut h_mean, &[0.5], None),
                Err(HistFillError::UnsupportedStorage { .. })
            ));
            assert!(h_mean.storage.is_empty());

            // Weighted profile fill into Mean storage rejected without mutating Empty storage.
            assert!(matches!(
                fill_profile_1d(&mut h_mean, &[0.5], &[1.0], Some(&[2.0])),
                Err(HistFillError::UnsupportedStorage { .. })
            ));
            assert!(h_mean.storage.is_empty());

            // Profile fill into Int / Double / Weighted rejected without mutating Empty storage.
            assert!(matches!(
                fill_profile_1d(&mut h_int, &[0.5], &[1.0], None),
                Err(HistFillError::UnsupportedStorage { .. })
            ));
            assert!(h_int.storage.is_empty());

            // Profile sample length mismatch.
            assert!(matches!(
                fill_profile_1d(&mut h_mean, &[0.5, 1.5], &[1.0], None),
                Err(HistFillError::LengthMismatch {
                    expected: 2,
                    actual: 1
                })
            ));
            assert!(h_mean.storage.is_empty());

            // 2D profile length and axis count mismatches.
            assert!(matches!(
                fill_profile_2d(&mut h_mean, &[0.5], &[0.5], &[1.0], None),
                Err(HistFillError::AxisCountMismatch {
                    expected: 2,
                    actual: 1
                })
            ));
            let mut h_prof2 = Histogram::new(
                vec![Axis::regular(2, 0.0, 2.0), Axis::regular(2, 0.0, 2.0)],
                Storage::Empty(StorageType::WeightedMean),
            )
            .unwrap();
            assert!(matches!(
                fill_profile_2d(&mut h_prof2, &[0.5, 1.0], &[0.5, 1.0], &[1.0], None),
                Err(HistFillError::LengthMismatch {
                    expected: 2,
                    actual: 1
                })
            ));
            assert!(h_prof2.storage.is_empty());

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

            assert!(matches!(
                fill_histogram_category_str(&mut h_int, &["a"], None),
                Err(HistFillError::UnsupportedAxis {
                    axis: 0,
                    kind: "regular"
                })
            ));
            assert!(h_int.storage.is_empty());

            let mut h_bool = Histogram::zeros(vec![Axis::boolean()], StorageType::Double).unwrap();
            assert!(matches!(
                fill_histogram_bool(&mut h_bool, &[true, false], Some(&[1.0])),
                Err(HistFillError::LengthMismatch {
                    expected: 2,
                    actual: 1
                })
            ));
        }

        #[cfg(feature = "rayon")]
        #[test]
        fn parallel_1d_and_2d_fills_are_deterministic_and_match_serial() {
            // Deterministic synthetic dataset exceeding HIST_PAR_MIN_CHUNK (65_536) to exercise
            // multi-chunk parallel filling + Histogram::merge.
            let n = 160_000usize;
            let mut xs = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            let mut ws = Vec::with_capacity(n);
            for i in 0..n {
                let u = ((i.wrapping_mul(2_654_435_761) >> 8) & 0xffff) as f64 / 65536.0;
                let v = ((i.wrapping_mul(1_597_334_677) >> 8) & 0xffff) as f64 / 65536.0;
                xs.push(if i % 997 == 0 {
                    f64::NAN
                } else {
                    u * 120.0 - 10.0
                });
                ys.push(if i % 1009 == 0 {
                    f64::NAN
                } else {
                    v * 3.0 - 0.3
                });
                ws.push(0.1 + 0.3 * ((i % 7) as f64));
            }

            // 1D Int: exact match with serial fill_histogram_1d + metadata/pre-fill preservation.
            let ax1 = Axis::regular(20, 0.0, 100.0).with_metadata("name", "pt");
            let mut h1_ser = Histogram::zeros(vec![ax1.clone()], StorageType::Int)
                .unwrap()
                .with_metadata("label", "jets");
            fill_histogram_1d(&mut h1_ser, &[5.0, 25.0], None).unwrap(); // pre-existing counts
            let mut h1_par = h1_ser.clone();
            fill_histogram_1d(&mut h1_ser, &xs, None).unwrap();
            fill_histogram_1d_par(&mut h1_par, &xs, None).unwrap();
            assert!(h1_par.eq_bits(&h1_ser));
            assert_eq!(h1_par.label(), Some("jets"));

            // 1D Weighted with Empty upgrade: bit-for-bit identical across 1-thread and 4-thread pools!
            let make_empty_1d = || {
                Histogram::new(vec![ax1.clone()], Storage::Empty(StorageType::Weighted))
                    .unwrap()
                    .with_metadata("name", "pt_w")
            };
            let pool1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let pool4 = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let mut h1_t1 = make_empty_1d();
            let mut h1_t4 = make_empty_1d();
            pool1.install(|| fill_histogram_1d_par(&mut h1_t1, &xs, Some(&ws)).unwrap());
            pool4.install(|| fill_histogram_1d_par(&mut h1_t4, &xs, Some(&ws)).unwrap());
            assert!(h1_t1.eq_bits(&h1_t4));
            assert_eq!(h1_t4.name(), Some("pt_w"));

            let mut h1_wser = make_empty_1d();
            fill_histogram_1d(&mut h1_wser, &xs, Some(&ws)).unwrap();
            for (a, b) in h1_t4.values(true).iter().zip(h1_wser.values(true)) {
                assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0));
            }
            for (a, b) in h1_t4
                .variances(true)
                .unwrap()
                .iter()
                .zip(h1_wser.variances(true).unwrap())
            {
                assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0));
            }

            // 2D Mixed Regular x Variable Weighted: bit-for-bit identical across thread counts & matches serial!
            let ax2_x = Axis::regular(10, 0.0, 100.0);
            let ax2_y = Axis::variable([0.0, 0.8, 1.6, 2.4]).with_underflow(false);
            let make_empty_2d = || {
                Histogram::new(
                    vec![ax2_x.clone(), ax2_y.clone()],
                    Storage::Empty(StorageType::Weighted),
                )
                .unwrap()
            };
            let mut h2_t1 = make_empty_2d();
            let mut h2_t4 = make_empty_2d();
            pool1.install(|| fill_histogram_2d_par(&mut h2_t1, &xs, &ys, Some(&ws)).unwrap());
            pool4.install(|| fill_histogram_2d_par(&mut h2_t4, &xs, &ys, Some(&ws)).unwrap());
            assert!(h2_t1.eq_bits(&h2_t4));

            let mut h2_ser = make_empty_2d();
            fill_histogram_2d(&mut h2_ser, &xs, &ys, Some(&ws)).unwrap();
            for (a, b) in h2_t4.values(true).iter().zip(h2_ser.values(true)) {
                assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0));
            }

            // Small-input serial fallback & Int overflow caught cleanly by Histogram::merge without mutation.
            let mut h_small = make_empty_1d();
            fill_histogram_1d_par(&mut h_small, &[10.0, 20.0], Some(&[1.0, 2.0])).unwrap();
            assert!(!h_small.storage.is_empty());
            assert_eq!(h_small.values(true).iter().sum::<f64>(), 3.0);

            let mut h_overflow = Histogram::new(
                vec![Axis::regular(1, 0.0, 1.0).without_flow()],
                Storage::Int {
                    values: vec![i64::MAX],
                },
            )
            .unwrap();
            let ones = vec![0.5_f64; HIST_PAR_MIN_CHUNK + 10];
            assert!(matches!(
                fill_histogram_1d_par(&mut h_overflow, &ones, None),
                Err(HistFillError::InvalidHistogram(_))
            ));
            assert_eq!(h_overflow.int_values(true).unwrap(), vec![i64::MAX]);
        }

        #[test]
        fn round_trip_filled_histogram_through_json_sparse_and_deflated_zip() {
            let mut h = Histogram::zeros(
                vec![
                    Axis::regular(20, 0.0, 100.0).with_metadata("name", "pt"),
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

            // Dense JSON & sparse JSON round-trip
            let json_dense = json::to_string(&h).unwrap();
            let json_sparse = json::to_string_sparse(&h).unwrap();
            assert!(json_sparse.contains("\"index\""));
            assert!(json_sparse.len() < json_dense.len());
            assert!(json::from_str(&json_dense).unwrap().eq_bits(&h));
            assert!(json::from_str(&json_sparse).unwrap().eq_bits(&h));

            // Stored dense ZIP & Deflated sparse ZIP round-trip
            let stored_bytes = zip::write(Cursor::new(Vec::new()), [("jets_pt_eta", &h)])
                .unwrap()
                .into_inner();
            let deflate_sparse_opts = zip::WriteOptions::new()
                .with_compression(zip::Compression::Deflated)
                .with_sparse(true);
            let sparse_zip_bytes = zip::write_with(
                Cursor::new(Vec::new()),
                [("jets_pt_eta", &h)],
                &deflate_sparse_opts,
            )
            .unwrap()
            .into_inner();
            assert!(sparse_zip_bytes.len() < stored_bytes.len());
            assert!(zip::read(Cursor::new(stored_bytes)).unwrap()["jets_pt_eta"].eq_bits(&h));
            assert!(zip::read(Cursor::new(sparse_zip_bytes)).unwrap()["jets_pt_eta"].eq_bits(&h));

            // WeightedMean profile (with NaN variances in empty and 1-fill cells) sparse JSON + Deflate ZIP round-trip!
            let mut prof = Histogram::zeros(
                vec![Axis::regular(10, 0.0, 100.0).with_metadata("name", "pt")],
                StorageType::WeightedMean,
            )
            .unwrap()
            .with_metadata("name", "response_profile");
            fill_profile_1d(
                &mut prof,
                &[15.0, 15.0, 55.0],
                &[0.98, 1.02, 1.05],
                Some(&[0.3, 0.7, 0.5]),
            )
            .unwrap();
            let prof_sparse_json = json::to_string_sparse(&prof).unwrap();
            assert!(json::from_str(&prof_sparse_json).unwrap().eq_bits(&prof));
            let prof_zip = zip::write_with(
                Cursor::new(Vec::new()),
                [("response", &prof)],
                &deflate_sparse_opts,
            )
            .unwrap()
            .into_inner();
            assert!(zip::read(Cursor::new(prof_zip)).unwrap()["response"].eq_bits(&prof));
        }
    }
}
