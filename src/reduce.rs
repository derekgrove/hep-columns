//! Per-event jagged scalar reductions (sums, products, booleans, counts, extrema,
//! descriptive statistics) and flat scan/set operations (`cumsum`, `diff`, `isin`).

use crate::{
    events, lists, members, normalize_offsets, validate_offsets, Float, Jagged, JaggedSlice,
};

#[inline]
fn check_offsets(offsets: &[usize], values_len: usize, context: &str) {
    if !offsets.is_empty() {
        validate_offsets(offsets, values_len)
            .unwrap_or_else(|err| panic!("{context}: invalid offsets: {err}"));
    }
}

#[inline(always)]
fn is_unordered<T: PartialOrd + Copy>(x: T) -> bool {
    x.partial_cmp(&x).is_none()
}

// ============================================================================
// Per-event jagged scalar reductions
// ============================================================================

/// Sum of each event's list in `f64`.
///
/// Empty events return `0.0`. `NaN` propagates (`0.0 + NaN = NaN`). Accepts `&[f32]` or
/// `&[f64]` via [`Float`], widening losslessly to `f64` in registers, and supports sliced
/// `ListOffsetArray`s with `offsets[0] > 0`.
///
/// Reproduces `ak.sum(x, axis=1)` in 64-bit precision.
/// <https://awkward-array.org/doc/main/reference/generated/ak.sum.html>
pub fn sum<F: Float>(offsets: &[usize], values: &[F]) -> Vec<f64> {
    check_offsets(offsets, values.len(), "reduce::sum");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let mut acc = 0.0_f64;
        for &v in &values[members(offsets, event)] {
            acc += v.to_f64();
        }
        out.push(acc);
    }
    out
}

/// Exact integer sum of each event's list accumulated in `i64`.
///
/// Empty events return `0`. Works for `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, and `i64`
/// (for boolean slices, use [`count_true`]). Supports `offsets[0] > 0`.
///
/// Reproduces `ak.sum(x, axis=1)` for integer columns.
/// <https://awkward-array.org/doc/main/reference/generated/ak.sum.html>
pub fn sum_int<T: Into<i64> + Copy>(offsets: &[usize], values: &[T]) -> Vec<i64> {
    check_offsets(offsets, values.len(), "reduce::sum_int");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let mut acc = 0_i64;
        for &v in &values[members(offsets, event)] {
            acc += v.into();
        }
        out.push(acc);
    }
    out
}

/// Product of each event's list in `f64` (e.g., combining per-object scale factors into a
/// per-event weight).
///
/// Empty events return `1.0`. `NaN` propagates (`1.0 * NaN = NaN`). Accepts `&[f32]` or
/// `&[f64]` via [`Float`] and supports `offsets[0] > 0`.
///
/// Reproduces `ak.prod(x, axis=1)` in 64-bit precision.
/// <https://awkward-array.org/doc/main/reference/generated/ak.prod.html>
pub fn prod<F: Float>(offsets: &[usize], values: &[F]) -> Vec<f64> {
    check_offsets(offsets, values.len(), "reduce::prod");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let mut acc = 1.0_f64;
        for &v in &values[members(offsets, event)] {
            acc *= v.to_f64();
        }
        out.push(acc);
    }
    out
}

/// Returns `true` for each event that contains at least one `true` element; `false` for
/// empty events.
///
/// Supports `offsets[0] > 0`.
///
/// Reproduces `ak.any(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.any.html>
pub fn any(offsets: &[usize], values: &[bool]) -> Vec<bool> {
    check_offsets(offsets, values.len(), "reduce::any");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        out.push(values[members(offsets, event)].iter().any(|&b| b));
    }
    out
}

/// Returns `true` for each event where every element is `true`; `true` (vacuously) for empty
/// events.
///
/// Supports `offsets[0] > 0`.
///
/// Reproduces `ak.all(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.all.html>
pub fn all(offsets: &[usize], values: &[bool]) -> Vec<bool> {
    check_offsets(offsets, values.len(), "reduce::all");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        out.push(values[members(offsets, event)].iter().all(|&b| b));
    }
    out
}

/// Counts `true` entries in each event's boolean list (`0` for empty events).
///
/// Supports `offsets[0] > 0`.
///
/// Reproduces `ak.sum(bool_mask, axis=1)` and `ak.count_nonzero(bool_mask, axis=1)`.
pub fn count_true(offsets: &[usize], values: &[bool]) -> Vec<usize> {
    check_offsets(offsets, values.len(), "reduce::count_true");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        out.push(
            values[members(offsets, event)]
                .iter()
                .filter(|&&b| b)
                .count(),
        );
    }
    out
}

/// Counts non-`None` entries in each event's option list (`0` for empty or all-`None` events).
///
/// `Some(NaN)` is counted as present, matching `ak.count`. Supports `offsets[0] > 0`.
///
/// Reproduces `ak.count(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.count.html>
pub fn count_some<T>(offsets: &[usize], values: &[Option<T>]) -> Vec<usize> {
    check_offsets(offsets, values.len(), "reduce::count_some");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        out.push(
            values[members(offsets, event)]
                .iter()
                .filter(|opt| opt.is_some())
                .count(),
        );
    }
    out
}

/// Counts non-zero floating-point entries in each event's list (`0` for empty events).
///
/// Both `+0.0` and `-0.0` count as zero; `NaN` and `±inf` count as non-zero, matching
/// `ak.count_nonzero(x, axis=1)` and `np.count_nonzero`. Supports `offsets[0] > 0`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.count_nonzero.html>
pub fn count_nonzero<F: Float>(offsets: &[usize], values: &[F]) -> Vec<usize> {
    check_offsets(offsets, values.len(), "reduce::count_nonzero");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        out.push(
            values[members(offsets, event)]
                .iter()
                .filter(|&&v| v.to_f64() != 0.0)
                .count(),
        );
    }
    out
}

/// Minimum value of each event's list, or `None` for an empty list.
///
/// **Deliberate IEEE-safe divergence from Awkward 2.12:** Awkward's `ak.min` initializes its
/// accumulator to `+inf`, leaking `+inf` on `[[nan]]` and ignoring `NaN` in `[[nan, 2.0]]`.
/// Here `min` **never leaks `±inf`**: empty lists return `None`, and if any element in an
/// event is `NaN` (unordered against itself), that event returns `Some(NaN)` (matching
/// `np.min`). To skip `NaN` values, use [`nan_min`].
///
/// Whole numbers are compared exactly without float conversion. Supports `offsets[0] > 0`.
pub fn min<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Vec<Option<T>> {
    check_offsets(offsets, values.len(), "reduce::min");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let slice = &values[members(offsets, event)];
        let Some(&first) = slice.first() else {
            out.push(None);
            continue;
        };
        if is_unordered(first) {
            out.push(Some(first));
            continue;
        }
        let mut best = first;
        for &v in &slice[1..] {
            if is_unordered(v) {
                best = v;
                break;
            }
            if v < best {
                best = v;
            }
        }
        out.push(Some(best));
    }
    out
}

/// Maximum value of each event's list, or `None` for an empty list.
///
/// **Deliberate IEEE-safe divergence from Awkward 2.12:** Awkward's `ak.max` leaks `-inf` on
/// `[[nan]]` and ignores `NaN` in `[[nan, 2.0]]`. Here `max` **never leaks `±inf`**: empty
/// lists return `None`, and any `NaN` in an event returns `Some(NaN)` (matching `np.max`).
/// To skip `NaN` values, use [`nan_max`].
///
/// Whole numbers are compared exactly without float conversion. Supports `offsets[0] > 0`.
pub fn max<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Vec<Option<T>> {
    check_offsets(offsets, values.len(), "reduce::max");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let slice = &values[members(offsets, event)];
        let Some(&first) = slice.first() else {
            out.push(None);
            continue;
        };
        if is_unordered(first) {
            out.push(Some(first));
            continue;
        }
        let mut best = first;
        for &v in &slice[1..] {
            if is_unordered(v) {
                best = v;
                break;
            }
            if v > best {
                best = v;
            }
        }
        out.push(Some(best));
    }
    out
}

/// Minimum non-`NaN` value of each event's list in `f64`, or `None` if the list is empty or
/// contains only `NaN` values.
///
/// Accepts `&[f32]` or `&[f64]` via [`Float`] and supports `offsets[0] > 0`.
///
/// Reproduces `ak.nanmin(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.nanmin.html>
pub fn nan_min<F: Float>(offsets: &[usize], values: &[F]) -> Vec<Option<f64>> {
    check_offsets(offsets, values.len(), "reduce::nan_min");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let mut best: Option<f64> = None;
        for &raw in &values[members(offsets, event)] {
            let v = raw.to_f64();
            if v.is_nan() {
                continue;
            }
            best = match best {
                None => Some(v),
                Some(cur) if v < cur => Some(v),
                some => some,
            };
        }
        out.push(best);
    }
    out
}

/// Maximum non-`NaN` value of each event's list in `f64`, or `None` if the list is empty or
/// contains only `NaN` values.
///
/// Accepts `&[f32]` or `&[f64]` via [`Float`] and supports `offsets[0] > 0`.
///
/// Reproduces `ak.nanmax(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.nanmax.html>
pub fn nan_max<F: Float>(offsets: &[usize], values: &[F]) -> Vec<Option<f64>> {
    check_offsets(offsets, values.len(), "reduce::nan_max");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let mut best: Option<f64> = None;
        for &raw in &values[members(offsets, event)] {
            let v = raw.to_f64();
            if v.is_nan() {
                continue;
            }
            best = match best {
                None => Some(v),
                Some(cur) if v > cur => Some(v),
                some => some,
            };
        }
        out.push(best);
    }
    out
}

/// Event-local 0-based position of the minimum element in each event's list, or `None` for
/// an empty list.
///
/// Delegates to [`lists::extreme_at`]`(offsets, values, false)`: ties go to the first
/// element, a leading `NaN` is never replaced, and later `NaN`s are skipped, matching
/// `ak.argmin(x, axis=1)` (use [`nan_argmin`] to skip all `NaN`s including leading ones).
/// <https://awkward-array.org/doc/main/reference/generated/ak.argmin.html>
pub fn argmin<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Vec<Option<usize>> {
    lists::extreme_at(offsets, values, false)
}

/// Event-local 0-based position of the maximum element in each event's list, or `None` for
/// an empty list.
///
/// Delegates to [`lists::extreme_at`]`(offsets, values, true)`: ties go to the first
/// element, a leading `NaN` is never replaced, and later `NaN`s are skipped, matching
/// `ak.argmax(x, axis=1)` (use [`nan_argmax`] to skip all `NaN`s including leading ones).
/// <https://awkward-array.org/doc/main/reference/generated/ak.argmax.html>
pub fn argmax<T: PartialOrd + Copy>(offsets: &[usize], values: &[T]) -> Vec<Option<usize>> {
    lists::extreme_at(offsets, values, true)
}

/// Event-local 0-based position of the minimum non-`NaN` element in each event's list, or
/// `None` if the list is empty or contains only `NaN` values.
///
/// Skips every `NaN` (including leading `NaN`s); ties among equal non-`NaN` values go to the
/// first. Supports `offsets[0] > 0`.
///
/// Reproduces `ak.nanargmin(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.nanargmin.html>
pub fn nan_argmin<F: Float>(offsets: &[usize], values: &[F]) -> Vec<Option<usize>> {
    check_offsets(offsets, values.len(), "reduce::nan_argmin");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let mut best: Option<(usize, f64)> = None;
        for (local, &raw) in values[members(offsets, event)].iter().enumerate() {
            let v = raw.to_f64();
            if v.is_nan() {
                continue;
            }
            match best {
                None => best = Some((local, v)),
                Some((_, cur)) if v < cur => best = Some((local, v)),
                _ => {}
            }
        }
        out.push(best.map(|(idx, _)| idx));
    }
    out
}

/// Event-local 0-based position of the maximum non-`NaN` element in each event's list, or
/// `None` if the list is empty or contains only `NaN` values.
///
/// Skips every `NaN` (including leading `NaN`s); ties among equal non-`NaN` values go to the
/// first. Supports `offsets[0] > 0`.
///
/// Reproduces `ak.nanargmax(x, axis=1)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.nanargmax.html>
pub fn nan_argmax<F: Float>(offsets: &[usize], values: &[F]) -> Vec<Option<usize>> {
    check_offsets(offsets, values.len(), "reduce::nan_argmax");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let mut best: Option<(usize, f64)> = None;
        for (local, &raw) in values[members(offsets, event)].iter().enumerate() {
            let v = raw.to_f64();
            if v.is_nan() {
                continue;
            }
            match best {
                None => best = Some((local, v)),
                Some((_, cur)) if v > cur => best = Some((local, v)),
                _ => {}
            }
        }
        out.push(best.map(|(idx, _)| idx));
    }
    out
}

/// Arithmetic mean of each event's list in `f64`, or `None` for an empty list.
///
/// `NaN` propagates (`Some(NaN)`). Accepts `&[f32]` or `&[f64]` via [`Float`] and supports
/// `offsets[0] > 0`.
///
/// Reproduces `ak.mean(x, axis=1, mask_identity=True)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.mean.html>
pub fn mean<F: Float>(offsets: &[usize], values: &[F]) -> Vec<Option<f64>> {
    check_offsets(offsets, values.len(), "reduce::mean");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let slice = &values[members(offsets, event)];
        if slice.is_empty() {
            out.push(None);
            continue;
        }
        let mut acc = 0.0_f64;
        for &v in slice {
            acc += v.to_f64();
        }
        out.push(Some(acc / (slice.len() as f64)));
    }
    out
}

/// Numerically stable two-pass variance of each event's list in `f64` with `ddof` delta
/// degrees of freedom, returning `None` when the event has `n <= ddof` elements.
///
/// Computes `mean = (1/n) sum(x)` then `(1/(n - ddof)) sum((x - mean)^2)` in `f64`, avoiding
/// catastrophic cancellation for large offsets. `NaN` and `±inf` inputs produce `Some(NaN)`,
/// matching NumPy. Supports `offsets[0] > 0`.
///
/// Reproduces `ak.var(x, axis=1, ddof=ddof, mask_identity=True)` (with `n <= ddof` returning
/// `None` instead of `NaN`).
/// <https://awkward-array.org/doc/main/reference/generated/ak.var.html>
pub fn var<F: Float>(offsets: &[usize], values: &[F], ddof: usize) -> Vec<Option<f64>> {
    check_offsets(offsets, values.len(), "reduce::var");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let slice = &values[members(offsets, event)];
        let n = slice.len();
        if n <= ddof {
            out.push(None);
            continue;
        }
        let mut acc = 0.0_f64;
        for &v in slice {
            acc += v.to_f64();
        }
        let mu = acc / (n as f64);
        let mut sq = 0.0_f64;
        for &v in slice {
            let d = v.to_f64() - mu;
            sq += d * d;
        }
        out.push(Some(sq / ((n - ddof) as f64)));
    }
    out
}

/// Standard deviation (`sqrt(var)`) of each event's list in `f64` with `ddof` delta degrees
/// of freedom, returning `None` when the event has `n <= ddof` elements.
///
/// Uses the numerically stable two-pass [`var`] followed by `f64::sqrt`. Supports
/// `offsets[0] > 0`.
///
/// Reproduces `ak.std(x, axis=1, ddof=ddof, mask_identity=True)`.
/// <https://awkward-array.org/doc/main/reference/generated/ak.std.html>
pub fn std<F: Float>(offsets: &[usize], values: &[F], ddof: usize) -> Vec<Option<f64>> {
    var(offsets, values, ddof)
        .into_iter()
        .map(|opt| opt.map(f64::sqrt))
        .collect()
}

/// Peak-to-peak range (`max - min`) of each event's list in `f64`, or `None` for an empty
/// list.
///
/// **Deliberate IEEE-safe divergence from Awkward 2.12:** Awkward's `ak.ptp([[nan]])` leaks
/// `-inf` because it subtracts `(-inf) - (+inf)`. Here `ptp` **never leaks `-inf`**: empty
/// lists return `None`, and any `NaN` in an event propagates as `Some(NaN)` (matching
/// `np.ptp`). Supports `offsets[0] > 0`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.ptp.html>
pub fn ptp<F: Float>(offsets: &[usize], values: &[F]) -> Vec<Option<f64>> {
    check_offsets(offsets, values.len(), "reduce::ptp");
    let n_events = events(offsets);
    let mut out = Vec::with_capacity(n_events);
    for event in 0..n_events {
        let slice = &values[members(offsets, event)];
        let Some(&first) = slice.first() else {
            out.push(None);
            continue;
        };
        let mut lo = first.to_f64();
        let mut hi = lo;
        if lo.is_nan() {
            out.push(Some(f64::NAN));
            continue;
        }
        let mut saw_nan = false;
        for &raw in &slice[1..] {
            let v = raw.to_f64();
            if v.is_nan() {
                saw_nan = true;
                break;
            }
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        out.push(Some(if saw_nan { f64::NAN } else { hi - lo }));
    }
    out
}

// ============================================================================
// Flat scan & set operations
// ============================================================================

/// Cumulative prefix sum of `values` in `f64`.
///
/// `NaN` poisons all subsequent outputs. Accepts `&[f32]` or `&[f64]` via [`Float`].
///
/// Reproduces `np.cumsum(values)` in 64-bit precision.
/// <https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html>
pub fn cumsum<F: Float>(values: &[F]) -> Vec<f64> {
    let mut out = Vec::with_capacity(values.len());
    let mut acc = 0.0_f64;
    for &v in values {
        acc += v.to_f64();
        out.push(acc);
    }
    out
}

/// First discrete difference `values[i + 1] - values[i]` in `f64` (length
/// `values.len().saturating_sub(1)`).
///
/// Accepts `&[f32]` or `&[f64]` via [`Float`].
///
/// Reproduces `np.diff(values)` in 64-bit precision.
/// <https://numpy.org/doc/stable/reference/generated/numpy.diff.html>
pub fn diff<F: Float>(values: &[F]) -> Vec<f64> {
    if values.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(values.len() - 1);
    for pair in values.windows(2) {
        out.push(pair[1].to_f64() - pair[0].to_f64());
    }
    out
}

/// Elementwise set membership test: returns `true` at `i` iff `test` contains a value equal
/// to `values[i]` under [`PartialEq`].
///
/// Because `NaN != NaN`, `NaN` values always yield `false` even if `test` contains `NaN`,
/// matching `np.isin`.
///
/// Reproduces `np.isin(values, test)`.
/// <https://numpy.org/doc/stable/reference/generated/numpy.isin.html>
pub fn isin<T: PartialEq>(values: &[T], test: &[T]) -> Vec<bool> {
    values.iter().map(|v| test.contains(v)).collect()
}

// ============================================================================
// Fluent JaggedSlice methods
// ============================================================================

impl<'a, T> JaggedSlice<'a, T> {
    /// Sum of each event's list in `f64` (`0.0` for empty events).
    ///
    /// Delegates to [`sum`].
    pub fn sum(self) -> Vec<f64>
    where
        T: Float,
    {
        sum(self.offsets(), self.values())
    }

    /// Exact integer sum of each event's list accumulated in `i64` (`0` for empty events).
    ///
    /// Delegates to [`sum_int`].
    pub fn sum_int(self) -> Vec<i64>
    where
        T: Into<i64> + Copy,
    {
        sum_int(self.offsets(), self.values())
    }

    /// Product of each event's list in `f64` (`1.0` for empty events).
    ///
    /// Delegates to [`prod`].
    pub fn prod(self) -> Vec<f64>
    where
        T: Float,
    {
        prod(self.offsets(), self.values())
    }

    /// Counts non-zero floating-point elements in each event (`NaN` counts as non-zero).
    ///
    /// Delegates to [`count_nonzero`].
    pub fn count_nonzero(self) -> Vec<usize>
    where
        T: Float,
    {
        count_nonzero(self.offsets(), self.values())
    }

    /// Minimum element of each event (`None` if empty; propagates `NaN`, never leaks `±inf`).
    ///
    /// Delegates to [`min`].
    pub fn min(self) -> Vec<Option<T>>
    where
        T: PartialOrd + Copy,
    {
        min(self.offsets(), self.values())
    }

    /// Maximum element of each event (`None` if empty; propagates `NaN`, never leaks `±inf`).
    ///
    /// Delegates to [`max`].
    pub fn max(self) -> Vec<Option<T>>
    where
        T: PartialOrd + Copy,
    {
        max(self.offsets(), self.values())
    }

    /// Minimum non-`NaN` element of each event in `f64` (`None` if empty or all-`NaN`).
    ///
    /// Delegates to [`nan_min`].
    pub fn nan_min(self) -> Vec<Option<f64>>
    where
        T: Float,
    {
        nan_min(self.offsets(), self.values())
    }

    /// Maximum non-`NaN` element of each event in `f64` (`None` if empty or all-`NaN`).
    ///
    /// Delegates to [`nan_max`].
    pub fn nan_max(self) -> Vec<Option<f64>>
    where
        T: Float,
    {
        nan_max(self.offsets(), self.values())
    }

    /// Event-local 0-based index of the minimum element in each event (`ak.argmin`).
    ///
    /// Delegates to [`argmin`].
    pub fn argmin(self) -> Vec<Option<usize>>
    where
        T: PartialOrd + Copy,
    {
        argmin(self.offsets(), self.values())
    }

    /// Event-local 0-based index of the maximum element in each event (`ak.argmax`).
    ///
    /// Delegates to [`argmax`].
    pub fn argmax(self) -> Vec<Option<usize>>
    where
        T: PartialOrd + Copy,
    {
        argmax(self.offsets(), self.values())
    }

    /// Event-local 0-based index of the minimum non-`NaN` element in each event
    /// (`ak.nanargmin`).
    ///
    /// Delegates to [`nan_argmin`].
    pub fn nan_argmin(self) -> Vec<Option<usize>>
    where
        T: Float,
    {
        nan_argmin(self.offsets(), self.values())
    }

    /// Event-local 0-based index of the maximum non-`NaN` element in each event
    /// (`ak.nanargmax`).
    ///
    /// Delegates to [`nan_argmax`].
    pub fn nan_argmax(self) -> Vec<Option<usize>>
    where
        T: Float,
    {
        nan_argmax(self.offsets(), self.values())
    }

    /// Arithmetic mean of each event's list in `f64` (`None` if empty).
    ///
    /// Delegates to [`mean`].
    pub fn mean(self) -> Vec<Option<f64>>
    where
        T: Float,
    {
        mean(self.offsets(), self.values())
    }

    /// Two-pass variance of each event's list in `f64` (`None` when `n <= ddof`).
    ///
    /// Delegates to [`var`].
    pub fn var(self, ddof: usize) -> Vec<Option<f64>>
    where
        T: Float,
    {
        var(self.offsets(), self.values(), ddof)
    }

    /// Standard deviation of each event's list in `f64` (`None` when `n <= ddof`).
    ///
    /// Delegates to [`std()`].
    pub fn std(self, ddof: usize) -> Vec<Option<f64>>
    where
        T: Float,
    {
        std(self.offsets(), self.values(), ddof)
    }

    /// Peak-to-peak range (`max - min`) of each event's list in `f64` (`None` if empty;
    /// propagates `NaN`, never leaks `-inf`).
    ///
    /// Delegates to [`ptp`].
    pub fn ptp(self) -> Vec<Option<f64>>
    where
        T: Float,
    {
        ptp(self.offsets(), self.values())
    }
}

impl<'a> JaggedSlice<'a, bool> {
    /// Returns `true` for each event containing at least one `true` (`false` if empty).
    ///
    /// Delegates to [`any`].
    pub fn any(self) -> Vec<bool> {
        any(self.offsets(), self.values())
    }

    /// Returns `true` for each event where every element is `true` (`true` if empty).
    ///
    /// Delegates to [`all`].
    pub fn all(self) -> Vec<bool> {
        all(self.offsets(), self.values())
    }

    /// Counts `true` elements in each event (`0` if empty).
    ///
    /// Delegates to [`count_true`].
    pub fn count_true(self) -> Vec<usize> {
        count_true(self.offsets(), self.values())
    }
}

impl<'a, T> JaggedSlice<'a, Option<T>> {
    /// Counts non-`None` elements in each event (`ak.count`).
    ///
    /// Delegates to [`count_some`].
    pub fn count_some(self) -> Vec<usize> {
        count_some(self.offsets(), self.values())
    }

    /// Removes all `None` elements from each event, returning a normalized [`Jagged`].
    ///
    /// Delegates to [`lists::drop_none`].
    pub fn drop_none(self) -> Jagged<T>
    where
        T: Copy,
    {
        lists::drop_none(self.offsets(), self.values())
    }

    /// Replaces every `None` element with `fill`, preserving event boundaries in a normalized
    /// [`Jagged`].
    ///
    /// Reproduces `ak.fill_none(x, fill, axis=1)`.
    pub fn fill_none(self, fill: T) -> Jagged<T>
    where
        T: Copy,
    {
        Jagged {
            offsets: normalize_offsets(self.offsets()),
            values: lists::fill_none(self.active_values(), fill),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_products_booleans_and_counts() {
        // Sliced non-zero offsets[0] = 2:
        // Event 0: [1.5, 2.5, 4.0]
        // Event 1: []
        // Event 2: [2.0, NaN]
        let off = [2, 5, 5, 7];
        let vals_f32 = [99.0_f32, 98.0, 1.5, 2.5, 4.0, 2.0, f32::NAN];
        let s = sum(&off, &vals_f32);
        assert_eq!(s[0], 8.0);
        assert_eq!(s[1], 0.0);
        assert!(s[2].is_nan());

        let p = prod(&off, &vals_f32);
        assert_eq!(p[0], 15.0);
        assert_eq!(p[1], 1.0);
        assert!(p[2].is_nan());

        let ints_i16 = [99_i16, 98, -3, 10, 5, 7, -7];
        assert_eq!(sum_int(&off, &ints_i16), [12, 0, 0]);
        let ints_u8 = [0_u8, 0, 200, 100, 50, 1, 2];
        assert_eq!(sum_int(&off, &ints_u8), [350, 0, 3]);

        let flags = [true, false, true, false, true, false, false];
        assert_eq!(any(&off, &flags), [true, false, false]);
        assert_eq!(all(&off, &flags), [false, true, false]);
        assert_eq!(count_true(&off, &flags), [2, 0, 0]);

        let opts = [Some(0.0), None, Some(1.0), None, Some(f64::NAN), None, None];
        assert_eq!(count_some(&off, &opts), [2, 0, 0]);

        let nz = [0.0_f32, 0.0, 0.0, -0.0, f32::NAN, f32::INFINITY, 0.0];
        assert_eq!(count_nonzero(&off, &nz), [1, 0, 1]);

        // Empty offsets &[] return empty Vec.
        assert!(sum::<f64>(&[], &[]).is_empty());
        assert!(sum_int::<i32>(&[], &[]).is_empty());
        assert!(prod::<f64>(&[], &[]).is_empty());
        assert!(any(&[], &[]).is_empty());
        assert!(all(&[], &[]).is_empty());
        assert!(count_true(&[], &[]).is_empty());
        assert!(count_some::<i32>(&[], &[]).is_empty());
        assert!(count_nonzero::<f64>(&[], &[]).is_empty());
    }

    #[test]
    fn extrema_never_leak_inf_and_handle_nan_consistently() {
        // Events (offsets[0] = 1):
        //   0: [3.0, 1.0, 2.0]
        //   1: []
        //   2: [NaN]
        //   3: [NaN, 2.0]
        //   4: [2.0, NaN, 1.0]
        let off = [1, 4, 4, 5, 7, 10];
        let vals = [
            -999.0_f64,
            3.0,
            1.0,
            2.0,
            f64::NAN,
            f64::NAN,
            2.0,
            2.0,
            f64::NAN,
            1.0,
        ];

        let mins = min(&off, &vals);
        assert_eq!(mins[0], Some(1.0));
        assert_eq!(mins[1], None);
        assert!(mins[2].unwrap().is_nan());
        assert!(mins[3].unwrap().is_nan());
        assert!(mins[4].unwrap().is_nan());

        let maxs = max(&off, &vals);
        assert_eq!(maxs[0], Some(3.0));
        assert_eq!(maxs[1], None);
        assert!(maxs[2].unwrap().is_nan());
        assert!(maxs[3].unwrap().is_nan());
        assert!(maxs[4].unwrap().is_nan());

        let nmins = nan_min(&off, &vals);
        assert_eq!(nmins, [Some(1.0), None, None, Some(2.0), Some(1.0)]);

        let nmaxs = nan_max(&off, &vals);
        assert_eq!(nmaxs, [Some(3.0), None, None, Some(2.0), Some(2.0)]);

        // argmin/argmax follow ak.argmin/ak.argmax (leading NaN sticks, middle NaN skipped).
        assert_eq!(
            argmin(&off, &vals),
            [Some(1), None, Some(0), Some(0), Some(2)]
        );
        assert_eq!(
            argmax(&off, &vals),
            [Some(0), None, Some(0), Some(0), Some(0)]
        );

        // nan_argmin/nan_argmax skip ALL NaNs (all-NaN -> None).
        assert_eq!(
            nan_argmin(&off, &vals),
            [Some(1), None, None, Some(1), Some(2)]
        );
        assert_eq!(
            nan_argmax(&off, &vals),
            [Some(0), None, None, Some(1), Some(0)]
        );

        // Whole numbers past 2^53 stay exact in min/max/argmin/argmax.
        let big = 1_i64 << 53;
        let bigs = [big + 1, big];
        assert_eq!(min(&[0, 2], &bigs), [Some(big)]);
        assert_eq!(max(&[0, 2], &bigs), [Some(big + 1)]);
        assert_eq!(argmin(&[0, 2], &bigs), [Some(1)]);
        assert_eq!(argmax(&[0, 2], &bigs), [Some(0)]);
    }

    #[test]
    fn statistics_mean_var_std_and_ptp() {
        // Test numerical stability of two-pass var on large offset [1e9, 1e9+1, 1e9+2].
        let off = [1, 4, 5, 5, 7, 9];
        let vals = [
            0.0_f64,
            1e9,
            1e9 + 1.0,
            1e9 + 2.0, // event 0: len 3, mean=1e9+1, var(0)=2/3, var(1)=1.0, ptp=2.0
            42.0,      // event 1: len 1, var(0)=0.0, var(1)=None, ptp=0.0
            // event 2: len 0 -> None
            f64::NAN,
            3.0, // event 3: has NaN -> Some(NaN)
            f64::INFINITY,
            f64::INFINITY, // event 4: inf - inf -> Some(NaN)
        ];

        let m = mean(&off, &vals);
        assert_eq!(m[0], Some(1e9 + 1.0));
        assert_eq!(m[1], Some(42.0));
        assert_eq!(m[2], None);
        assert!(m[3].unwrap().is_nan());
        assert_eq!(m[4], Some(f64::INFINITY));

        let v0 = var(&off, &vals, 0);
        assert!((v0[0].unwrap() - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(v0[1], Some(0.0));
        assert_eq!(v0[2], None);
        assert!(v0[3].unwrap().is_nan());
        assert!(v0[4].unwrap().is_nan());

        let v1 = var(&off, &vals, 1);
        assert!((v1[0].unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(v1[1], None);
        assert_eq!(v1[2], None);
        assert!(v1[3].unwrap().is_nan());

        let s1 = std(&off, &vals, 1);
        assert!((s1[0].unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(s1[1], None);
        assert_eq!(s1[2], None);

        let r = ptp(&off, &vals);
        assert_eq!(r[0], Some(2.0));
        assert_eq!(r[1], Some(0.0));
        assert_eq!(r[2], None);
        assert!(r[3].unwrap().is_nan());
        assert!(r[4].unwrap().is_nan());

        // Single-NaN ptp returns Some(NaN), never -inf.
        let ptp_nan = ptp(&[0, 1], &[f64::NAN]);
        assert!(ptp_nan[0].unwrap().is_nan());
    }

    #[test]
    fn scans_and_set_membership() {
        let cs = cumsum(&[1.0_f32, 2.5, f32::NAN, 4.0]);
        assert_eq!(cs[0], 1.0);
        assert_eq!(cs[1], 3.5);
        assert!(cs[2].is_nan());
        assert!(cs[3].is_nan());
        assert!(cumsum::<f64>(&[]).is_empty());

        assert_eq!(diff(&[1.0_f32, 3.5, 2.0, 10.0]), [2.5, -1.5, 8.0]);
        assert!(diff::<f64>(&[]).is_empty());
        assert!(diff(&[5.0_f64]).is_empty());

        assert_eq!(
            isin(&[11, 13, 22, -13], &[11, 13, 15]),
            [true, true, false, false]
        );
        assert_eq!(isin(&[f64::NAN, 1.0], &[f64::NAN, 1.0]), [false, true]);
    }

    #[test]
    fn jagged_slice_fluent_reduction_methods() {
        let off = [0, 3, 3, 5];
        let vals = [1.0_f32, 2.0, 3.0, f32::NAN, 4.0];
        let view = JaggedSlice::new(&off, &vals);
        assert_eq!(view.sum()[0], 6.0);
        assert_eq!(view.sum()[1], 0.0);
        assert!(view.sum()[2].is_nan());
        assert_eq!(view.prod()[0], 6.0);
        assert_eq!(view.count_nonzero(), [3, 0, 2]);
        assert_eq!(view.min()[0], Some(1.0));
        assert_eq!(view.max()[0], Some(3.0));
        assert_eq!(view.nan_min(), [Some(1.0), None, Some(4.0)]);
        assert_eq!(view.nan_max(), [Some(3.0), None, Some(4.0)]);
        assert_eq!(view.argmin(), [Some(0), None, Some(0)]);
        assert_eq!(view.argmax(), [Some(2), None, Some(0)]);
        assert_eq!(view.nan_argmin(), [Some(0), None, Some(1)]);
        assert_eq!(view.nan_argmax(), [Some(2), None, Some(1)]);
        assert_eq!(view.mean()[0], Some(2.0));
        assert_eq!(view.var(1)[0], Some(1.0));
        assert_eq!(view.std(1)[0], Some(1.0));
        assert_eq!(view.ptp()[0], Some(2.0));

        let ints = [1_i32, 2, 3, 4, 5];
        assert_eq!(JaggedSlice::new(&off, &ints).sum_int(), [6, 0, 9]);

        let flags = [true, false, true, false, false];
        let bview = JaggedSlice::new(&off, &flags).slice_events(1..3);
        assert_eq!(bview.any(), [false, false]);
        assert_eq!(bview.all(), [true, false]);
        assert_eq!(bview.count_true(), [0, 0]);

        let opts = [Some(10), None, Some(20), None, Some(30)];
        let oview = JaggedSlice::new(&off, &opts).slice_events(1..3);
        assert_eq!(oview.count_some(), [0, 1]);
        assert_eq!(
            oview.drop_none(),
            Jagged {
                offsets: vec![0, 0, 1],
                values: vec![30]
            }
        );
        assert_eq!(
            oview.fill_none(-1),
            Jagged {
                offsets: vec![0, 0, 2],
                values: vec![-1, 30]
            }
        );
    }

    #[test]
    fn f32_widening_matches_f64_bit_for_bit_and_trailing_nan() {
        let off = [1, 4, 4, 7, 10];
        let vals_f32 = [
            0.0_f32,
            1.25,
            2.5,
            3.75,
            1.0,
            2.0,
            f32::NAN, // trailing NaN
            f32::NAN,
            f32::NAN,
            f32::NAN, // all NaN
        ];
        let vals_f64: Vec<f64> = vals_f32.iter().map(|&x| x as f64).collect();

        let eq_opt_f64 = |a: &[Option<f64>], b: &[Option<f64>]| {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                match (x, y) {
                    (None, None) => {}
                    (Some(xv), Some(yv)) if xv.is_nan() && yv.is_nan() => {}
                    (Some(xv), Some(yv)) => assert_eq!(xv.to_bits(), yv.to_bits()),
                    _ => panic!("mismatch: {x:?} vs {y:?}"),
                }
            }
        };
        let eq_vec_f64 = |a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len());
            for (xv, yv) in a.iter().zip(b) {
                if xv.is_nan() && yv.is_nan() {
                    continue;
                }
                assert_eq!(xv.to_bits(), yv.to_bits());
            }
        };

        eq_vec_f64(&sum(&off, &vals_f32), &sum(&off, &vals_f64));
        eq_vec_f64(&prod(&off, &vals_f32), &prod(&off, &vals_f64));
        eq_opt_f64(&nan_min(&off, &vals_f32), &nan_min(&off, &vals_f64));
        eq_opt_f64(&nan_max(&off, &vals_f32), &nan_max(&off, &vals_f64));
        assert_eq!(nan_argmin(&off, &vals_f32), nan_argmin(&off, &vals_f64));
        assert_eq!(nan_argmax(&off, &vals_f32), nan_argmax(&off, &vals_f64));
        eq_opt_f64(&mean(&off, &vals_f32), &mean(&off, &vals_f64));
        eq_opt_f64(&var(&off, &vals_f32, 0), &var(&off, &vals_f64, 0));
        eq_opt_f64(&var(&off, &vals_f32, 1), &var(&off, &vals_f64, 1));
        eq_opt_f64(&std(&off, &vals_f32, 1), &std(&off, &vals_f64, 1));
        eq_opt_f64(&ptp(&off, &vals_f32), &ptp(&off, &vals_f64));
        eq_vec_f64(&cumsum(&vals_f32), &cumsum(&vals_f64));
        eq_vec_f64(&diff(&vals_f32), &diff(&vals_f64));
        assert_eq!(
            count_nonzero(&off, &vals_f32),
            count_nonzero(&off, &vals_f64)
        );

        // Trailing NaN propagates in min, max, ptp, mean, var, std; skipped in nan_*.
        let mins = min(&off, &vals_f32);
        assert!(mins[2].unwrap().is_nan());
        assert!(mins[3].unwrap().is_nan());
        assert_eq!(nan_min(&off, &vals_f32)[2], Some(1.0));
        assert_eq!(nan_min(&off, &vals_f32)[3], None);
        assert_eq!(nan_max(&off, &vals_f32)[2], Some(2.0));
        assert_eq!(nan_max(&off, &vals_f32)[3], None);
        assert!(ptp(&off, &vals_f32)[2].unwrap().is_nan());
        assert!(ptp(&off, &vals_f32)[3].unwrap().is_nan());

        // Zero-event non-zero base offset &[5].
        let z = [5usize];
        assert!(sum(&z, &vals_f32).is_empty());
        assert!(min(&z, &vals_f32).is_empty());
        assert!(nan_min(&z, &vals_f32).is_empty());
        assert!(ptp(&z, &vals_f32).is_empty());
    }
}
