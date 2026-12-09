# hep-columns

Zero-dependency, deterministic columnar operations on HEP event and jagged arrays in pure safe Rust (`#![forbid(unsafe_code)]`): angular separations, four-momenta and Lorentz boosts, filtering, per-event reductions, sorting, gathering, combinatorics, generator genealogy, ΔR matching and overlap removal, bit unpacking, cutflows, event weights, luminosity masks, and histogramming.

Each operation is the Rust counterpart of one NumPy, Awkward Array, coffea, or vector call, and reproduces its result except where documented otherwise. Floating-point arithmetic runs in 64 bits (`f64`), widening `f32` NanoAOD slices losslessly in registers without allocating a copy; whole numbers are compared as whole numbers.

**`3.x` stability guarantee:** All transcendental kernels are vendored in pure safe Rust from IEEE-754 `libm 0.2.16`, guaranteeing bit-for-bit (`0 ULP`) cross-platform determinism across architectures and releases with zero default dependencies. Public error enums (`LayoutError`, `HistFillError`, `RootColumnError`, `ArrowColumnError`) are `#[non_exhaustive]` so minor releases can add variants without breaking downstream callers. Core zero-dependency APIs remain source- and bit-for-bit compatible with `1.x`/`2.x`; the `3.0` major bump reflects upgrading the public optional dependencies to `hep-hist 0.3` and `hep-root 0.8`.

Checked against NumPy 2.5.1, Awkward Array 2.12.0, coffea 2026.7.0, and vector 1.8.1. Minimum Rust version: 1.88 (default zero-dependency build works on older toolchains; the optional `arrow` feature requires Rust 1.88).

## 1. Data layout, prelude, views, and plans

A column holds either one value per event as a slice of length *N*, or one list per event as `(offsets, values)`: `offsets` has *N* + 1 monotonically non-decreasing entries, and event *e* owns `values[offsets[e]..offsets[e + 1]]`. This matches Awkward Array's `ListOffsetArray` directly—including sliced arrays where `offsets[0] > 0`—so no conversion is needed in either direction. Import `hep_columns::prelude::*` for the core types, traits, views, plans, and bookkeeping structs.

| item | purpose |
|---|---|
| `prelude` | convenience re-exports (`use hep_columns::prelude::*;`) of layout helpers, traits, views, plans, `Momentum`, `Transverse`, `Particles`, `OwnedParticles`, `Directions`, `Match`, and `analysis` types |
| `events`, `members` | event count `offsets.len().saturating_sub(1)` and event slice range `offsets[e]..offsets[e + 1]` |
| `counts`, `counts_to_offsets`, `validate_offsets` | per-event lengths (`ak.num`), NanoAOD `nJet`→`offsets` prefix sum, layout checking (`LayoutError`) |
| `Jagged<T>` | owned normalized `(offsets, values)` result: `as_slice`, `events`, `len`, `is_empty`, `event`, `iter_events`, `map`, and `j[e]` indexing |
| `JaggedSlice<'a, T>` | zero-copy validated view: `new`, `try_new`, `events`, `len`, `is_empty`, `offsets`, `values`, `active_values`, `event`, `iter_events`, `slice_events`, `counts`, `map`, plus fluent filtering, sorting, gathering, and reduction methods |
| `Selection` | reusable multi-column compaction plan (`events`, `len`, `is_empty`, `apply`, `apply_flat`) |
| `Order` | typed per-event local permutation plan (`events`, `len`, `is_empty`, `apply`) |
| `Pairs`, `Triplets`, `CartesianPairs` | index tables of global positions (`events`, `len`, `is_empty`, `filter`) |
| `Float`, `IndexValue`, `BitInt` | sealed zero-copy input traits for `f32`/`f64`, signed/unsigned/`Option<usize>` indices, and `u8`–`u64`/`i8`–`i64` bitfields |

```rust
use hep_columns::prelude::*;
use hep_columns::validate_offsets;

// Jet pt in three events: [[65, 22, 41], [], [120, 35]], built from NanoAOD nJet counts.
let offsets = counts_to_offsets(&[3u32, 0, 2]);
let pt: [f32; 5] = [65.0, 22.0, 41.0, 120.0, 35.0];
assert!(validate_offsets(&offsets, pt.len()).is_ok());
assert_eq!((events(&offsets), counts(&offsets)), (3, vec![3, 0, 2]));
assert_eq!(&pt[members(&offsets, 2)], [120.0, 35.0]);

let view = JaggedSlice::new(&offsets, &pt);
let tail = view.slice_events(1..3); // zero-copy slice with offsets[0] == 3
assert_eq!(tail.active_values(), [120.0, 35.0]);
assert_eq!(tail.sum(), [0.0, 155.0]);
```

## 2. Angular separations (`angles`)

All angular kernels evaluate in `f64`, widening `f32` slices inline. `delta_phi(a, b)` wraps `a - b` into [−π, π] (+π only where adding 2π to a tiny negative remainder rounds to 2π) using a branchless fast path bit-for-bit identical (0 ULP) to Python's `(a - b + pi) % (2*pi) - pi`. Slice kernels check 256-element chunks for branchless auto-vectorization; `delta_r` propagates `NaN` from either coordinate (matching coffea/vector rather than `np.hypot(inf, nan) == +inf`).

| function | computes | reproduces |
|---|---|---|
| `delta_phi`, `delta_eta` | wrapped `a - b` in [−π, π]; `eta_a - eta_b` | `a.delta_phi(b)`, `a.deltaeta(b)` |
| `delta_r2`, `delta_r` | Δ*η*² + Δ*φ*² and √(Δ*η*² + Δ*φ*²) | `a.delta_r2(b)`, `a.delta_r(b)` |
| `delta_rapidity_phi2`, `delta_rapidity_phi` | boost-invariant Δ*y*² + Δ*φ*² and its square root | FastJet / vector rapidity Δ*R* |
| `delta_phi_slice`, `delta_eta_slice`, `delta_r2_slice`, `delta_r_slice` | elementwise slice versions over `&[F: Float]` | vectorized `a.delta_phi(b)` etc. |
| `delta_phi_to_event`, `delta_r_to_event`, `delta_r2_to_event` | jagged object column vs per-event scalar (e.g. `MET_phi`) | `jets.delta_phi(events.MET)` |

```rust
use hep_columns::angles::{delta_eta, delta_phi, delta_phi_to_event, delta_r, delta_r2};

assert!((delta_phi(3.0, -3.0) - (6.0 - 2.0 * std::f64::consts::PI)).abs() < 1e-15);
assert!((delta_r(0.5, 0.1, 0.4, 0.2) - 0.02_f64.sqrt()).abs() < 1e-15);
assert!((delta_r2(0.5, 0.1, 0.4, 0.2) - 0.02).abs() < 1e-15);
assert_eq!(delta_eta(1.5, -0.5), 2.0);

// Broadcast event MET_phi = [0.1, -3.0] across jagged Jet_phi [[0.1, 0.5], [3.0]].
let dphi = delta_phi_to_event(&[0, 2, 3], &[0.1_f32, 0.5, 3.0], &[0.1_f32, -3.0]);
assert_eq!(dphi.values[0], 0.0);
assert!(dphi.values[2].abs() < 0.3);
```

## 3. Four-momenta, transverse vectors, and particle views (`vectors`)

### Scalar `Momentum` and `Transverse`

`Momentum { e, px, py, pz }` uses the Minkowski metric (+ − − −). Constructors are `from_detector(pt, eta, phi, mass)` (clamping spacelike *p*² + *m*|*m*| < 0 to *E* = 0 as `vector` does, while keeping `NaN`), `from_pt_eta_phi_e`, and `from_cartesian`. Algebra provides `plus`, `minus`, `scale`, `neg3`, standard `+`/`-`/`*`/`/`/`Sum` operators, and `Transverse { px, py }` (`from_pt_phi`, `from_cartesian`, `plus`, `minus`, `scale`, `pt2`, `pt`, `phi`, `delta_phi`) for 2D MET/MHT/recoil arithmetic.

| method / function | definition | convention / counterpart |
|---|---|---|
| `mass2`, `mass` | *E*² − *p*²; sign(*m*²) √\|*m*²\| | spacelike sum keeps negative mass (`vector`'s `tau2`, `tau`) |
| `pt2`, `pt`, `p2`, `p` | *p*<sub>x</sub>² + *p*<sub>y</sub>², √*p*<sub>T</sub>², \|*p*\|², \|*p*\| | `rho2`, `rho`, `mag2`, `mag` |
| `phi`, `eta`, `theta`, `rapidity` | atan2(*p*<sub>y</sub>, *p*<sub>x</sub>); asinh(*p*<sub>z</sub>/*p*<sub>T</sub>); atan2(*p*<sub>T</sub>, *p*<sub>z</sub>); ½ ln((*E*+*p*<sub>z</sub>)/(*E*−*p*<sub>z</sub>)) | `eta` = 0 for zero momentum; `rapidity` = `NaN` for zero |
| `mt2`, `mt`, `et` | single-body *E*² − *p*<sub>z</sub>², √(*E*² − *p*<sub>z</sub>²), *E* *p*<sub>T</sub>/*p* | `vector`'s `mt2`, `mt`, `Et` |
| `beta`, `gamma` | \|*p*\|/*E*, *E*/*m* | `0.0` and `+inf` at zero four-momentum |
| `is_timelike`, `is_spacelike`, `is_lightlike` | `mass2() > 0`, `< 0`, `== 0` | metric sign predicates |
| `dot`, `dot3`, `cross3`, `unit3` | 4D Minkowski dot, 3D dot, 3D cross, 3D unit vector | `unit3` divides by 3D `p` (avoiding coffea's `ThreeVector.unit` 2D `pt` bug) |
| `delta_phi`, `delta_r2`, `delta_r` | angular separation between two `Momentum` values | `a.delta_phi(b)`, `a.delta_r2(b)`, `a.delta_r(b)` |
| `boost_vector`, `boost`, `boost_to_rest_of` | [*p*<sub>x</sub>/*E*, *p*<sub>y</sub>/*E*, *p*<sub>z</sub>/*E*]; active boost by β; rest-frame boost | `to_beta3`, `boost_beta3`, `boostCM_of` (direct 4-momentum form avoids 1 − β² cancellation) |
| `transverse_mass`, `transverse_mass_slice` | two-body √(2 *p*<sub>T1</sub> *p*<sub>T2</sub> (1 − cos Δ*φ*)) | lepton–MET *M*<sub>T</sub> (distinct from single-body `Momentum::mt`) |

### Columnar kinematics and `Particles` / `OwnedParticles`

Columnar functions accept `&[f32]` or `&[f64]` directly via `Float`, precompute Cartesian four-momenta in *O*(*n*) when pairs or triplets reuse particles (remaining 0-ULP identical to lazy sums), and parallelize automatically above work thresholds when the `rayon` feature is enabled:

- Per-event: `sum_per_event`, `mass_per_event`, `ht`, `mht`, `type1_met_shift`.
- Pairs, triplets, and cross-pairs: `pair_sum`, `pair_mass` (lazy/indexed slice forms), fused `pair_sums`, `pair_masses`, `triplet_masses`, and pre-selected `pair_sums_of`, `pair_masses_of`, `triplet_sums_of`, `triplet_masses_of`, `cross_pair_sums`, `cross_pair_masses`. (Note: a zero-*p*<sub>T</sub> pair sum has `phi() == 0.0` here, where `vector` keeps the first member's `phi`.)
- Zero-copy `Particles<'a, F>` (`new`, `try_new`, `massless`, `events`, `len`, `is_empty`, `offsets`, `pt`, `eta`, `phi`, `mass`) wraps `(offsets, pt, eta, phi, mass)` with fluent `filter`, `apply`, `filter_events`, `slice_prefix`, `concat`, `momentum`, `first_momentum`, `nth_momentum`, `sort_by_pt_desc`, `scale`, `sum_per_event`, `mass_per_event`, `ht`, `mht`, `pair_sums`, `pair_masses`, `pair_sums_of`, `pair_masses_of`, `triplet_sums_of`, `triplet_masses_of`, `cross_pair_sums`, `cross_pair_masses`, `cross_pair_sums_of`, `cross_pair_masses_of`, plus cross-module `directions`, `pairs`, `triplets`, `cartesian`, and `delta_phi_to_event`. Compaction returns `OwnedParticles<F>` (`as_view`, `events`, `len`, `is_empty`).

```rust
use hep_columns::vectors::{mass_per_event, sum_per_event, transverse_mass, Momentum, Particles};

// Two events: two massive particles, then none.
let offsets = [0, 2, 2];
let (pt, eta, phi, mass) = ([10.0, 20.0], [0.5, -1.0], [0.3, 2.0], [2.0, 1.0]);
let sums: Vec<Momentum> = sum_per_event(&offsets, &pt, &eta, &phi, Some(&mass)).collect();
assert!((sums[0].mass() - 31.760593931448305).abs() < 1e-12);
assert_eq!(mass_per_event(&offsets, &pt, &eta, &phi, Some(&mass))[1], 0.0);

let view = Particles::new(&offsets, &pt, &eta, &phi, Some(&mass));
assert_eq!(view.ht(), [30.0, 0.0]);
assert!((view.pair_masses().values[0] - sums[0].mass()).abs() < 1e-12);

// Two-body W transverse mass for back-to-back lepton (40 GeV) and MET (40 GeV): 80 GeV.
assert!((transverse_mass(40.0, 0.0, 40.0, std::f64::consts::PI) - 80.0).abs() < 1e-12);
```

## 4. Operations within and across lists (`lists`)

Most jagged operations below are also exposed directly as methods on `JaggedSlice`.

| group | functions | reproduces / notes |
|---|---|---|
| filtering & extraction | `select_mask`, `select_events`, `filter`, `filter_events`, `slice_prefix`, `firsts`, `nth`, `pad_none` | `x[mask]`, `x[evt_mask]`, `x[:, :k]`, `ak.firsts`, `ak.pad_none` |
| missing & elementwise | `drop_none`, `fill_none`, `where_slice`, `clip_slice`, `nan_to_num` | `ak.drop_none`, `ak.fill_none`, `np.where`, `np.clip` (never panics on `NaN` or `min > max`), `np.nan_to_num` |
| structure & stacking | `local_index`, `broadcast_event`, `flatten`, `join`, `concat_events`, `run_lengths` | `ak.local_index`, `ak.broadcast_arrays`, `ak.flatten`, `ak.concatenate(..., axis=1)` / `axis=0`, `ak.run_lengths` |
| ordering & gathering | `argsort_asc`, `argsort_desc`, `sort_asc`, `sort_desc`, `permute`, `take_indices`, `take_values`, `take_values_or`, `take_one` | stable sorts place **`NaN` first** in both directions (Awkward 2.12; NumPy puts `NaN` last); negative indices (NanoAOD `-1` sentinels) map to **`None` / `fill`** instead of wrapping from the end |
| combinatorics | `pairs`, `pair_count`, `triplets`, `triplet_count`, `combinations`, `cartesian`, `cartesian_count`, `disjoint_pair_of_pairs` | `ak.combinations(..., 2/3/k)`, `ak.cartesian`; `pairs` returns a symmetric `Pairs` table; `combinations(offsets, 0)` emits one empty tuple per event (`itertools.combinations`, where Awkward raises `ValueError`); `disjoint_pair_of_pairs` yields all 3·C(*n*, 4) non-overlapping 4-body pairings (`H → ZZ → 4ℓ`, `HH → 4b`) |
| `GenPart` genealogy | `distinct_parent`, `has_ancestor`, `children` | cycle-guarded native Rust equivalents of Coffea's Numba `GenParticle.distinctParent` / `children` |

```rust
use hep_columns::lists::{
    argsort_desc, distinct_parent, join, pair_count, pairs, take_indices, take_values_or, triplets,
};
use hep_columns::reduce::argmax;

let offsets = [0, 3, 3, 5];
let pt = [65.0, 22.0, 41.0, 120.0, 35.0];
assert_eq!(argmax(&offsets, &pt), [Some(0), None, Some(0)]);
assert_eq!(argsort_desc(&offsets, &pt).local_indices, [0, 2, 1, 0, 1]);

// NanoAOD -1 sentinels map safely to None (or a fill value) instead of wrapping from the end.
assert_eq!(take_indices(&offsets, &[0, 2, 2, 3], &[2_i16, -1, 1]).values, [Some(2), None, Some(4)]);
let btag = take_values_or(&offsets, &pt, &[0, 2, 2, 3], &[2_i16, -1, 1], -1.0);
assert_eq!(btag.values, [41.0, -1.0, 35.0]);

let joined = join(&[(&offsets[..], &pt[..]), (&[0, 0, 1, 1], &[30.0])]).unwrap();
assert_eq!(joined.offsets, [0, 3, 4, 6]);
assert_eq!(pair_count(&offsets), 4);
let p = pairs(&offsets);
assert_eq!(p.offsets, [0, 3, 3, 4]);
assert_eq!((&p.first[..], &p.second[..]), (&[0, 0, 1, 3][..], &[1, 2, 2, 4][..]));
assert_eq!(triplets(&offsets).len(), 1);

// GenPart copy chain: proton(2212) -> top(6) -> top(6) -> W(24)
assert_eq!(distinct_parent(&[0, 4], &[-1_i16, 0, 1, 2], &[2212, 6, 6, 24]).values, [None, Some(0), Some(0), Some(2)]);
```

## 5. Per-event reductions and scans (`reduce`)

Every per-event reduction accepts `&[f32]`/`&[f64]` (widening to `f64`) or whole numbers without float loss, supports `offsets[0] > 0`, and is also available as a method on `JaggedSlice`.

| functions | behavior / counterpart |
|---|---|
| `sum`, `sum_int`, `prod` | per-event `f64` sum (`0.0` empty), exact `i64` sum (`0` empty), `f64` product (`1.0` empty) |
| `any`, `all`, `count_true`, `count_some`, `count_nonzero` | boolean `any`/`all`, true count, `Some` count (`ak.count`), non-zero float count (`NaN` counts as non-zero) |
| `min`, `max`, `nan_min`, `nan_max` | **deliberate IEEE-safe divergence from Awkward 2.12**: `min`/`max` never leak `±inf` on `[[NaN]]` and propagate `NaN` as `Some(NaN)` (matching `np.min`/`np.max`); `nan_min`/`nan_max` skip `NaN` (`ak.nanmin`/`ak.nanmax`) |
| `argmin`, `argmax`, `nan_argmin`, `nan_argmax` | event-local positions (`ak.argmin`/`argmax` with sticky leading `NaN`; `nan_*` skips all `NaN`) |
| `mean`, `var`, `std`, `ptp` | two-pass centered `var`/`std` (`None` when *n* ≤ `ddof`, avoiding catastrophic cancellation); `ptp` never leaks `−inf` |
| `cumsum`, `diff`, `isin` | flat NumPy-compatible prefix sum, first differences, and set membership (`NaN` always `false`) |

```rust
use hep_columns::reduce::{argmax, cumsum, diff, isin, mean, min, nan_min, sum, var};

let offsets = [0, 3, 3, 5];
let vals = [10.0_f64, 20.0, 30.0, f64::NAN, 5.0];
assert_eq!(sum(&offsets, &vals)[0], 60.0);
assert_eq!(argmax(&offsets, &vals), [Some(2), None, Some(0)]);
assert!(min(&offsets, &vals)[2].unwrap().is_nan());
assert_eq!(nan_min(&offsets, &vals), [Some(10.0), None, Some(5.0)]);
assert_eq!(mean(&offsets, &vals)[0], Some(20.0));
assert_eq!(var(&offsets, &vals, 1)[0], Some(100.0));
assert_eq!(cumsum(&[1.0, 2.5, -0.5]), [1.0, 3.5, 3.0]);
assert_eq!(diff(&[1.0, 3.5, 3.0]), [2.5, -0.5]);
assert_eq!(isin(&[11, 13, 211], &[11, 13]), [true, true, false]);
```

## 6. Matching between lists (`tables`)

No *O*(|*A*| · |*B*|) distance table is ever allocated: every kernel streams candidates event-by-event in registers (with thresholded `rayon` parallelism when enabled). Threshold checks use a ±4 ULP boundary-exact Δ*R*² fast path to avoid `sqrt` while staying 0-ULP identical to `delta_r <= max_dr`.

| item | purpose |
|---|---|
| `Match { index, delta_r }` | event-local index into target list and its Δ*R* separation |
| `nearest`, `farthest`, `ranked_nearest`, `ranked_farthest` | nearest, farthest, and *k*-th nearest/farthest match as `Jagged<Option<Match>>` (`NaN` distances skipped, ties keep smaller target index) |
| `nearest_within` | nearest match with `delta_r <= max_dr` (returns `None` for the whole `Option<Match>` when exceeded, unlike coffea's unmasked metric) |
| `none_within_dr`, `any_within_dr`, `count_within_dr`, `min_dr` | early-exit overlap removal (`ak.all(a.metric_table(b) > d, axis=2)`), proximity mask, neighbor count, minimum Δ*R* |
| `nearest_self` | nearest *other* object *j* ≠ *i* within the same collection (safe even at Δ*R* = 0) |
| `match_unique` | deterministic greedy 1-to-1 closest-pair matching within `max_dr` |
| `Directions<'a, F>` | zero-copy `(offsets, eta, phi)` view (`new`, `try_new`, `events`, `len`, `is_empty`, `offsets`, `eta`, `phi`, `delta_phi_to_event`, `delta_r_to_event`, plus all matching/overlap methods above) |

```rust
use hep_columns::tables::{
    match_unique, nearest, none_within_dr, ranked_farthest, ranked_nearest, Directions,
};

let jets = Directions::new(&[0, 3], &[0.5, -2.1, 1.2], &[0.1, 2.9, -1.0]);
let muons = Directions::new(&[0, 1], &[0.4], &[0.2]);

// Jet 0 is within dR 0.4 of the muon (~0.141); jets 1 and 2 are clean.
assert_eq!(jets.none_within_dr(muons, 0.4).values, [false, true, true]);
assert_eq!(none_within_dr(&[0, 3], &[0.5, -2.1, 1.2], &[0.1, 2.9, -1.0], &[0, 1], &[0.4], &[0.2], 0.4).values, [false, true, true]);

let close = nearest(&[0, 1], &[0.4], &[0.2], &[0, 3], &[0.5, -2.1, 1.2], &[0.1, 2.9, -1.0]);
assert_eq!(close.values[0].unwrap().index, 0);
assert_eq!(ranked_nearest(&[0, 1], &[0.4], &[0.2], &[0, 3], &[0.5, -2.1, 1.2], &[0.1, 2.9, -1.0], 1).values[0].unwrap().index, 2);
assert_eq!(ranked_farthest(&[0, 1], &[0.4], &[0.2], &[0, 3], &[0.5, -2.1, 1.2], &[0.1, 2.9, -1.0], 0).values[0].unwrap().index, 1);
assert_eq!(muons.ranked_nearest(jets, 1).values[0].unwrap().index, 2);
assert_eq!(match_unique(&[0, 1], &[0.4], &[0.2], &[0, 3], &[0.5, -2.1, 1.2], &[0.1, 2.9, -1.0], 0.4).values[0].unwrap().index, 0);
```

## 7. Bit operations (`bits`)

Scalar and slice operations work on any `BitInt` (`u8`–`u64`, `i8`–`i64`) at native NanoAOD memory width without widening:

- Generic scalars: `bit_and`, `bit_or`, `bit_xor`, `bit_not`, `shift_left`, `shift_right` (arithmetic for signed `BitInt`, logical for unsigned `BitInt`; overshifts clamp deterministically), `has_bit`, `has_all_bits`, `has_any_bits`, `extract_bits` (zero-extends raw bits so signed NanoAOD bitmaps unpack cleanly), and `popcount(u64)` (unambiguous bit count, avoiding NumPy 2.5's `abs(x)` behavior on signed negative integers).
- Native-width slices: `bit_and_slice`, `bit_or_slice`, `bit_xor_slice`, `bit_not_slice`, `shift_left_slice`, `shift_right_slice`, `has_bit_slice`, `has_all_bits_slice`, `has_any_bits_slice`, `extract_bits_slice`.

```rust
use hep_columns::bits::{
    bit_and, extract_bits, has_all_bits, has_bit_slice, popcount, shift_right,
};

// NanoAOD Jet_jetId (u8): bit 1 is Tight ID; Electron_vidNestedWPBitmap packs 10 x 3-bit cuts.
assert_eq!(bit_and(11_i64, 2), 2);
assert_eq!(bit_and(0b110_u8, 0b010), 0b010);
assert_eq!(shift_right(11_i64, 1), 5);
assert_eq!(shift_right(-8_i64, 1), -4);
assert_eq!(shift_right(u64::MAX, 63), 1);
assert_eq!(has_bit_slice(&[0_u8, 2, 6], 1), [false, true, true]);
assert!(has_all_bits((1_i16 << 8) | (1 << 13) | 1, (1 << 8) | (1 << 13)));
assert_eq!(extract_bits((0b101_i32 << 21) | 0b011, 21, 3), 0b101);
assert_eq!(popcount(0b1011_0100), 4);
```

## 8. Analysis bookkeeping (`analysis`)

Zero-dependency event-level counterparts of `coffea.analysis_tools` and `coffea.lumi_tools`:

- `PackedSelection` (`new`, `n_events`, `names`, `add`, `all`, `any`, `all_false`, `require`, `cutflow`, `n_minus_one`) and `CutflowStep`: packs arbitrarily many named boolean cuts into 64-bit word banks (not capped at 64 cuts) with unweighted and weighted sequential cutflows and N−1 tables.
- `Weights` (`new`, `n_events`, `add_nominal`, `add`, `add_shift`, `variations`, `weight`, `partial_weight`, `stats`) and `WeightStats`: tracks individual nominal and systematic factors so a zero nominal factor substitutes cleanly on `Up`/`Down` variations without `0/0` loss (`add_shift` applies multiplicative relative shifts `weight * shift_up/down`).
- `LumiMask` (`from_ranges`, `contains`, `mask`): merges overlapping/adjacent `(run, start, end)` luminosity-block intervals for *O*(log *N*) Golden JSON filtering without bundling a JSON parser.

```rust
use hep_columns::analysis::{LumiMask, PackedSelection, Weights};

let mut sel = PackedSelection::new(3);
sel.add("trig", &[true, true, false]);
sel.add("jets", &[true, false, true]);
assert_eq!(sel.all(&["trig", "jets"]), [true, false, false]);
assert_eq!(sel.cutflow(&["trig", "jets"], None).iter().map(|s| s.count).collect::<Vec<_>>(), [3, 2, 1]);

let mut w = Weights::new(2);
w.add_nominal("gen", &[2.0, 1.0]);
w.add("pu", &[0.0, 1.5], &[0.5, 1.8], &[0.0, 1.2]);
assert_eq!(w.weight(Some("puUp")), [1.0, 1.8]);

let lumi = LumiMask::from_ranges(&[(273158, 1, 100), (273158, 101, 200)]);
assert_eq!(lumi.mask(&[273158, 273158], &[150, 250]), [true, false]);
```

## 9. Histograms and binning (`hist`)

Core binning and filling kernels have zero dependencies and use UHI / `hep-hist` `flow=True` cell order (`[underflow, bin_0, ..., bin_{n-1}, overflow]` in 1D; row-major `(nx + 2) * (ny + 2)` in 2D) with half-open `[low, high)` bins, `NaN` ignored, and streaming accumulation into caller-owned slices:

- Binary search & bin lookup: `searchsorted_left`, `searchsorted_right` (matching `np.searchsorted`, including `NaN` after `+inf`), `bin_index_regular`, `bin_index_variable`.
- Zero-dependency fillers: `fill_1d_regular`, `fill_1d_variable`, `fill_weighted_1d_regular`, `fill_weighted_1d_variable`, `fill_multi_weight_1d_regular`, `fill_multi_weight_1d_variable` (bin once across *K* systematic weight variations), `fill_weighted_2d_regular`, `fill_weighted_2d_variable`.
- With feature `hist` (`hep-hist` 0.3): `fill_histogram_1d`, `fill_histogram_2d`, `fill_histogram_category_str`, `fill_histogram_category_int`, `fill_histogram_bool`, `fill_profile_1d`, `fill_profile_2d`, and `HistFillError`, respecting `underflow`, `overflow`, `circular`, zero-bin `Integer` axes, and `Int`/`Double`/`Weighted`/`Mean`/`WeightedMean`/`Empty` storages.
- With features `hist` and `rayon`: deterministic chunked parallel fillers `fill_histogram_1d_par` and `fill_histogram_2d_par`, reducing thread-local zeroed histograms in fixed chunk order via `hep_hist::Histogram::merge`.

```rust
use hep_columns::hist::{bin_index_regular, fill_weighted_1d_regular, searchsorted_left};

assert_eq!(searchsorted_left(&[0.0, 1.0, 1.0, 2.0], &[1.0, f64::NAN]), [1, 4]);
assert_eq!(bin_index_regular(4, 0.0, 10.0, 2.5), Some(2));

let mut sumw = vec![0.0; 5]; // 3 bins + underflow + overflow
let mut sumw2 = vec![0.0; 5];
fill_weighted_1d_regular(3, 0.0, 3.0, &[-0.5_f32, 0.5, 1.5, 3.0, f32::NAN], &[1.0, 2.0, 3.0, 4.0, 9.0], &mut sumw, &mut sumw2);
assert_eq!(sumw, [1.0, 2.0, 3.0, 0.0, 4.0]);
assert_eq!(sumw2, [1.0, 4.0, 9.0, 0.0, 16.0]);
```

## 10. Optional Cargo features and Arrow/ROOT/UHI ecosystem

All features are off by default (`default = []`, zero dependencies):

| feature | dependency | adds |
|---|---|---|
| `arrow` | `arrow-array`, `arrow-buffer`, `arrow-schema` 60 | `arrow` module converting Apache Arrow arrays to and from `hep-columns` layouts (handling sliced arrays with `offsets[0] > 0` cleanly): `ArrowColumnError`, `offsets_i32`, `offsets_i64`, `from_list_array`, `from_large_list_array`, `from_list_array_nullable`, `from_large_list_array_nullable`, `from_list_array_bool`, `from_large_list_array_bool`, `from_list_array_bool_nullable`, `from_large_list_array_bool_nullable`, `primitive_values`, `from_primitive_array`, `from_primitive_array_nullable`, `from_boolean_array`, `from_boolean_array_nullable`, `to_list_array`, `to_large_list_array`, `to_list_array_nullable`, `to_large_list_array_nullable`, `to_list_array_bool`, `to_large_list_array_bool`, `to_list_array_bool_nullable`, `to_large_list_array_bool_nullable`, `to_primitive_array`, `to_primitive_array_nullable`, `to_boolean_array`, `to_boolean_array_nullable` |
| `rayon` | `rayon 1` | thresholded event-chunked parallelism for large `vectors` and `tables` workloads (0-ULP identical to serial), plus deterministic chunked parallel histogram fills (`fill_histogram_1d_par`, `fill_histogram_2d_par`) when combined with `hist` |
| `hist` | `hep-hist 0.3` | `hist::{fill_histogram_1d, fill_histogram_2d, fill_histogram_category_str, fill_histogram_category_int, fill_histogram_bool, fill_profile_1d, fill_profile_2d, HistFillError}` (and `fill_histogram_1d_par`, `fill_histogram_2d_par` with `rayon`) |
| `root` | `hep-root 0.8` | `root` module decoding `hep_root::Values` (from `TTree` `read_range` or Format 1.0 `ROOT::RNTuple` `FieldData::into_values`) into `Jagged<T>` / `Vec<T>`: `offsets`, `RootColumnError`, `jagged_f32`, `jagged_f64`, `jagged_i8`, `jagged_u8`, `jagged_i16`, `jagged_u16`, `jagged_i32`, `jagged_u32`, `jagged_i64`, `jagged_u64`, `jagged_bool`, `flat_f32`, `flat_f64`, `flat_i8`, `flat_u8`, `flat_i16`, `flat_u16`, `flat_i32`, `flat_u32`, `flat_i64`, `flat_u64`, `flat_bool` |
| `serde` | `serde 1` | `Serialize` / `Deserialize` on `Jagged`, `Selection`, `Order`, `Pairs`, `Triplets`, `CartesianPairs`, `Momentum`, `Transverse`, `OwnedParticles`, `Match`, `CutflowStep`, `PackedSelection`, `WeightStats`, `Weights`, `LumiMask` |

With `features = ["arrow"]`, Arrow `ListArray` / `LargeListArray` / `PrimitiveArray` / `BooleanArray` columns interoperate directly with `hep-columns` (including zero-copy `primitive_values` borrowing and sliced arrays with `offsets[0] > 0`):

```rust,ignore
use arrow_array::types::{Float32Type, Float64Type};
use arrow_array::ListArray;
use hep_columns::arrow::{from_list_array, to_list_array};
use hep_columns::vectors::Particles;

fn dijet_masses(
    pt_arr: &ListArray,
    eta_arr: &ListArray,
    phi_arr: &ListArray,
    mass_arr: &ListArray,
) -> Result<ListArray, hep_columns::arrow::ArrowColumnError> {
    let pt = from_list_array::<Float32Type>(pt_arr)?;
    let eta = from_list_array::<Float32Type>(eta_arr)?;
    let phi = from_list_array::<Float32Type>(phi_arr)?;
    let mass = from_list_array::<Float32Type>(mass_arr)?;

    let jets = Particles::new(&pt.offsets, &pt.values, &eta.values, &phi.values, Some(&mass.values));
    let masses = jets.pair_masses();
    to_list_array::<Float64Type>(masses.as_slice())
}
```

With `features = ["root", "hist"]`, an entire NanoAOD analysis runs in pure Rust from ROOT file to UHI JSON/zip histogram (compatible with Python `hist.Hist`):

```rust,ignore
use hep_columns::hist::fill_histogram_1d;
use hep_columns::root::{jagged_f32, jagged_i32};
use hep_columns::vectors::Particles;
use hep_hist::{json, Axis, Histogram, StorageType};
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rf = RootFile::open(LocalFile::open("nano.root")?)?;
    let tree = rf.tree("Events")?;
    let n = tree.entries;
    let pt = jagged_f32(&rf.read_range(tree.branch("Muon_pt").unwrap(), 0, n)?)?;
    let eta = jagged_f32(&rf.read_range(tree.branch("Muon_eta").unwrap(), 0, n)?)?;
    let phi = jagged_f32(&rf.read_range(tree.branch("Muon_phi").unwrap(), 0, n)?)?;
    let mass = jagged_f32(&rf.read_range(tree.branch("Muon_mass").unwrap(), 0, n)?)?;
    let charge = jagged_i32(&rf.read_range(tree.branch("Muon_charge").unwrap(), 0, n)?)?;

    let muons = Particles::new(&pt.offsets, &pt.values, &eta.values, &phi.values, Some(&mass.values));
    let ossf = muons.pairs().filter(|a, b| charge.values[a] * charge.values[b] < 0);
    let dimu_mass = muons.pair_masses_of(&ossf);

    let mut h = Histogram::zeros(vec![Axis::regular(60, 60.0, 120.0)], StorageType::Weighted)?;
    fill_histogram_1d(&mut h, &dimu_mass.values, None)?;
    println!("{}", json::to_string(&h)?);
    Ok(())
}
```

## Python package (`python/`)

Python bindings (`hep-columns` on PyPI, imported as `hep_columns`) live in `python/` and are built with PyO3 (`abi3-py311`) and `maturin` against `hep-columns` with `rayon` enabled. They accept NumPy arrays, Awkward `ListOffsetArray`s, and PyArrow `ListArray`/`LargeListArray`s with zero-copy `f32`/`f64` and narrow-integer ingestion, release the GIL around compute kernels, and reproduce the exact 0-ULP Rust results. See `python/README.md` for usage and build instructions.

## Verification and cross-tool parity bench (`tests/oracle/`)

Every module is cross-checked directly against **`uproot`**, **Awkward Array**, **NumPy**, **`vector`**, **`coffea`**, and **`boost-histogram`** on the **exact same `.root` input files** (both `TTree` and Format 1.0 `ROOT::RNTuple`). External users can run the full verification bench themselves—including against their own real CMS NanoAOD `.root` files—in one command:

```bash
pip install uproot awkward numpy vector coffea boost-histogram
./tests/oracle/verify_all.sh
./tests/oracle/verify_all.sh --skip-cargo --root-file /path/to/any_nanoaod.root
```

Both sides independently read the same `.root` file and compare every jagged offset, option mask, integer/boolean value, floating-point observable (printing `max_abs` and `max_ulp`), cutflow table, systematic weight, and UHI histogram/profile bin. See `tests/oracle/README.md` for full details.

## References

- C. R. Harris et al., *Array programming with NumPy*, Nature 585 (2020) 357. <https://numpy.org>
- J. Pivarski et al., *Awkward Array*. <https://awkward-array.org>
- The coffea team, *coffea: Columnar Object Framework For Effective Analysis*. <https://coffeateam.github.io/coffea/>
- J. Pivarski, H. Schreiner, S. Chopra et al., *vector*. <https://vector.readthedocs.io>
- `libm` 0.2.16 (MIT, derived from musl / SunPro `fdlibm`), vendored in safe Rust for cross-platform determinism.

NumPy, Awkward Array, coffea, and vector are BSD-3-Clause; their behaviour was learned from their documentation, their source, and by running them, with no source text copied here. Source: <https://gitlab.cern.ch/dgrove/hep-columns>. Licensed under the MIT license.
