# hep-columns

Column operations on event data held as plain arrays: angular separations, sums of
four-momenta, reductions and orderings within each event's list, joins, pairs, matching between
lists, and bit unpacking. Each operation is the Rust counterpart of one NumPy, Awkward Array,
coffea or vector call, and reproduces its result except where its documentation states otherwise.
Floating-point arithmetic is carried out in 64 bits, and whole numbers are compared as whole
numbers; the transcendental functions are taken from the `libm` crate, the one dependency, so
that a result is the same to the last bit on every platform.

Checked against NumPy 2.5.1, Awkward Array 2.12.0, coffea 2026.7.0 and vector 1.8.1.

## 1. Data layout

A column holds either one value per event, as a slice of length *N*, or a list per event. A list
column is a pair `(offsets, values)`: `offsets` has *N* + 1 entries, starting at 0, and event *e*
owns `values[offsets[e]..offsets[e + 1]]`. This is the layout of Awkward's `ListOffsetArray`, so
no conversion is needed in either direction. `events(offsets)` is the number of events, and
`members(offsets, e)` the range of event *e*'s positions in `values`. Results of the list form are
returned as `Jagged`, which holds the same two fields.

```rust
use hep_columns::{events, members};

// Jet pt in three events: [[65, 22, 41], [], [120, 35]].
let offsets = [0, 3, 3, 5];
let pt = [65.0, 22.0, 41.0, 120.0, 35.0];
assert_eq!(events(&offsets), 3);
assert_eq!(&pt[members(&offsets, 2)], [120.0, 35.0]);
assert!(members(&offsets, 1).is_empty());
```

## 2. Angular separations (`angles`)

`delta_phi(a, b)` is the difference in azimuth wrapped into [−π, π] (+π only where rounding a
remainder just below 0 up by a whole turn gives it), and `delta_r(η₁, φ₁, η₂, φ₂)`
is √(Δη² + Δφ²). They reproduce coffea's `delta_phi` and `delta_r`.

```rust
use hep_columns::angles::{delta_phi, delta_r};

// Across the boundary at ±π, the short way round: 6 - 2π.
assert!((delta_phi(3.0, -3.0) - (6.0 - 2.0 * std::f64::consts::PI)).abs() < 1e-15);
assert!((delta_r(0.5, 0.1, 0.4, 0.2) - 0.02_f64.sqrt()).abs() < 1e-15);
```

## 3. Four-momenta (`vectors`)

A four-momentum is a `Momentum { e, px, py, pz }`. A particle of transverse momentum
*p*<sub>T</sub>, pseudorapidity η, azimuth φ and mass *m* has
`Momentum::from_detector(pt, eta, phi, mass)`: *p*<sub>x</sub> = *p*<sub>T</sub> cos φ,
*p*<sub>y</sub> = *p*<sub>T</sub> sin φ, *p*<sub>z</sub> = *p*<sub>T</sub> sinh η and
*E* = √(*p*² + *m*|*m*|), which reproduces coffea's `PtEtaPhiMLorentzVector`. `a.plus(b)` is the
sum, component by component; the sums below start from `Momentum::default()`, zero. Of a
four-momentum:

| method | definition | convention |
|---|---|---|
| `mass` | √\|*E*² − *p*²\|, with the sign of *E*² − *p*² | a spacelike sum keeps a negative mass |
| `pt` | √(*p*<sub>x</sub>² + *p*<sub>y</sub>²) | |
| `phi` | atan2(*p*<sub>y</sub>, *p*<sub>x</sub>) | 0 for a sum with no transverse momentum |
| `eta` | asinh(*p*<sub>z</sub> / *p*<sub>T</sub>) | ±∞ along the beam; 0 for a zero momentum |
| `rapidity` | ½ ln((*E* + *p*<sub>z</sub>) / (*E* − *p*<sub>z</sub>)) | NaN for a zero four-momentum |

`sum_per_event` gives the sum of each event's list, as vector's `ak.sum(particles, axis=1)`;
`pair_sum` gives the sum of each pair from `lists::pairs`, as `pairs.a + pairs.b`, except that a
pair with no transverse momentum has φ 0, where vector keeps the first member's. Both are
iterators, so no sum is kept. `mass_per_event` and `pair_mass` collect the masses directly.

```rust
use hep_columns::vectors::{mass_per_event, sum_per_event, Momentum};

// Two events: two particles, then none.
let offsets = [0, 2, 2];
let (pt, eta, phi, mass) = ([10.0, 20.0], [0.5, -1.0], [0.3, 2.0], [2.0, 1.0]);
let sums: Vec<Momentum> = sum_per_event(&offsets, &pt, &eta, &phi, Some(&mass)).collect();
let close = |ours: f64, theirs: f64| (ours - theirs).abs() < 1e-12;
assert!(close(sums[0].pt(), 21.176926176425845));
assert!(close(sums[0].eta(), -0.7817322392067031));
assert!(close(sums[0].mass(), 31.760593931448305));
// The empty event sums to zero: pt, eta and phi 0, and its rapidity undefined.
assert_eq!((sums[1].pt(), sums[1].eta(), sums[1].phi()), (0.0, 0.0, 0.0));
assert!(sums[1].rapidity().is_nan());
assert_eq!(mass_per_event(&offsets, &pt, &eta, &phi, Some(&mass))[1], 0.0);

// Two massless particles back to back: the sum's mass is twice their momentum.
let (a, b) = (Momentum::from_detector(10.0, 0.0, 0.0, 0.0), Momentum::from_detector(10.0, 0.0, std::f64::consts::PI, 0.0));
assert!(close(a.plus(b).mass(), 20.0));
```

## 4. Operations within a list (`lists`)

| function | gives, for each event | reproduces |
|---|---|---|
| `extreme_at(offsets, values, greatest)` | the position of the least (or greatest) member; `None` for an empty list | `ak.argmin`, `ak.argmax` |
| `order(offsets, values, descending)` | the positions in ascending (or descending) order, stable, NaN first | `ak.argsort` |
| `take(offsets, position_offsets, positions)` | the members at the given positions, as positions into `values`; `None` for a negative position (Awkward counts those from the end) or one past the end | `x[index]` |
| `join(lists)` | the members of several lists one after another; `None` unless they cover the same events | `ak.concatenate(…, axis=1)` |
| `pairs(offsets)` | every pair (0, 1), (0, 2), …, (1, 2), … as two lists of positions into `values` | `ak.combinations(x, 2)` |
| `pair_count(offsets)` | how many pairs `pairs` would make, *n*(*n* − 1)/2 summed, from the offsets alone | `ak.sum(ak.num(ak.combinations(x, 2)))` |

```rust
use hep_columns::lists::{extreme_at, join, order, pair_count, pairs, take};

// Jet pt [[65, 22, 41], [], [120, 35]].
let offsets = [0, 3, 3, 5];
let pt = [65.0, 22.0, 41.0, 120.0, 35.0];
assert_eq!(extreme_at(&offsets, &pt, true), [Some(0), None, Some(0)]);
assert_eq!(order(&offsets, &pt, true).values, [0, 2, 1, 0, 1]);

// Positions [[2, -1], [], [1]]: the third jet of event 0, none, the second of event 2.
let taken = take(&offsets, &[0, 2, 2, 3], &[2, -1, 1]);
assert_eq!(taken.values, [Some(2), None, Some(4)]);

// The jets, then one electron of pt 30 in event 1: [[65, 22, 41], [30], [120, 35]].
let joined = join(&[(&offsets[..], &pt[..]), (&[0, 0, 1, 1], &[30.0])]).unwrap();
assert_eq!(joined.offsets, [0, 3, 4, 6]);
assert_eq!(joined.values, [65.0, 22.0, 41.0, 30.0, 120.0, 35.0]);

// Pairs (0,1), (0,2), (1,2) in event 0, none in event 1, (3,4) in event 2.
assert_eq!(pair_count(&offsets), 4);
let (first, second) = pairs(&offsets);
assert_eq!((first.offsets, first.values, second), (vec![0, 3, 3, 4], vec![0, 0, 1, 3], vec![1, 2, 2, 4]));
```

## 5. Matching between lists (`tables`)

`ranked_by_distance` finds, for each member of list A, the member of list B in the same event
that is the *k*-th nearest in ΔR (or *k*-th farthest), and returns its position in B and the
distance; `None` where B has no such member. Rank 0 reproduces coffea's
`a.nearest(b, return_metric=True)`; no table of distances is kept.

```rust
use hep_columns::tables::ranked_by_distance;

// One muon at (η, φ) = (0.4, 0.2) and three jets, in one event.
let (muon_eta, muon_phi) = ([0.4], [0.2]);
let (jet_eta, jet_phi) = ([0.5, -2.1, 1.2], [0.1, 2.9, -1.0]);
let nearest = ranked_by_distance(&[0, 1], &muon_eta, &muon_phi, &[0, 3], &jet_eta, &jet_phi, 0, false);
let (jet, distance) = nearest[0].unwrap();
assert_eq!(jet, 0);
assert!((distance - 0.02_f64.sqrt()).abs() < 1e-12);
let farthest = ranked_by_distance(&[0, 1], &muon_eta, &muon_phi, &[0, 3], &jet_eta, &jet_phi, 0, true);
assert_eq!(farthest[0].unwrap().0, 1);
```

## 6. Bits (`bits`)

`bit_and(value, mask)` is `value & mask`, and `shift_right(value, places, unsigned)` an arithmetic
shift for a signed number and a logical one for an unsigned number held by its bits, as NumPy's
`bitwise_and` and `right_shift`.

```rust
use hep_columns::bits::{bit_and, shift_right};

// NanoAOD's flags packed in one integer: 11 is binary 1011.
assert_eq!(bit_and(11, 2), 2);
assert_eq!(shift_right(11, 1, false), 5);
assert_eq!(shift_right(-4, 1, false), -2);
assert_eq!(shift_right(-1, 63, true), 1, "u64::MAX, shifted as unsigned");
```

## References

- C. R. Harris et al., *Array programming with NumPy*, Nature 585 (2020) 357. <https://numpy.org>
- J. Pivarski et al., *Awkward Array*. <https://awkward-array.org>
- The coffea team, *coffea: Columnar Object Framework For Effective Analysis*. <https://coffeateam.github.io/coffea/>
- J. Pivarski, H. Schreiner, S. Chopra et al., *vector*. <https://vector.readthedocs.io>

All four are BSD-3-Clause. Their behaviour was learned from their documentation, their source
and by running them; no source text of theirs is copied here. Source: <https://gitlab.cern.ch/dgrove/hep-columns>. Licensed under the
MIT license.
