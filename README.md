# hep-columns

Column operations on plain arrays of events: one value per event, or a list per event stored as
offsets plus values. Δφ and ΔR, four-momenta and the mass of a sum or of pairs, argmin and
argmax, stable ordering, take by position, pairs, the nearest or farthest member of another list,
and bit unpacking. Each function is the Rust form of one NumPy, Awkward Array or Coffea call and
names it in its first line; all are computed in 64 bits. Its one dependency, the `libm` crate,
computes cos, sin, cosh and sinh, so every platform gives the same bits.

```rust
// Two events: the first with two muons, the second with none.
let offsets = [0, 2, 2];
let (pt, eta, phi) = ([40.0, 30.0], [0.1, -0.4], [0.0, 3.0]);
let mass = hep_columns::vectors::mass_per_event(&offsets, &pt, &eta, &phi, None);
assert_eq!(mass.len(), 2);
assert_eq!(mass[1], 0.0, "an event with no particles has mass 0");
assert!((hep_columns::angles::delta_r(0.1, 0.0, -0.4, 3.0) - 3.0414).abs() < 1e-3);
```

Checked against NumPy 2.5.1, Awkward Array 2.12.0, coffea 2026.7.0 and vector 1.8.1.

Source: <https://gitlab.cern.ch/dgrove/hep-columns>. Licensed under the MIT license.
