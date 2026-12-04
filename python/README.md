# hep-columns (Python)

Fast, deterministic columnar operations for High-Energy Physics (HEP) event and jagged arrays,
backed by the Rust [`hep-columns`](https://gitlab.cern.ch/dgrove/hep-columns) engine with
zero-copy adapters for **NumPy**, **Awkward Array**, and **PyArrow**.

- **Zero-copy input adapters:** Pass `awkward.Array`, `pyarrow.ListArray` / `LargeListArray`, or
  plain `(offsets, values)` NumPy tuples directly — jagged outputs automatically preserve the
  input container type (Awkward `ListOffsetArray` / `IndexedOptionArray`, PyArrow `LargeListArray`,
  or NumPy tuples).
- **Zero-copy `float32` widening:** CMS NanoAOD `float32` branches are widened losslessly to
  `float64` in registers inside Rust (0 ULP vs upfront `astype(np.float64)`), avoiding Python
  temporary copies.
- **Native narrow integers:** Bitmask (`Jet_jetId`, `GenPart_statusFlags`,
  `Electron_vidNestedWPBitmap`), index gathering (`Muon_jetIdx`, `GenPart_genPartIdxMother`), and
  `counts_to_offsets` operate natively on `int8`..`int64` / `uint8`..`uint64`.
- **GIL-free parallelism:** Every computational kernel releases the Python GIL (`py.detach`) so
  SIMD loops and Rayon thread pools scale across CPU cores without blocking Python threads.
- **Deterministic IEEE-754 math:** Uses vendored `libm` transcendental kernels for bit-for-bit
  reproducible physics results across Linux (x86_64/aarch64) and macOS (Apple Silicon/Intel).

## Installation

```bash
pip install hep-columns           # NumPy only
pip install "hep-columns[all]"    # With Awkward Array and PyArrow
```

Requires Python 3.11 or later. Pre-built `abi3` wheels are published for Linux (`manylinux_2_28`
x86_64 and aarch64) and macOS (`universal2`).

## Quick Start

### Awkward Array (zero-copy `ListOffsetArray` & `IndexedOptionArray`)

```python
import awkward as ak
import hep_columns as hc

# Zero-copy from uproot / Awkward NanoAOD branches (float32 widened in registers!)
jet_pt = ak.Array([[65.0, 32.0, 18.0], [], [90.0, 45.0]])
jet_eta = ak.Array([[0.5, -1.2, 2.1], [], [-0.3, 0.8]])
jet_phi = ak.Array([[0.1, 2.9, -1.5], [], [0.4, -2.5]])
jet_mass = ak.Array([[8.0, 5.0, 3.0], [], [10.0, 6.0]])

mu_eta = ak.Array([[0.55], [0.1], [-0.31]])
mu_phi = ak.Array([[0.12], [0.2], [0.39]])

# Overlap removal (no O(|A|*|B|) distance table materialized)
clean = hc.none_within_dr(jet_eta, jet_phi, mu_eta, mu_phi, max_dr=0.4)
clean_pt = hc.filter(jet_pt, clean)

# Nearest-neighbor matching -> Awkward jagged optional record {index, delta_r}
m = hc.nearest(jet_eta, jet_phi, mu_eta, mu_phi, max_dr=0.4)
m.index    # [[0, None, None], [], [0, None]]
m.delta_r  # [[0.0538..., None, None], [], [0.0141..., None]]

# Invariant masses of all within-event pairs, scalar HT, and event-level reductions
dijet_m = hc.pair_masses(jet_pt, jet_eta, jet_phi, jet_mass)
event_ht = hc.ht(jet_pt)
leading_pt = hc.firsts(hc.sort_desc(jet_pt))
```

### PyArrow (`ListArray` / `LargeListArray`)

```python
import pyarrow as pa
import hep_columns as hc

pt = pa.array([[65.0, 32.0], [], [90.0]], type=pa.list_(pa.float32()))
eta = pa.array([[0.5, -1.2], [], [-0.3]], type=pa.list_(pa.float32()))
phi = pa.array([[0.1, 2.9], [], [0.4]], type=pa.list_(pa.float32()))

hc.ht(pt)                         # pyarrow.DoubleArray: [97.0, 0.0, 90.0]
hc.pair_masses(pt, eta, phi)      # pyarrow.LargeListArray<double>
hc.pad_none(pt, target=2)         # pyarrow.LargeListArray<float> with nulls
```

### NumPy `(offsets, values)` tuples (zero extra dependencies)

```python
import numpy as np
import hep_columns as hc

counts = np.array([2, 0, 1], dtype=np.int32)
offsets = hc.counts_to_offsets(counts)   # array([0, 2, 2, 3])
pt = np.array([65.0, 32.0, 90.0], dtype=np.float32)

hc.sum((offsets, pt))                    # array([97., 0., 90.])
hc.firsts((offsets, pt))                 # (array([65., 0., 90.], dtype=float32), array([True, False, True]))

# Analysis bookkeeping & deterministic histograms
sel = hc.PackedSelection(3)
sel.add("has_jet", counts >= 1)
sel.add("high_ht", hc.ht((offsets, pt)) > 80.0)
sel.cutflow(["has_jet", "high_ht"])

bins_counts = hc.fill_1d_regular(10, 0.0, 100.0, pt)  # flow=True, length 12
```

## Module Overview

- **Angles:** `delta_phi`, `delta_eta`, `delta_r`, `delta_r2`, `delta_rapidity_phi`,
  `delta_rapidity_phi2`, `delta_phi_to_event`, `delta_r_to_event`, `delta_r2_to_event`
- **Vectors:** `sum_per_event`, `mass_per_event`, `pair_masses`, `pair_sums`, `pair_masses_of`,
  `pair_sums_of`, `triplet_masses`, `triplet_masses_of`, `triplet_sums_of`, `cross_pair_masses`,
  `cross_pair_masses_of`, `ht`, `mht`, `transverse_mass`, `type1_met_shift`, `boost_to_rest_of`,
  `boost_to_rest_of_cartesian`
- **Lists & Combinatorics:** `counts`, `counts_to_offsets`, `filter`, `filter_events`,
  `slice_prefix`, `firsts`, `nth`, `pad_none`, `argsort`, `argsort_asc`, `argsort_desc`, `sort`,
  `sort_asc`, `sort_desc`, `permute`, `take_indices`, `take_values`, `take_values_or`, `take_one`,
  `join`, `concat_events`, `pairs`, `pair_count`, `triplets`, `triplet_count`, `cartesian`,
  `cartesian_count`, `disjoint_pair_of_pairs`, `local_index`, `broadcast_event`, `run_lengths`,
  `clip`, `nan_to_num`, `distinct_parent`, `has_ancestor`, `children`
- **Reductions:** `sum`, `sum_int`, `prod`, `any`, `all`, `count_true`, `count_nonzero`, `min`,
  `max`, `nan_min`, `nan_max`, `argmin`, `argmax`, `nan_argmin`, `nan_argmax`, `mean`, `var`,
  `std`, `ptp`, `cumsum`, `diff`, `isin`
- **Tables ($\Delta R$ matching & cleaning):** `nearest`, `nearest_within`, `farthest`,
  `ranked_nearest`, `ranked_farthest`, `none_within_dr`, `any_within_dr`, `count_within_dr`,
  `min_dr`, `nearest_self`, `match_unique`
- **Bits:** `has_bit`, `has_all_bits`, `has_any_bits`, `extract_bits`, `bit_and`, `bit_or`,
  `bit_xor`, `bit_not`, `shift_left`, `shift_right`, `popcount`
- **Analysis & Histograms:** `PackedSelection`, `Weights`, `LumiMask`, `searchsorted_left`,
  `searchsorted_right`, `fill_1d_regular`, `fill_1d_variable`, `fill_weighted_1d_regular`,
  `fill_weighted_1d_variable`, `fill_multi_weight_1d_regular`, `fill_multi_weight_1d_variable`,
  `fill_weighted_2d_regular`, `fill_weighted_2d_variable`
- **Interop helpers:** `to_awkward`, `to_arrow`

## Performance (Real CMS NanoAOD)

Measured directly from Python (`import hep_columns`, Awkward Array in and Awkward Array out,
native `float32`/`int16`/`int32` branches, median of 7 runs on Apple Silicon) on **77,000 real
CMS UL16 NanoAODv9 `H->WW->2l2nu` events** (295k jets, 58k muons, 2.66M `GenPart`s):

| Operation | Python HEP Baseline | Baseline (ms) | `hep_columns` (ms) | Speedup |
|---|---|---:|---:|---:|
| `GenPart` `has_ancestor(\|pdg\|==24)` (2.66M) | Awkward 15-hop walk | 680.95 | 9.29 | **73.3x** |
| All within-event trijet masses (818k) | `ak.combinations(3)` + `vector` | 136.80 | 3.42 | **39.9x** |
| All within-event dijet masses (568k) | `ak.combinations(2)` + `vector` | 58.21 | 2.93 | **19.9x** |
| Cross-collection `Jet` × `Muon` masses | `ak.cartesian` + `vector` | 31.90 | 2.23 | **14.3x** |
| Per-event all-jets invariant mass | Coffea `jets.sum().mass` | 14.07 | 1.50 | **9.4x** |
| `GenPart_statusFlags` (2.66M `int16`) | Awkward `(flags & m) == m` | 1.01 | 0.14 | **7.4x** |
| `Jet` nearest `Muon` ($\Delta R < 0.4$) | Coffea `nearest()` | 24.99 | 3.52 | **7.1x** |
| `Jet` $\Delta\phi$ to event `MET` | Coffea `jets.delta_phi(met)` | 4.14 | 0.88 | **4.7x** |
| Jagged filter `Jet_pt[pt > 30]` | Awkward `Jet_pt[mask]` | 4.08 | 0.89 | **4.6x** |
| `Jet`–`Muon` overlap cleaning ($\Delta R < 0.4$) | Coffea `metric_table` | 9.22 | 2.13 | **4.3x** |
| Cross-ref gather `Muon_jetIdx -> Jet_pt` | Awkward `mask` + index + `fill_none` | 2.85 | 0.77 | **3.7x** |
| 1D multi-weight hist (20 sys, 295k) | 20× `hist.Hist.fill` | 16.28 | 6.89 | **2.4x** |

All kinematic outputs are computed in 64-bit `float64` directly from zero-copy `float32` NanoAOD
buffers (avoiding the ~0.2 GeV 32-bit `E² - p²` cancellation seen in `float32` `vector` sums).

## Building from Source

From `python/` with Rust 1.88+ and `maturin>=1.15`:

```bash
maturin develop --release
python -m unittest discover tests
```

MIT licensed.
