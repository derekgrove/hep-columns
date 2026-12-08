# Cross-Tool Verification Bench (`tests/oracle/`)

This directory provides a self-contained, reproducible verification bench that anyone can run to check **pure-Rust `hep-root` + `hep-columns` + `hep-hist`** directly against the standard Python HEP stack (**`uproot`**, **`awkward`**, **`numpy`**, **`vector`**, **`coffea`**, and **`boost-histogram`**) on the **exact same `.root` input files**.

Both sides read the same `.root` file independently (supporting both classic `TTree` and Format 1.0 `ROOT::RNTuple`), compute every output structure (jagged offsets, option validity masks, integer/boolean arrays, floating-point kinematics, cutflow tables, systematic event weights, and UHI histograms/profiles), and compare **every single element**—printing element counts, maximum absolute error, and maximum IEEE-754 ULP distance for every check.

## Quick Start

### 1. Run the full verification bench (Rust suite + synthetic `TTree` & `RNTuple` live parity)

Install the Python oracle packages in any Python 3.11+ environment:

```bash
pip install uproot awkward numpy vector coffea boost-histogram
```

Then run:

```bash
./tests/oracle/verify_all.sh
```

(Pass `--python /path/to/python3` if your HEP Python environment is not `python3` on `PATH`, or `--skip-cargo` to run only the live Rust-vs-Python comparison.)

What this runs automatically:
1. Full pure-Rust test suite (zero-dep default + `--all-features`), doctests, `rustfmt`, `clippy -D warnings`, and `rustdoc -D warnings`.
2. Uses `uproot.recreate` (the standard Python writer, not our own crate) to generate two identical 500-event CMS NanoAOD-shaped `.root` files—one as a classic `TTree` and one as a Format 1.0 `ROOT::RNTuple`.
3. Runs [examples/verify_parity.rs](../../examples/verify_parity.rs) on both files and asserts **0-ULP bit-for-bit identity** between the `TTree` and `RNTuple` Rust outputs (`arrays.bin`, `histograms.json`, `histograms_sparse.json`).
4. Runs [verify_parity.py](verify_parity.py) to read those exact same `.root` files via `uproot` and verify **113+ elementwise checks** (120 with `--check-python-bindings`) across every module of `hep-columns`.

### 2. Verify against your own real CMS NanoAOD `.root` file

You can point the exact same verification bench at **any real CMS NanoAOD `.root` file** (Run 2 or Run 3, `TTree` or Format 1.0 `ROOT::RNTuple`, e.g., CERN Open Data):

```bash
./tests/oracle/verify_all.sh --skip-cargo \
    --root-file /path/to/nanoAOD_2015_CMS_Open_Data_ttbar.root \
    --max-events 1000
```

Multiple `--root-file` flags may be passed in one invocation.

### 3. Also verify the Python bindings (`hep_columns`) at 0 ULP vs Rust

If the `hep-columns` Python package is installed in the same Python environment, add `--check-python-bindings`:

```bash
./tests/oracle/verify_all.sh --skip-cargo --check-python-bindings
```

This additionally runs the Python `hep_columns` bindings directly on the `uproot` Awkward arrays and verifies **0-ULP bit-for-bit identity** with the standalone Rust binary.

## What Is Verified

| Module | Operations compared element-by-element | Reference Python oracle |
|---|---|---|
| `root`, `lib` | `TTree` & Format 1.0 `ROOT::RNTuple` decode (`f32`/`f64`/`u32`/`i32`/`bool` flat & jagged), `counts`, zero-copy `JaggedSlice::slice_events` | `uproot`, `awkward.num`, Awkward slicing |
| `angles` | `delta_phi_to_event`, `delta_r_to_event`, pair `delta_phi`, `delta_r`, `delta_r2`, `delta_rapidity_phi` | `coffea`, `vector`, `numpy` |
| `vectors` | `Particles::sum_per_event` (`px`, `py`, `pz`, `e`, `pt`, `mass`), `ht`, `mht` (`pt`, `phi`), `pair_masses`, `triplet_masses`, `cross_pair_masses`, two-body `transverse_mass`, `Momentum::boost_to_rest_of` | `vector` (`array`, `zip`, `boostCM_of`), `awkward` (`combinations`, `cartesian`, `sum`) |
| `lists` | `argsort_desc`, `sort_desc`, `firsts`, `nth`, `pad_none`, `clip_slice`, `select_mask`/`apply`, `take_values_or` (`Muon_jetIdx` with `-1` sentinels), `join`, OSSF `pairs` + `argmin` + `take_one`, `disjoint_pair_of_pairs`, `GenPart` `distinct_parent`, `has_ancestor`, `children` | `awkward`, `numpy`, Coffea `GenPart` walk |
| `reduce` | `sum`, `mean`, `var(ddof=0)`, `std(ddof=1)`, `min`, `max`, `ptp`, `argmin`, `argmax`, `any`, `all`, `count_true`, `cumsum`, `diff` | `awkward` (`mask_identity=True`), `numpy` |
| `tables` | `none_within_dr`, `any_within_dr`, `count_within_dr`, `min_dr`, `nearest`, `nearest_within`, `ranked_nearest`, `farthest`, `nearest_self`, `match_unique` | `coffea` (`metric_table`, `nearest`), NumPy reference |
| `bits` | `has_bit_slice` (`Jet_jetId`), `extract_bits_slice` (`Electron_vidNestedWPBitmap` 10×3-bit), `has_all_bits_slice` (`GenPart_statusFlags`), `popcount` | `numpy` bitwise ops, `int.bit_count()` |
| `analysis` | `LumiMask`, `PackedSelection` (`cutflow` unweighted/weighted + `n_minus_one`), `Weights` (nominal, `Up`/`Down`, relative shifts, `partial_weight`) | `coffea.lumi_tools.LumiMask`, `coffea.analysis_tools.{PackedSelection, Weights}` |
| `hist` | `searchsorted_left`/`right`, 1D & 2D `Weighted` histograms (`fill_histogram_1d`/`2d` & parallel `fill_histogram_1d_par`/`2d_par`), `CategoryInt`, `CategoryStr`, `Boolean`, 1D `Mean` profile, 1D & 2D `WeightedMean` profiles, plus bit-exact dense JSON / sparse JSON / Deflated sparse ZIP round-trips | `numpy.searchsorted`, `boost-histogram` (`_to_uhi_()`) |

## Documented Numerical & Edge-Case Conventions

Every deliberate difference between `hep-columns` and the Python stack is explicitly tested and noted:

1. **Lossless `f32` register widening:** NanoAOD `float32` branches are widened to `float64` in registers without allocating a copy. The Python oracle casts inputs with `astype(np.float64)` so both compute in IEEE-754 `float64`.
2. **Vendored `libm 0.2.16` vs platform `libm`:** `hep-columns` uses pure-Rust vendored `libm` transcendentals (`sin`, `cos`, `sinh`, `cosh`, `atan2`, `asinh`, `log`) for 0-ULP determinism across platforms. Invariant masses of collinear high-energy pairs ($\sqrt{E^2 - p^2}$ with condition number $(E/m)^2 \sim 10^4\text{--}10^6$) agree with system-`libm` `vector` to $\le 10^{-9}\text{ GeV}$ ($\le 10^{-10}$ relative).
3. **Zero nominal weight factors in `Weights`:** Where `coffea.analysis_tools.Weights` divides `weightUp / weight` (returning `0.0` when a nominal factor is `0.0`), `hep-columns::analysis::Weights` multiplies stored per-factor arrays directly so `Up`/`Down` variations substitute cleanly without `0/0` loss. The oracle verifies exact Coffea parity on all non-zero nominal events and exact substitution on all events.
4. **Effective sample size $n_{\text{eff}} \le 1$ in `WeightedMean` profiles:** When negative NLO MC weights cancel such that $W^2 \le W_2$ while $M_2 > 0$ (as occurs in real CMS `ttbar` NanoAOD), `hep-columns` and `hep-hist::Histogram::merge` return `NaN` (undefined variance), whereas `boost-histogram` divides `M2 / 0.0` to produce `±inf`. Everywhere $W^2 > W_2$, variances match to $\le 10^{-11}$.
