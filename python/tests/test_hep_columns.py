"""Comprehensive unittest parity suite for the Python `hep-columns` package.

Tests every module (angles, vectors, lists, reduce, tables, bits, analysis, hist) across NumPy
tuples, Awkward Array (including sliced `ListOffsetArray` with `offsets[0] > 0`, `ListArray`,
`RegularArray`, `IndexedOptionArray`), and PyArrow (`ListArray`, `LargeListArray`, `ChunkedArray`),
verifying exact numerical parity against NumPy, Awkward Array, Coffea, Vector, and Hist.

Run from `python/`: `python -m unittest discover -v tests`.
"""

from __future__ import annotations

import json
import math
import pathlib
import tempfile
import threading
import unittest

import numpy as np

import hep_columns as hc


def has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def assert_allclose_with_nan(tc: unittest.TestCase, got, expected, rtol=1e-12, atol=1e-12):
    got_a = np.asarray(got, dtype=np.float64)
    exp_a = np.asarray(expected, dtype=np.float64)
    tc.assertEqual(got_a.shape, exp_a.shape)
    np.testing.assert_array_equal(np.isnan(got_a), np.isnan(exp_a))
    finite = ~np.isnan(exp_a)
    np.testing.assert_allclose(got_a[finite], exp_a[finite], rtol=rtol, atol=atol)


def assert_bit_identical(tc: unittest.TestCase, a, b):
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    tc.assertEqual(aa.shape, bb.shape)
    np.testing.assert_array_equal(np.isnan(aa), np.isnan(bb))
    valid = ~np.isnan(aa)
    np.testing.assert_array_equal(aa[valid].view(np.uint64), bb[valid].view(np.uint64))


class TestPackage(unittest.TestCase):
    def test_version_and_exports(self):
        self.assertIsInstance(hc.__version__, str)
        self.assertRegex(hc.__version__, r"^\d+\.\d+\.\d+")
        for name in hc.__all__:
            self.assertTrue(hasattr(hc, name), f"missing export {name}")

    def test_type_stubs_cover_all_public_exports(self):
        import ast

        pyi = pathlib.Path(hc.__file__).with_name("__init__.pyi")
        py_typed = pathlib.Path(hc.__file__).with_name("py.typed")
        self.assertTrue(py_typed.exists())
        tree = ast.parse(pyi.read_text(encoding="utf-8"))
        declared = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                declared.add(node.name)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                declared.add(node.target.id)
        missing = set(hc.__all__) - declared
        self.assertEqual(missing, set(), f"Missing from __init__.pyi: {missing}")

    def test_numpy_tuple_api_works_without_optional_imports(self):
        off = np.array([0, 3, 3, 5], dtype=np.int64)
        pt = np.array([60.0, 30.0, 20.0, 80.0, 40.0], dtype=np.float32)
        eta = np.array([0.5, -1.0, 1.5, 0.2, -0.3], dtype=np.float32)
        phi = np.array([0.1, 2.5, -1.2, 0.4, -2.1], dtype=np.float32)
        mass = np.array([5.0, 4.0, 3.0, 6.0, 5.0], dtype=np.float32)

        # Reductions on (offsets, values) tuples
        np.testing.assert_allclose(hc.sum((off, pt)), [110.0, 0.0, 120.0])
        vals, valid = hc.firsts((off, pt))
        np.testing.assert_array_equal(valid, [True, False, True])
        np.testing.assert_allclose(vals[valid], [60.0, 80.0])
        mn_v, mn_ok = hc.min((off, pt))
        np.testing.assert_array_equal(mn_ok, [True, False, True])
        np.testing.assert_allclose(mn_v[mn_ok], [20.0, 40.0])

        # Vectors on (offsets, values) tuples -> NamedTuples
        s = hc.sum_per_event((off, pt), (off, eta), (off, phi), (off, mass))
        self.assertIsInstance(s, hc.MomentumArrays)
        self.assertEqual(len(s.px), 3)
        pm_off, pm_v = hc.pair_masses((off, pt), (off, eta), (off, phi), (off, mass))
        np.testing.assert_array_equal(pm_off, [0, 3, 3, 4])
        self.assertEqual(len(pm_v), 4)

        # Tables on (offsets, values) tuples -> MatchArrays
        b_off = np.array([0, 1, 1, 2], dtype=np.int64)
        b_eta = np.array([0.55, 0.22], dtype=np.float32)
        b_phi = np.array([0.12, 0.39], dtype=np.float32)
        m = hc.nearest((off, eta), (off, phi), (b_off, b_eta), (b_off, b_phi), max_dr=0.4)
        self.assertIsInstance(m, hc.MatchArrays)
        np.testing.assert_array_equal(m.index, [0, -1, -1, 0, -1])
        self.assertTrue(np.isnan(m.delta_r[1]))

        # Lists: pad_none & children tuple outputs
        p_off, p_vals, p_valid = hc.pad_none((off, pt), 2)
        np.testing.assert_array_equal(p_off, [0, 3, 5, 7])
        np.testing.assert_array_equal(p_valid, [True, True, True, False, False, True, True])
        o_off, i_off, ch_vals = hc.children((np.array([0, 3], dtype=np.int64), np.array([-1, 0, 0], dtype=np.int16)))
        np.testing.assert_array_equal(o_off, [0, 3])
        np.testing.assert_array_equal(i_off, [0, 2, 2, 2])
        np.testing.assert_array_equal(ch_vals, [1, 2])

    @unittest.skipUnless(has("awkward"), "needs awkward")
    def test_to_awkward_helper(self):
        import awkward as ak

        off = np.array([0, 2, 2, 3], dtype=np.int64)
        vals = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        arr = hc.to_awkward(off, vals)
        self.assertIsInstance(arr, ak.Array)
        self.assertEqual(arr.tolist(), [[1.0, 2.0], [], [3.0]])
        self.assertTrue(np.shares_memory(arr.layout.content.data, vals))

        valid = np.array([True, False, True], dtype=np.bool_)
        opt = hc.to_awkward((off, vals, valid))
        self.assertEqual(opt.tolist(), [[1.0, None], [], [3.0]])
        self.assertIsInstance(opt.layout.content, ak.contents.IndexedOptionArray)

    @unittest.skipUnless(has("pyarrow"), "needs pyarrow")
    def test_to_arrow_helper(self):
        import pyarrow as pa

        off = np.array([0, 2, 2, 3], dtype=np.int64)
        vals = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        arr = hc.to_arrow(off, vals)
        self.assertIsInstance(arr, pa.LargeListArray)
        self.assertEqual(arr.to_pylist(), [[1.0, 2.0], [], [3.0]])

        valid = np.array([True, False, True], dtype=np.bool_)
        opt = hc.to_arrow((off, vals, valid))
        self.assertEqual(opt.to_pylist(), [[1.0, None], [], [3.0]])

    def test_validation_errors_never_panic(self):
        # Negative and non-monotonic offsets raise ValueError cleanly.
        with self.assertRaises(ValueError):
            hc.counts(np.array([-1, 0], dtype=np.int64))
        with self.assertRaises(ValueError):
            hc.counts(np.array([0, 3, 2], dtype=np.int64))
        with self.assertRaises(ValueError):
            hc.counts(np.array([], dtype=np.int64))
        with self.assertRaises(ValueError):
            hc.sum((np.array([0, 5], dtype=np.int64), np.array([1.0, 2.0])))
        with self.assertRaises(ValueError):
            hc.delta_phi(np.array([1.0, 2.0]), np.array([1.0]))
        with self.assertRaises(IndexError):
            hc.permute(
                (np.array([0, 2], dtype=np.int64), np.array([10.0, 20.0])),
                (np.array([0, 2], dtype=np.int64), np.array([0, 5], dtype=np.int64)),
            )


class TestAngles(unittest.TestCase):
    def test_delta_phi_eta_r_r2_rapidity_and_f32_zero_ulp(self):
        rng = np.random.default_rng(42)
        n = 650  # spans > 2 256-element SIMD chunks
        eta_a32 = rng.uniform(-3.0, 3.0, n).astype(np.float32)
        phi_a32 = rng.uniform(-math.pi, math.pi, n).astype(np.float32)
        eta_b32 = rng.uniform(-3.0, 3.0, n).astype(np.float32)
        phi_b32 = rng.uniform(-math.pi, math.pi, n).astype(np.float32)
        # Inject boundary & special values in chunk 2
        phi_a32[300], phi_b32[300] = np.float32(3.1), np.float32(-3.1)
        phi_a32[301], phi_b32[301] = np.float32(0.0), np.float32(math.pi)
        phi_a32[302] = np.float32(1e5)
        phi_a32[303] = np.float32("nan")
        eta_b32[304] = np.float32("inf")

        eta_a64, phi_a64 = eta_a32.astype(np.float64), phi_a32.astype(np.float64)
        eta_b64, phi_b64 = eta_b32.astype(np.float64), phi_b32.astype(np.float64)

        # 0-ULP parity between f32 register widening and upfront f64 cast
        assert_bit_identical(self, hc.delta_phi(phi_a32, phi_b32), hc.delta_phi(phi_a64, phi_b64))
        assert_bit_identical(self, hc.delta_eta(eta_a32, eta_b32), hc.delta_eta(eta_a64, eta_b64))
        assert_bit_identical(
            self,
            hc.delta_r(eta_a32, phi_a32, eta_b32, phi_b32),
            hc.delta_r(eta_a64, phi_a64, eta_b64, phi_b64),
        )
        assert_bit_identical(
            self,
            hc.delta_r2(eta_a32, phi_a32, eta_b32, phi_b32),
            hc.delta_r2(eta_a64, phi_a64, eta_b64, phi_b64),
        )
        assert_bit_identical(
            self,
            hc.delta_rapidity_phi(eta_a32, phi_a32, eta_b32, phi_b32),
            hc.delta_rapidity_phi(eta_a64, phi_a64, eta_b64, phi_b64),
        )
        assert_bit_identical(
            self,
            hc.delta_rapidity_phi2(eta_a32, phi_a32, eta_b32, phi_b32),
            hc.delta_rapidity_phi2(eta_a64, phi_a64, eta_b64, phi_b64),
        )

        # Mixed f32/f64 and non-contiguous strided slice
        assert_bit_identical(self, hc.delta_phi(phi_a32, phi_b64), hc.delta_phi(phi_a64, phi_b64))
        assert_bit_identical(
            self,
            hc.delta_phi(phi_a64[::2], phi_b64[::2]),
            hc.delta_phi(np.ascontiguousarray(phi_a64[::2]), np.ascontiguousarray(phi_b64[::2])),
        )

        # Parity against NumPy formula
        with np.errstate(invalid="ignore"):
            ref_dphi = (phi_a64 - phi_b64 + math.pi) % (2.0 * math.pi) - math.pi
        ref_deta = eta_a64 - eta_b64
        ref_dr2 = ref_deta**2 + ref_dphi**2
        ref_dr = np.sqrt(ref_dr2)
        assert_allclose_with_nan(self, hc.delta_phi(phi_a64, phi_b64), ref_dphi, rtol=0, atol=1e-14)
        assert_allclose_with_nan(self, hc.delta_r2(eta_a64, phi_a64, eta_b64, phi_b64), ref_dr2, rtol=1e-14, atol=1e-14)
        assert_allclose_with_nan(self, hc.delta_r(eta_a64, phi_a64, eta_b64, phi_b64), ref_dr, rtol=1e-14, atol=1e-14)

    @unittest.skipUnless(has("awkward") and has("vector"), "needs awkward and vector")
    def test_angles_awkward_sliced_and_to_event(self):
        import awkward as ak
        import vector

        # Sliced Awkward array: offsets[0] > 0!
        obj_eta = ak.Array([[9.0, 9.0], [0.0, 0.3], [], [-1.0]])[1:]
        obj_phi = ak.Array([[9.0, 9.0], [3.1, 0.0], [], [0.5]])[1:]
        ev_eta = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        ev_phi = np.array([-3.1, 1.0, 0.5], dtype=np.float32)

        self.assertGreater(int(obj_eta.layout.offsets.data[0]), 0)
        dphi = hc.delta_phi_to_event(obj_phi, ev_phi)
        dr = hc.delta_r_to_event(obj_eta, obj_phi, ev_eta, ev_phi)
        dr2 = hc.delta_r2_to_event(obj_eta, obj_phi, ev_eta, ev_phi)
        self.assertIsInstance(dphi, ak.Array)
        self.assertEqual(ak.num(dphi).tolist(), [2, 0, 1])

        v_obj = vector.zip({"pt": ak.ones_like(obj_eta), "eta": obj_eta, "phi": obj_phi, "mass": ak.zeros_like(obj_eta)})
        v_ev = vector.zip({"pt": np.ones(3), "eta": ev_eta.astype(np.float64), "phi": ev_phi.astype(np.float64), "mass": np.zeros(3)})
        assert_allclose_with_nan(self, ak.flatten(dphi), ak.flatten(v_obj.deltaphi(v_ev)), rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, ak.flatten(dr), ak.flatten(v_obj.deltaR(v_ev)), rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, ak.flatten(dr2), ak.flatten(v_obj.deltaR2(v_ev)), rtol=1e-12, atol=1e-12)


class TestVectors(unittest.TestCase):
    @unittest.skipUnless(has("awkward") and has("vector"), "needs awkward and vector")
    def test_kinematics_parity_with_vector(self):
        import awkward as ak
        import vector

        # Use float32 inputs + sliced [1:] to test f32 widening AND offsets[0] > 0!
        pt = ak.values_astype(ak.Array([[99.0], [45.0, 30.0, 20.0, 15.0], [], [50.0], [60.0, 40.0]]), np.float32)[1:]
        eta = ak.values_astype(ak.Array([[0.0], [0.5, -0.3, 1.2, -1.5], [], [0.1], [0.2, -0.4]]), np.float32)[1:]
        phi = ak.values_astype(ak.Array([[0.0], [0.2, 2.8, -1.5, 0.9], [], [1.1], [-0.5, 2.6]]), np.float32)[1:]
        mass = ak.values_astype(ak.Array([[0.0], [5.0, 4.0, 3.0, 2.0], [], [0.105], [8.0, 6.0]]), np.float32)[1:]

        p4 = vector.zip({
            "pt": ak.values_astype(pt, np.float64),
            "eta": ak.values_astype(eta, np.float64),
            "phi": ak.values_astype(phi, np.float64),
            "mass": ak.values_astype(mass, np.float64),
        })

        # sum_per_event & mass_per_event
        s = hc.sum_per_event(pt, eta, phi, mass)
        m = hc.mass_per_event(pt, eta, phi, mass)
        ref_px = ak.sum(p4.px, axis=1)
        ref_py = ak.sum(p4.py, axis=1)
        ref_pz = ak.sum(p4.pz, axis=1)
        ref_e = ak.sum(p4.E, axis=1)
        ref_m = vector.array({"px": ref_px, "py": ref_py, "pz": ref_pz, "E": ref_e}).mass
        assert_allclose_with_nan(self, s.px, ref_px, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, s.py, ref_py, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, s.pz, ref_pz, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, s.e, ref_e, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, m, ref_m, rtol=1e-12, atol=1e-12)

        # pair_masses, pair_sums, pair_masses_of
        pm = hc.pair_masses(pt, eta, phi, mass)
        ps = hc.pair_sums(pt, eta, phi, mass)
        p_idx = hc.pairs(pt)
        pm_of = hc.pair_masses_of(p_idx, pt, eta, phi, mass)
        ps_of = hc.pair_sums_of(p_idx, pt, eta, phi, mass)
        c2 = ak.combinations(p4, 2)
        ref_c2 = c2["0"] + c2["1"]
        assert_allclose_with_nan(self, ak.flatten(pm), ak.flatten(ref_c2.mass), rtol=1e-12, atol=1e-12)
        assert_bit_identical(self, ak.flatten(pm), ak.flatten(pm_of))
        assert_bit_identical(self, ak.flatten(ps.px), ak.flatten(ps_of.px))
        assert_allclose_with_nan(self, ak.flatten(ps.e), ak.flatten(ref_c2.E), rtol=1e-12, atol=1e-12)

        # triplet_masses, triplet_masses_of, triplet_sums_of
        tm = hc.triplet_masses(pt, eta, phi, mass)
        t_idx = hc.triplets(pt)
        tm_of = hc.triplet_masses_of(t_idx, pt, eta, phi, mass)
        ts_of = hc.triplet_sums_of(t_idx, pt, eta, phi, mass)
        c3 = ak.combinations(p4, 3)
        ref_c3 = c3["0"] + c3["1"] + c3["2"]
        assert_allclose_with_nan(self, ak.flatten(tm), ak.flatten(ref_c3.mass), rtol=1e-12, atol=1e-12)
        assert_bit_identical(self, ak.flatten(tm), ak.flatten(tm_of))
        assert_allclose_with_nan(self, ak.flatten(ts_of.e), ak.flatten(ref_c3.E), rtol=1e-12, atol=1e-12)

        # cross_pair_masses & cross_pair_masses_of
        b_pt = ak.values_astype(ak.Array([[25.0, 10.0], [35.0], [], [18.0]]), np.float32)
        b_eta = ak.values_astype(ak.Array([[-0.2, 0.8], [0.0], [], [1.1]]), np.float32)
        b_phi = ak.values_astype(ak.Array([[-2.9, 0.5], [0.4], [], [-0.6]]), np.float32)
        b_mass = ak.values_astype(ak.Array([[0.105, 0.105], [0.105], [], [0.105]]), np.float32)
        p4_b = vector.zip({
            "pt": ak.values_astype(b_pt, np.float64),
            "eta": ak.values_astype(b_eta, np.float64),
            "phi": ak.values_astype(b_phi, np.float64),
            "mass": ak.values_astype(b_mass, np.float64),
        })
        cm = hc.cross_pair_masses(pt, eta, phi, b_pt, b_eta, b_phi, a_mass=mass, b_mass=b_mass)
        cart = hc.cartesian(pt, b_pt)
        cm_of = hc.cross_pair_masses_of(cart, pt, eta, phi, b_pt, b_eta, b_phi, a_mass=mass, b_mass=b_mass)
        ref_cart = ak.cartesian([p4, p4_b])
        ref_cm = (ref_cart["0"] + ref_cart["1"]).mass
        assert_allclose_with_nan(self, ak.flatten(cm), ak.flatten(ref_cm), rtol=1e-12, atol=1e-12)
        assert_bit_identical(self, ak.flatten(cm), ak.flatten(cm_of))

        # HT, MHT, transverse_mass, type1_met_shift
        assert_allclose_with_nan(self, hc.ht(pt), ak.sum(ak.values_astype(pt, np.float64), axis=1))
        mht = hc.mht(pt, phi)
        assert_allclose_with_nan(self, mht.px, -ref_px, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, mht.py, -ref_py, rtol=1e-12, atol=1e-12)

        mt = hc.transverse_mass(np.array([40.0, 50.0]), np.array([0.0, 0.5]), np.array([30.0, 20.0]), np.array([math.pi, 0.5]))
        assert_allclose_with_nan(self, mt, [math.sqrt(2 * 40 * 30 * 2), 0.0], rtol=1e-12, atol=1e-12)

        # type1_met_shift with differing raw & corr offsets
        met_pt = np.array([50.0, 20.0, 30.0, 40.0], dtype=np.float32)
        met_phi = np.array([0.3, -1.0, 2.0, 0.0], dtype=np.float32)
        corr_pt = ak.values_astype(pt * 1.05, np.float32)
        shifted = hc.type1_met_shift(met_pt, met_phi, pt, phi, corr_pt, phi)
        raw_px = np.cos(met_phi.astype(np.float64)) * met_pt.astype(np.float64)
        raw_py = np.sin(met_phi.astype(np.float64)) * met_pt.astype(np.float64)
        exp_px = raw_px - (ak.sum(ak.values_astype(corr_pt, np.float64) * np.cos(ak.values_astype(phi, np.float64)), axis=1) - ref_px)
        exp_py = raw_py - (ak.sum(ak.values_astype(corr_pt, np.float64) * np.sin(ak.values_astype(phi, np.float64)), axis=1) - ref_py)
        assert_allclose_with_nan(self, shifted.px, exp_px, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, shifted.py, exp_py, rtol=1e-12, atol=1e-12)

        # boost_to_rest_of (flat, jagged-to-event, and Cartesian)
        c_pt = np.array([40.0, 30.0], dtype=np.float32)
        c_eta = np.array([0.5, -0.8], dtype=np.float32)
        c_phi = np.array([0.2, 2.1], dtype=np.float32)
        c_m = np.array([0.105, 5.0], dtype=np.float32)
        p_pt = np.array([60.0, 10.0], dtype=np.float32)
        p_eta = np.array([0.3, 0.1], dtype=np.float32)
        p_phi = np.array([0.1, -0.5], dtype=np.float32)
        p_m = np.array([91.2, 125.0], dtype=np.float32)
        b_flat = hc.boost_to_rest_of(c_pt, c_eta, c_phi, c_m, p_pt, p_eta, p_phi, p_m)
        vc = vector.array({"pt": c_pt.astype(np.float64), "eta": c_eta.astype(np.float64), "phi": c_phi.astype(np.float64), "mass": c_m.astype(np.float64)})
        vp = vector.array({"pt": p_pt.astype(np.float64), "eta": p_eta.astype(np.float64), "phi": p_phi.astype(np.float64), "mass": p_m.astype(np.float64)})
        vref = vc.boostCM_of(vp)
        assert_allclose_with_nan(self, b_flat.px, vref.px, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, b_flat.py, vref.py, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, b_flat.pz, vref.pz, rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, b_flat.e, vref.E, rtol=1e-12, atol=1e-12)

        b_cart = hc.boost_to_rest_of_cartesian(vc.px, vc.py, vc.pz, vc.E, vp.px, vp.py, vp.pz, vp.E)
        assert_allclose_with_nan(self, b_cart.e, vref.E, rtol=1e-12, atol=1e-12)

        # Jagged children boosted into per-event parent rest frame
        ev_ppt = np.array([10.0, 5.0, 20.0, 15.0])
        ev_peta = np.array([0.1, 0.0, -0.2, 0.3])
        ev_pphi = np.array([0.2, 0.0, 1.0, -0.4])
        ev_pm = np.array([125.0, 91.2, 80.4, 173.0])
        bj = hc.boost_to_rest_of(pt, eta, phi, mass, ev_ppt, ev_peta, ev_pphi, ev_pm)
        vp_ev = vector.zip({"pt": ev_ppt, "eta": ev_peta, "phi": ev_pphi, "mass": ev_pm})
        vref_j = p4.boostCM_of(vp_ev)
        assert_allclose_with_nan(self, ak.flatten(bj.e), ak.flatten(vref_j.E), rtol=1e-12, atol=1e-12)
        assert_allclose_with_nan(self, ak.flatten(bj.px), ak.flatten(vref_j.px), rtol=1e-12, atol=1e-12)

    @unittest.skipUnless(has("pyarrow"), "needs pyarrow")
    def test_vectors_pyarrow_roundtrip(self):
        import pyarrow as pa

        pt = pa.array([[45.0, 30.0], [], [50.0]], type=pa.list_(pa.float32()))
        eta = pa.array([[0.5, -0.3], [], [0.1]], type=pa.list_(pa.float32()))
        phi = pa.array([[0.2, 2.8], [], [1.1]], type=pa.list_(pa.float32()))
        ht = hc.ht(pt)
        self.assertIsInstance(ht, pa.Array)
        self.assertEqual(ht.to_pylist(), [75.0, 0.0, 50.0])
        pm = hc.pair_masses(pt, eta, phi)
        self.assertIsInstance(pm, pa.LargeListArray)
        self.assertEqual([len(x) for x in pm.to_pylist()], [1, 0, 0])


class TestLists(unittest.TestCase):
    def test_counts_and_offsets_all_int_dtypes(self):
        for dt in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
            c = np.array([3, 0, 2, 1], dtype=dt)
            off = hc.counts_to_offsets(c)
            np.testing.assert_array_equal(off, [0, 3, 3, 5, 6])
            np.testing.assert_array_equal(hc.counts(off), [3, 0, 2, 1])
        # Negative signed count treated as 0
        np.testing.assert_array_equal(
            hc.counts_to_offsets(np.array([-2, 3, -1, 1], dtype=np.int32)), [0, 0, 3, 3, 4]
        )

    @unittest.skipUnless(has("awkward"), "needs awkward")
    def test_lists_and_combinatorics_awkward(self):
        import awkward as ak

        raw = ak.Array([[99.0], [30.0, 10.0, 20.0, 10.0], [], [5.0, float("nan"), 15.0]])
        x = raw[1:]  # offsets[0] == 1 > 0
        self.assertGreater(int(x.layout.offsets.data[0]), 0)

        # filter (jagged mask & flat mask), filter_events, slice_prefix
        mask = x > 12.0
        self.assertEqual(hc.filter(x, mask).tolist(), [[30.0, 20.0], [], [15.0]])
        fe = hc.filter_events(x, [True, False, True])
        self.assertEqual(ak.num(fe).tolist(), [4, 3])
        assert_allclose_with_nan(self, ak.flatten(fe), [30.0, 10.0, 20.0, 10.0, 5.0, float("nan"), 15.0])
        self.assertEqual(hc.slice_prefix(x, 2).tolist()[:2], [[30.0, 10.0], []])

        # firsts, nth, pad_none (IndexedOptionArray)
        self.assertEqual(hc.firsts(x).tolist(), [30.0, None, 5.0])
        self.assertIsInstance(hc.firsts(x).layout, ak.contents.IndexedOptionArray)
        self.assertEqual(hc.nth(x, 2).tolist(), [20.0, None, 15.0])
        padded = hc.pad_none(x, 3)
        self.assertIsInstance(padded.layout.content, ak.contents.IndexedOptionArray)
        self.assertEqual(padded.tolist()[:2], [[30.0, 10.0, 20.0, 10.0], [None, None, None]])
        clipped = hc.pad_none(x, 2, clip=True)
        self.assertEqual(clipped.tolist()[:2], [[30.0, 10.0], [None, None]])

        # sort, argsort, permute (stable, NaN first for both asc and desc, matching ak.sort!)
        s_asc = hc.sort(x, ascending=True)
        self.assertEqual(s_asc.tolist()[:2], [[10.0, 10.0, 20.0, 30.0], []])
        assert_allclose_with_nan(self, ak.flatten(s_asc), ak.flatten(ak.sort(x, axis=1, ascending=True, stable=True)))
        s_desc = hc.sort(x, ascending=False)
        self.assertEqual(s_desc.tolist()[:2], [[30.0, 20.0, 10.0, 10.0], []])
        assert_allclose_with_nan(self, ak.flatten(s_desc), ak.flatten(ak.sort(x, axis=1, ascending=False, stable=True)))
        ord_desc = hc.argsort(x, ascending=False)
        self.assertEqual(ord_desc.tolist(), ak.argsort(x, axis=1, ascending=False, stable=True).tolist())
        permuted = hc.permute(x, ord_desc)
        assert_allclose_with_nan(self, ak.flatten(permuted), ak.flatten(s_desc))

        # take_indices, take_values, take_values_or, take_one (including -1 sentinel & None from argmax)
        pos = ak.values_astype(ak.Array([[2, -1, 9, 0], [0], [0]]), np.int16)
        ti = hc.take_indices(x, pos)
        self.assertEqual(ti.tolist(), [[3, None, None, 1], [None], [5]])
        tv = hc.take_values(x, pos)
        self.assertEqual(tv.tolist(), [[20.0, None, None, 30.0], [None], [5.0]])
        self.assertEqual(hc.take_values_or(x, pos, -999.0).tolist(), [[20.0, -999.0, -999.0, 30.0], [-999.0], [5.0]])
        am = hc.nan_argmax(x)
        self.assertEqual(hc.take_one(x, am).tolist(), [30.0, None, 15.0])

        # join & concat_events
        y = ak.Array([[1.0], [2.0, 3.0], []])
        self.assertEqual(hc.join([x[:2], y[:2]]).tolist(), [[30.0, 10.0, 20.0, 10.0, 1.0], [2.0, 3.0]])
        self.assertEqual(hc.concat_events([x[:2], y[:2]]).tolist(), [[30.0, 10.0, 20.0, 10.0], [], [1.0], [2.0, 3.0]])

        # combinatorics counts & index tables
        self.assertEqual(hc.pair_count(x), 6 + 0 + 3)
        self.assertEqual(hc.triplet_count(x), 4 + 0 + 1)
        self.assertEqual(hc.cartesian_count(x, y), 4 * 1 + 0 * 2 + 3 * 0)
        q = hc.disjoint_pair_of_pairs(x)
        self.assertEqual(ak.num(q).tolist(), [3, 0, 0])  # 3 * C(4, 4) = 3

        # local_index, broadcast_event, run_lengths
        self.assertEqual(hc.local_index(x).tolist(), [[0, 1, 2, 3], [], [0, 1, 2]])
        self.assertEqual(hc.broadcast_event(x, np.array([100, 200, 300])).tolist(), [[100, 100, 100, 100], [], [300, 300, 300]])
        rle = ak.Array([[1.0, 1.0, 2.0, float("nan"), float("nan")], [], [5.0, 5.0, 5.0]])
        self.assertEqual(hc.run_lengths(rle).tolist(), ak.run_lengths(rle).tolist())

        # clip & nan_to_num
        arr = np.array([-5.0, -0.0, 2.0, 10.0, float("nan"), float("inf"), float("-inf")])
        assert_allclose_with_nan(self, hc.clip(arr, 0.0, 5.0), np.clip(arr, 0.0, 5.0))
        assert_allclose_with_nan(self, hc.clip(arr, 5.0, 1.0), np.clip(arr, 5.0, 1.0))
        assert_allclose_with_nan(
            self,
            hc.nan_to_num(arr, nan=-1.0, posinf=99.0, neginf=-99.0),
            np.nan_to_num(arr, nan=-1.0, posinf=99.0, neginf=-99.0),
        )

        # GenPart genealogy: distinct_parent, has_ancestor, children (including cycle guard!)
        # Event 0: 0(W+,24) -> 1(W+,24) -> 2(mu-,-13), plus cycle 3 <-> 4
        mom = ak.values_astype(ak.Array([[-1, 0, 1, 4, 3], []]), np.int16)
        pdg = ak.values_astype(ak.Array([[24, 24, -13, 1, 1], []]), np.int32)
        dp = hc.distinct_parent(mom, pdg)
        self.assertEqual(dp.tolist(), [[None, None, 1, None, None], []])
        self.assertEqual(hc.has_ancestor(mom, pdg, 24, abs_pdg=False).tolist(), [[False, True, True, False, False], []])
        self.assertEqual(hc.has_ancestor(mom, pdg, -24, abs_pdg=True).tolist(), [[False, True, True, False, False], []])
        ch = hc.children(mom)
        self.assertEqual(ch.tolist(), [[[1], [2], [], [4], [3]], []])

    @unittest.skipUnless(has("pyarrow"), "needs pyarrow")
    def test_lists_pyarrow_including_depth2_children(self):
        import pyarrow as pa

        mom = pa.array([[-1, 0, 0], []], type=pa.list_(pa.int16()))
        ch = hc.children(mom)
        self.assertIsInstance(ch, pa.LargeListArray)
        self.assertEqual(ch.to_pylist(), [[[1, 2], [], []], []])

        vals = pa.array([[10.0, 20.0], [], [30.0]], type=pa.large_list(pa.float64()))
        padded = hc.pad_none(vals, 2)
        self.assertEqual(padded.to_pylist(), [[10.0, 20.0], [None, None], [30.0, None]])


class TestReductions(unittest.TestCase):
    @unittest.skipUnless(has("awkward"), "needs awkward")
    def test_reductions_and_nan_safety(self):
        import awkward as ak

        # Include sliced array with offsets[0] > 0, empty event, all-NaN event, mixed-NaN event
        x = ak.Array([[999.0], [1.0, 3.0, 5.0], [], [float("nan")], [float("nan"), 2.0, 4.0]])[1:]
        assert_allclose_with_nan(self, hc.sum(x), ak.sum(x, axis=1))
        assert_allclose_with_nan(self, hc.prod(x), ak.prod(x, axis=1))
        self.assertEqual(hc.count_nonzero(x).tolist(), ak.count_nonzero(x, axis=1).tolist())

        # IEEE-safe min/max/ptp: never leak +-inf on [[nan]]
        mn = hc.min(x).tolist()
        mx = hc.max(x).tolist()
        ptp_v = hc.ptp(x).tolist()
        self.assertEqual(mn[0], 1.0)
        self.assertIsNone(mn[1])
        self.assertTrue(math.isnan(mn[2]) and math.isnan(mn[3]))
        self.assertEqual(mx[0], 5.0)
        self.assertIsNone(mx[1])
        self.assertTrue(math.isnan(mx[2]) and math.isnan(mx[3]))
        self.assertEqual(ptp_v[0], 4.0)
        self.assertIsNone(ptp_v[1])
        self.assertTrue(math.isnan(ptp_v[2]) and math.isnan(ptp_v[3]))

        # nan_min/nan_max/argmin/argmax/nan_argmin/nan_argmax
        self.assertEqual(hc.nan_min(x).tolist(), [1.0, None, None, 2.0])
        self.assertEqual(hc.nan_max(x).tolist(), [5.0, None, None, 4.0])
        self.assertEqual(hc.argmin(x).tolist(), ak.argmin(x, axis=1).tolist())
        self.assertEqual(hc.argmax(x).tolist(), ak.argmax(x, axis=1).tolist())
        self.assertEqual(hc.nan_argmin(x).tolist(), [0, None, None, 1])
        self.assertEqual(hc.nan_argmax(x).tolist(), [2, None, None, 2])

        # mean, var, std (ddof=0 and ddof=1)
        m = hc.mean(x).tolist()
        self.assertAlmostEqual(m[0], 3.0)
        self.assertIsNone(m[1])
        self.assertTrue(math.isnan(m[2]))

        v0 = hc.var(ak.Array([[1.0, 3.0, 5.0], [7.0], []]), ddof=0).tolist()
        v1 = hc.var(ak.Array([[1.0, 3.0, 5.0], [7.0], []]), ddof=1).tolist()
        s1 = hc.std(ak.Array([[1.0, 3.0, 5.0], [7.0], []]), ddof=1).tolist()
        self.assertAlmostEqual(v0[0], 8.0 / 3.0)
        self.assertAlmostEqual(v0[1], 0.0)
        self.assertIsNone(v0[2])
        self.assertAlmostEqual(v1[0], 4.0)
        self.assertIsNone(v1[1])
        self.assertAlmostEqual(s1[0], 2.0)

        # sum_int, any, all, count_true
        ints = ak.values_astype(ak.Array([[1, 2, -5], [], [10]]), np.int16)
        self.assertEqual(hc.sum_int(ints).tolist(), [-2, 0, 10])
        self.assertEqual(hc.sum(ints).tolist(), [-2, 0, 10])
        bools = ak.Array([[True, False], [], [True, True], [False]])
        self.assertEqual(hc.any(bools).tolist(), [True, False, True, False])
        self.assertEqual(hc.all(bools).tolist(), [False, True, True, False])
        self.assertEqual(hc.count_true(bools).tolist(), [1, 0, 2, 0])

        # cumsum, diff, isin
        flat = np.array([1.5, 2.5, -1.0, 4.0], dtype=np.float32)
        assert_allclose_with_nan(self, hc.cumsum(flat), np.cumsum(flat.astype(np.float64)))
        assert_allclose_with_nan(self, hc.diff(flat), np.diff(flat.astype(np.float64)))
        np.testing.assert_array_equal(
            hc.isin(np.array([1, 2, 3, 2, 5], dtype=np.int32), np.array([2, 5], dtype=np.int32)),
            [False, True, False, True, True],
        )

    @unittest.skipUnless(has("awkward"), "needs awkward")
    def test_nonstandard_awkward_layouts(self):
        import awkward as ak

        # RegularArray & non-contiguous ListArray & EmptyArray
        reg = ak.from_numpy(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        self.assertEqual(hc.sum(reg).tolist(), [6.0, 15.0])

        starts = ak.index.Index64(np.array([2, 0], dtype=np.int64))
        stops = ak.index.Index64(np.array([4, 1], dtype=np.int64))
        la = ak.Array(ak.contents.ListArray(starts, stops, ak.contents.NumpyArray(np.array([10.0, 20.0, 30.0, 40.0]))))
        self.assertEqual(hc.sum(la).tolist(), [70.0, 10.0])

        emp = ak.Array([[], []])
        self.assertEqual(hc.counts(emp).tolist(), [0, 0])
        self.assertEqual(hc.sum(emp).tolist(), [0.0, 0.0])


class TestTables(unittest.TestCase):
    @unittest.skipUnless(has("awkward"), "needs awkward")
    def test_delta_r_matching_and_cleaning(self):
        import awkward as ak

        a_eta = ak.values_astype(ak.Array([[0.0], [0.0, 1.0, 2.0], [], [0.5]]), np.float32)[1:]
        a_phi = ak.values_astype(ak.Array([[0.0], [0.0, 0.0, 0.0], [], [0.1]]), np.float32)[1:]
        b_eta = ak.values_astype(ak.Array([[0.0], [0.05, 0.9], [0.0], []]), np.float64)[1:]
        b_phi = ak.values_astype(ak.Array([[0.0], [0.0, 0.1], [0.0], []]), np.float64)[1:]

        # nearest (unbounded & bounded)
        m = hc.nearest(a_eta, a_phi, b_eta, b_phi)
        self.assertIsInstance(m.layout.content, ak.contents.IndexedOptionArray)
        self.assertEqual(m.index.tolist(), [[0, 1, 1], [], [None]])
        self.assertAlmostEqual(m.delta_r.tolist()[0][0], 0.05, places=6)

        mw = hc.nearest(a_eta, a_phi, b_eta, b_phi, max_dr=0.4)
        mw2 = hc.nearest_within(a_eta, a_phi, b_eta, b_phi, 0.4)
        self.assertEqual(mw.index.tolist(), [[0, 1, None], [], [None]])
        self.assertEqual(mw.index.tolist(), mw2.index.tolist())

        # farthest, ranked_nearest, ranked_farthest
        f = hc.farthest(a_eta, a_phi, b_eta, b_phi)
        self.assertEqual(f.index.tolist(), [[1, 0, 0], [], [None]])
        rn1 = hc.ranked_nearest(a_eta, a_phi, b_eta, b_phi, 1)
        self.assertEqual(rn1.index.tolist(), [[1, 0, 0], [], [None]])
        rf1 = hc.ranked_farthest(a_eta, a_phi, b_eta, b_phi, 1)
        self.assertEqual(rf1.index.tolist(), [[0, 1, 1], [], [None]])

        # cleaning predicates & min_dr
        self.assertEqual(hc.none_within_dr(a_eta, a_phi, b_eta, b_phi, 0.4).tolist(), [[False, False, True], [], [True]])
        self.assertEqual(hc.any_within_dr(a_eta, a_phi, b_eta, b_phi, 0.4).tolist(), [[True, True, False], [], [False]])
        self.assertEqual(hc.count_within_dr(a_eta, a_phi, b_eta, b_phi, 1.5).tolist(), [[2, 2, 1], [], [0]])
        mdr = hc.min_dr(a_eta, a_phi, b_eta, b_phi)
        self.assertAlmostEqual(mdr.tolist()[0][0], 0.05, places=6)
        self.assertEqual(mdr.tolist()[2], [None])

        # nearest_self & match_unique
        ns = hc.nearest_self(a_eta, a_phi)
        self.assertEqual(ns.index.tolist(), [[1, 0, 1], [], [None]])

        mu = hc.match_unique(
            ak.Array([[0.0, 0.2]]),
            ak.Array([[0.0, 0.0]]),
            ak.Array([[0.05]]),
            ak.Array([[0.0]]),
            0.5,
        )
        self.assertEqual(mu.index.tolist(), [[0, None]])

    @unittest.skipUnless(has("pyarrow"), "needs pyarrow")
    def test_tables_pyarrow_struct_list(self):
        import pyarrow as pa

        # Sliced ListArray (offsets[0] > 0) and ChunkedArray!
        a_eta = pa.array([[9.0], [0.0, 2.0], []], type=pa.list_(pa.float32())).slice(1)
        a_phi = pa.array([[9.0], [0.0, 0.0], []], type=pa.list_(pa.float32())).slice(1)
        b_eta = pa.chunked_array([
            pa.array([[0.1]], type=pa.list_(pa.float32())),
            pa.array([[0.0]], type=pa.list_(pa.float32())),
        ])
        b_phi = pa.chunked_array([
            pa.array([[0.0]], type=pa.list_(pa.float32())),
            pa.array([[0.0]], type=pa.list_(pa.float32())),
        ])
        m = hc.nearest(a_eta, a_phi, b_eta, b_phi, max_dr=0.4)
        self.assertIsInstance(m, pa.LargeListArray)
        self.assertEqual(m.to_pylist()[0][0]["index"], 0)
        self.assertIsNone(m.to_pylist()[0][1])
        self.assertEqual(m.to_pylist()[1], [])

    @unittest.skipUnless(has("awkward") and has("coffea"), "needs awkward and coffea")
    def test_tables_coffea_parity(self):
        import awkward as ak
        from coffea.nanoevents.methods import vector as coffea_vec

        rng = np.random.default_rng(2026)
        n_ev = 200
        ca = rng.integers(0, 8, size=n_ev)
        cb = rng.integers(0, 6, size=n_ev)
        a_off = hc.counts_to_offsets(ca)
        b_off = hc.counts_to_offsets(cb)
        a_eta = hc.to_awkward(a_off, rng.uniform(-2.5, 2.5, int(a_off[-1])).astype(np.float32))
        a_phi = hc.to_awkward(a_off, rng.uniform(-math.pi, math.pi, int(a_off[-1])).astype(np.float32))
        b_eta = hc.to_awkward(b_off, rng.uniform(-2.5, 2.5, int(b_off[-1])).astype(np.float32))
        b_phi = hc.to_awkward(b_off, rng.uniform(-math.pi, math.pi, int(b_off[-1])).astype(np.float32))

        va = ak.zip(
            {
                "pt": ak.ones_like(a_eta, dtype=np.float64),
                "eta": ak.values_astype(a_eta, np.float64),
                "phi": ak.values_astype(a_phi, np.float64),
                "mass": ak.zeros_like(a_eta, dtype=np.float64),
            },
            with_name="PtEtaPhiMLorentzVector",
            behavior=coffea_vec.behavior,
        )
        vb = ak.zip(
            {
                "pt": ak.ones_like(b_eta, dtype=np.float64),
                "eta": ak.values_astype(b_eta, np.float64),
                "phi": ak.values_astype(b_phi, np.float64),
                "mass": ak.zeros_like(b_eta, dtype=np.float64),
            },
            with_name="PtEtaPhiMLorentzVector",
            behavior=coffea_vec.behavior,
        )

        mt = va.metric_table(vb)
        cf_none = ak.all(mt >= 0.4, axis=2)
        cf_any = ak.any(mt < 0.4, axis=2)
        cf_cnt = ak.sum(mt < 0.4, axis=2)
        cf_min = ak.min(mt, axis=2)

        self.assertEqual(hc.none_within_dr(a_eta, a_phi, b_eta, b_phi, 0.4).tolist(), cf_none.tolist())
        self.assertEqual(hc.any_within_dr(a_eta, a_phi, b_eta, b_phi, 0.4).tolist(), cf_any.tolist())
        self.assertEqual(hc.count_within_dr(a_eta, a_phi, b_eta, b_phi, 0.4).tolist(), cf_cnt.tolist())
        got_min = hc.min_dr(a_eta, a_phi, b_eta, b_phi)
        self.assertEqual(ak.is_none(got_min, axis=1).tolist(), ak.is_none(cf_min, axis=1).tolist())
        assert_allclose_with_nan(
            self,
            ak.flatten(ak.drop_none(got_min, axis=1)),
            ak.flatten(ak.drop_none(cf_min, axis=1)),
            rtol=1e-12,
            atol=1e-12,
        )
        # nearest_within parity vs coffea nearest(..., threshold=0.4)
        cf_obj, cf_dr = va.nearest(vb, return_metric=True, threshold=0.4)
        got_nw = hc.nearest(a_eta, a_phi, b_eta, b_phi, max_dr=0.4)
        self.assertEqual(ak.is_none(got_nw, axis=1).tolist(), ak.is_none(cf_obj, axis=1).tolist())
        cf_dr_masked = ak.mask(cf_dr, ~ak.is_none(cf_obj, axis=1))
        assert_allclose_with_nan(
            self,
            ak.flatten(ak.drop_none(got_nw.delta_r, axis=1)),
            ak.flatten(ak.drop_none(cf_dr_masked, axis=1)),
            rtol=1e-12,
            atol=1e-12,
        )
        matched_b_eta = hc.take_values(b_eta, got_nw.index)
        assert_allclose_with_nan(
            self,
            ak.flatten(ak.drop_none(matched_b_eta, axis=1)),
            ak.flatten(ak.drop_none(cf_obj.eta, axis=1)),
            rtol=1e-12,
            atol=1e-12,
        )


class TestBits(unittest.TestCase):
    def test_all_eight_int_widths_and_numpy_parity(self):
        for dt in (np.uint8, np.uint16, np.uint32, np.uint64, np.int8, np.int16, np.int32, np.int64):
            arr = np.array([0, 1, 2, 6, 7, 15], dtype=dt)
            self.assertEqual(hc.bit_and(arr, 6).dtype, dt)
            np.testing.assert_array_equal(hc.bit_and(arr, 6), np.bitwise_and(arr, dt(6)))
            np.testing.assert_array_equal(hc.bit_or(arr, 1), np.bitwise_or(arr, dt(1)))
            np.testing.assert_array_equal(hc.bit_xor(arr, 3), np.bitwise_xor(arr, dt(3)))
            np.testing.assert_array_equal(hc.bit_not(arr), np.invert(arr))
            np.testing.assert_array_equal(hc.shift_left(arr, 1), np.left_shift(arr, dt(1)))
            np.testing.assert_array_equal(hc.shift_right(arr, 1), np.right_shift(arr, dt(1)))
            np.testing.assert_array_equal(hc.has_bit(arr, 1), [False, False, True, True, True, True])
            np.testing.assert_array_equal(hc.has_all_bits(arr, 6), [False, False, False, True, True, True])
            np.testing.assert_array_equal(hc.has_any_bits(arr, 6), [False, False, True, True, True, True])
            np.testing.assert_array_equal(hc.popcount(arr), np.bitwise_count(arr))

        # High bit (bit 15 = 1 << 15) on signed i16 (NanoAOD GenPart_statusFlags)
        flags = np.array([0, (1 << 8) | (1 << 13), -1], dtype=np.int16)
        np.testing.assert_array_equal(hc.has_bit(flags, 15), [False, False, True])
        np.testing.assert_array_equal(hc.has_all_bits(flags, 1 << 15), [False, False, True])
        np.testing.assert_array_equal(hc.popcount(flags), [0, 2, 16])

        # extract_bits on i32 vidNestedWPBitmap
        vid = np.array([(0b100 << 27) | (0b011 << 21) | (0b010 << 3) | 0b101, -1], dtype=np.int32)
        np.testing.assert_array_equal(hc.extract_bits(vid, 3, 3), [0b010, 0b111])
        np.testing.assert_array_equal(hc.extract_bits(vid, 27, 3), [0b100, 0b111])

        # Overshift clamping
        np.testing.assert_array_equal(hc.shift_left(np.array([1, 2], dtype=np.uint8), 8), [0, 0])
        np.testing.assert_array_equal(hc.shift_right(np.array([-1, 7], dtype=np.int8), 8), [-1, 0])

    @unittest.skipUnless(has("awkward"), "needs awkward")
    def test_bits_jagged_awkward(self):
        import awkward as ak

        jet_id = ak.values_astype(ak.Array([[0, 2, 6], [], [1, 7]]), np.uint8)
        tight = hc.has_bit(jet_id, 1)
        self.assertEqual(tight.tolist(), [[False, True, True], [], [False, True]])


class TestAnalysisAndHist(unittest.TestCase):
    def test_packed_selection_weights_lumi_mask(self):
        # PackedSelection including >64 cuts (multi-bank!)
        sel = hc.PackedSelection(4)
        sel.add("trigger", np.array([True, True, False, True]))
        sel.add("pt", np.array([True, False, True, True]))
        for i in range(65):
            sel.add(f"extra_{i}", np.array([True, True, True, i % 2 == 0]))
        self.assertEqual(sel.n_events, 4)
        self.assertEqual(len(sel.names), 67)
        np.testing.assert_array_equal(sel.all("trigger", "pt"), [True, False, False, True])
        np.testing.assert_array_equal(sel.all(["trigger", "pt"]), [True, False, False, True])
        np.testing.assert_array_equal(sel.any("trigger", "pt"), [True, True, True, True])
        np.testing.assert_array_equal(sel.all_false("trigger", "pt"), [False, False, False, False])
        np.testing.assert_array_equal(sel.require(trigger=True, pt=False), [False, True, False, False])
        np.testing.assert_array_equal(sel.require({"trigger": True, "pt": True}), [True, False, False, True])
        np.testing.assert_array_equal(sel.all("trigger", "extra_64"), [True, True, False, True])

        w = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        cf = sel.cutflow(["trigger", "pt"], weights=w)
        self.assertEqual([s.name for s in cf], ["all", "trigger", "pt"])
        self.assertEqual([s.count for s in cf], [4, 3, 2])
        self.assertAlmostEqual(cf[2].sum_weights, 5.0)
        self.assertAlmostEqual(cf[2].sum_weights_sq, 17.0)

        nm1 = sel.n_minus_one(["trigger", "pt"], weights=w)
        self.assertEqual([s.count for s in nm1], [3, 3])
        with self.assertRaises(KeyError):
            sel.all("missing")
        with self.assertRaises(ValueError):
            sel.add("trigger", np.array([True, True, True, True]))

        # Weights (exact even with zero nominal!)
        wts = hc.Weights(3)
        wts.add_nominal("gen", np.array([1.0, 2.0, -1.0], dtype=np.float32))
        wts.add("pu", [0.0, 1.1, 1.0], [0.5, 1.2, 1.05], [0.25, 1.0, 0.95])
        wts.add("sf", [1.0, 1.0, 1.0], [1.1, 1.1, 1.1], [0.9, 0.9, 0.9], shift=True)
        self.assertEqual(wts.variations, ["puUp", "puDown", "sfUp", "sfDown"])
        assert_allclose_with_nan(self, wts.weight(), [0.0, 2.2, -1.0])
        assert_allclose_with_nan(self, wts.weight("puUp"), [0.5, 2.4, -1.05])
        assert_allclose_with_nan(self, wts.weight("sfDown"), [0.0, 1.98, -0.9])
        assert_allclose_with_nan(self, wts.partial_weight(include=["gen"]), [1.0, 2.0, -1.0])
        assert_allclose_with_nan(self, wts.partial_weight(exclude=["pu", "sf"]), [1.0, 2.0, -1.0])
        st = wts.stats("puUp")
        self.assertEqual(st.count, 3)
        self.assertAlmostEqual(st.sumw, 0.5 + 2.4 - 1.05)
        with self.assertRaises(KeyError):
            wts.weight("noSuchUp")

        # LumiMask (ranges, dict, and JSON file)
        golden = {"273158": [[1, 100], [101, 200], [300, 350]], "273302": [[10, 20]]}
        lumi = hc.LumiMask.from_json(golden)
        self.assertTrue(lumi.contains(273158, 150))
        self.assertFalse(lumi.contains(273158, 250))
        runs = np.array([273158, 273158, 273302], dtype=np.uint32)
        lumis = np.array([100, 250, 15], dtype=np.uint32)
        np.testing.assert_array_equal(lumi(runs, lumis), [True, False, True])
        with tempfile.NamedTemporaryFile("w", suffix=".json") as tf:
            json.dump(golden, tf)
            tf.flush()
            lumi_file = hc.LumiMask.from_json(pathlib.Path(tf.name))
            np.testing.assert_array_equal(lumi_file.mask(runs.astype(np.int64), lumis.astype(np.int64)), [True, False, True])

    @unittest.skipUnless(has("coffea"), "needs coffea")
    def test_coffea_packed_selection_and_weights_parity(self):
        from coffea.analysis_tools import PackedSelection as CoffeaSel
        from coffea.analysis_tools import Weights as CoffeaWeights

        rng = np.random.default_rng(7)
        n = 500
        m1 = rng.random(n) > 0.3
        m2 = rng.random(n) > 0.5
        m3 = rng.random(n) > 0.7
        w = rng.uniform(0.5, 2.0, n)
        up = w * 1.1
        dn = w * 0.9

        s_hc, s_cf = hc.PackedSelection(n), CoffeaSel()
        for name, m in [("m1", m1), ("m2", m2), ("m3", m3)]:
            s_hc.add(name, m)
            s_cf.add(name, m)
        np.testing.assert_array_equal(s_hc.all("m1", "m2", "m3"), s_cf.all("m1", "m2", "m3"))
        np.testing.assert_array_equal(s_hc.any("m1", "m3"), s_cf.any("m1", "m3"))
        np.testing.assert_array_equal(s_hc.require(m1=True, m2=False), s_cf.require(m1=True, m2=False))

        w_hc, w_cf = hc.Weights(n), CoffeaWeights(n)
        w_hc.add("w1", w, up, dn)
        w_cf.add("w1", w, up, dn)
        assert_allclose_with_nan(self, w_hc.weight(), w_cf.weight())
        assert_allclose_with_nan(self, w_hc.weight("w1Up"), w_cf.weight("w1Up"))
        assert_allclose_with_nan(self, w_hc.weight("w1Down"), w_cf.weight("w1Down"))

    def test_hist_and_searchsorted_parity(self):
        edges = np.array([0.0, 1.0, 1.0, 2.0])
        vals = np.array([-1.0, 0.0, 1.0, 1.5, 2.0, 3.0, float("nan")])
        np.testing.assert_array_equal(hc.searchsorted_left(edges, vals), np.searchsorted(edges, vals, side="left"))
        np.testing.assert_array_equal(hc.searchsorted_right(edges, vals), np.searchsorted(edges, vals, side="right"))

        # 1D regular & in-place accumulation
        data = np.array([-5.0, 0.0, 2.5, 9.99999, 10.0, float("nan")], dtype=np.float32)
        c = hc.fill_1d_regular(4, 0.0, 10.0, data)
        np.testing.assert_array_equal(c, [1, 1, 1, 0, 1, 1])
        hc.fill_1d_regular(4, 0.0, 10.0, data, counts=c)
        np.testing.assert_array_equal(c, [2, 2, 2, 0, 2, 2])

        # 1D variable & weighted
        vedges = np.array([0.0, 10.0, 30.0, 100.0])
        vdata = np.array([-1.0, 0.0, 10.0, 99.9, 100.0, float("nan")])
        vw = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 99.0])
        np.testing.assert_array_equal(hc.fill_1d_variable(vedges, vdata), [1, 1, 1, 1, 1])
        sw, sw2 = hc.fill_weighted_1d_variable(vedges, vdata, vw)
        np.testing.assert_allclose(sw, [1.0, 2.0, 3.0, 4.0, 5.0])
        np.testing.assert_allclose(sw2, [1.0, 4.0, 9.0, 16.0, 25.0])

        # Multi-weight 1D regular & variable
        w2 = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        msw, msw2 = hc.fill_multi_weight_1d_regular(4, 0.0, 10.0, data, [vw, w2])
        self.assertEqual(msw.shape, (2, 6))
        sw_a, sw2_a = hc.fill_weighted_1d_regular(4, 0.0, 10.0, data, vw)
        sw_b, sw2_b = hc.fill_weighted_1d_regular(4, 0.0, 10.0, data, w2)
        np.testing.assert_allclose(msw[0], sw_a)
        np.testing.assert_allclose(msw[1], sw_b)
        np.testing.assert_allclose(msw2[0], sw2_a)
        np.testing.assert_allclose(msw2[1], sw2_b)

        # 2D regular & variable (verify vs hist / boost-histogram when available)
        rng = np.random.default_rng(123)
        x2 = rng.uniform(-1.0, 11.0, 1000).astype(np.float32)
        y2 = rng.uniform(-1.0, 6.0, 1000).astype(np.float32)
        w2d = rng.uniform(0.5, 2.0, 1000)
        x2[10] = np.float32("nan")
        s2, s2_sq = hc.fill_weighted_2d_regular(5, 0.0, 10.0, 4, 0.0, 5.0, x2, y2, weights=w2d)
        self.assertEqual(s2.shape, (7, 6))
        # NaN entry is ignored (unlike boost-histogram which routes NaN to overflow).
        valid_2d = ~np.isnan(x2) & ~np.isnan(y2)
        self.assertAlmostEqual(float(s2.sum()), float(w2d[valid_2d].sum()), places=12)
        if has("hist"):
            import hist as bh

            h = bh.Hist(
                bh.axis.Regular(5, 0.0, 10.0),
                bh.axis.Regular(4, 0.0, 5.0),
                storage=bh.storage.Weight(),
            )
            h.fill(x2[valid_2d].astype(np.float64), y2[valid_2d].astype(np.float64), weight=w2d[valid_2d])
            np.testing.assert_allclose(s2, h.values(flow=True), rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(s2_sq, h.variances(flow=True), rtol=1e-13, atol=1e-13)

        # In-place 2D accumulation
        s2_copy = s2.copy()
        s2_sq_copy = s2_sq.copy()
        hc.fill_weighted_2d_regular(5, 0.0, 10.0, 4, 0.0, 5.0, x2, y2, weights=w2d, sumw=s2, sumw2=s2_sq)
        np.testing.assert_allclose(s2, 2.0 * s2_copy)
        np.testing.assert_allclose(s2_sq, 2.0 * s2_sq_copy)


class TestGILRelease(unittest.TestCase):
    def test_concurrent_threads_run_cleanly(self):
        rng = np.random.default_rng(99)
        counts = rng.integers(0, 10, size=5000, dtype=np.int32)
        off = hc.counts_to_offsets(counts)
        n = int(off[-1])
        pt = rng.uniform(15.0, 200.0, n).astype(np.float32)
        eta = rng.uniform(-2.5, 2.5, n).astype(np.float32)
        phi = rng.uniform(-math.pi, math.pi, n).astype(np.float32)
        mass = rng.uniform(0.0, 20.0, n).astype(np.float32)
        ref = hc.pair_masses((off, pt), (off, eta), (off, phi), (off, mass))[1]

        results = [None] * 4
        errors = []

        def worker(idx):
            try:
                results[idx] = hc.pair_masses((off, pt), (off, eta), (off, phi), (off, mass))[1]
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        for r in results:
            assert_bit_identical(self, r, ref)


if __name__ == "__main__":
    unittest.main()
