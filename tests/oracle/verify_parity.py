#!/usr/bin/env python3
"""Public cross-tool verification bench for `hep-columns`.

Proves that for the EXACT SAME input `.root` file (either a `TTree` or a Format 1.0
`ROOT::RNTuple`, synthetic or real CMS NanoAOD), pure-Rust `hep-root` + `hep-columns` +
`hep-hist` reproduces the exact output structures (jagged offsets, option masks, integer/bool
values, cutflows, weights, UHI histograms and profiles) and numerical values of:

- uproot (ROOT TTree & Format 1.0 RNTuple I/O)
- Awkward Array (jagged layout, filtering, sorting, gathering, combinatorics, reductions)
- NumPy (binary search, scans, bit ops, clipping)
- vector (4-momentum kinematics, invariant masses, CM boosts, rapidity-phi)
- coffea (delta-R matching & overlap removal, PackedSelection, Weights, LumiMask)
- boost-histogram (1D/2D/category/boolean histograms & Mean/WeightedMean profiles)
- hep_columns Python bindings (optional `--check-python-bindings`, verified 0-ULP vs Rust)

Subcommands:
  generate <out_dir> [--events 500]
      Writes identical NanoAOD-shaped `TTree` and Format 1.0 `ROOT::RNTuple` `.root`
      fixtures using `uproot.recreate`.
  compare <input.root> <rust_out_dir> [--max-events N] [--check-python-bindings]
      Reads `<input.root>` via `uproot`, runs every reference Python oracle, and compares
      every output structure and element against the Rust dump in `<rust_out_dir>`.
  compare-dumps <rust_dir_a> <rust_dir_b>
      Asserts bit-for-bit (0 ULP) identity between two Rust dumps (e.g. TTree vs RNTuple).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from typing import Any

import awkward as ak
import boost_histogram as bh
import numpy as np
import uproot
import vector
from coffea.analysis_tools import PackedSelection as CoffeaSelection
from coffea.analysis_tools import Weights as CoffeaWeights
from coffea.lumi_tools import LumiMask as CoffeaLumiMask
from coffea.nanoevents.methods import vector as coffea_vec

M_Z = 91.1876


@dataclass
class CheckResult:
    name: str
    oracle: str
    elements: int
    max_abs: float | None
    max_ulp: int | None
    ok: bool
    detail: str = ""


def ulp_distance_f64(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum IEEE-754 ULP distance between two finite float64 arrays."""
    if a.size == 0:
        return 0
    ia = a.astype(np.float64, copy=False).view(np.int64)
    ib = b.astype(np.float64, copy=False).view(np.int64)
    # Map IEEE-754 sign-magnitude ordering to linear signed integers (treating -0.0 == +0.0).
    oa = np.where(ia < 0, np.int64(-0x8000_0000_0000_0000) - ia, ia)
    ob = np.where(ib < 0, np.int64(-0x8000_0000_0000_0000) - ib, ib)
    oa = np.where(a == 0.0, np.int64(0), oa)
    ob = np.where(b == 0.0, np.int64(0), ob)
    # Use Python arbitrary-precision int to avoid int64 overflow on extreme diffs.
    diff = np.abs(oa.astype(object) - ob.astype(object))
    return int(diff.max())


def ak_to_offsets_values(arr: ak.Array, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    """Extracts normalized (offsets: uint64, flat_values: dtype) from a 1-level jagged Awkward array."""
    counts = np.asarray(ak.num(arr, axis=1), dtype=np.uint64)
    offsets = np.empty(len(counts) + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    flat = np.asarray(ak.flatten(arr, axis=1), dtype=dtype)
    return offsets, flat


def ak_to_offsets_opt_values(arr: ak.Array, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts (offsets, flat_values, flat_valid) from a jagged option Awkward array."""
    counts = np.asarray(ak.num(arr, axis=1), dtype=np.uint64)
    offsets = np.empty(len(counts) + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    flat_opt = ak.flatten(arr, axis=1)
    valid = np.asarray(~ak.is_none(flat_opt), dtype=np.bool_)
    fill = 0.0 if np.issubdtype(dtype, np.floating) else -1
    flat = np.asarray(ak.fill_none(flat_opt, fill), dtype=dtype)
    return offsets, flat, valid


def ak_flat_opt(arr: ak.Array, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    """Extracts (values, valid) from a 1D option Awkward array."""
    valid = np.asarray(~ak.is_none(arr), dtype=np.bool_)
    fill = 0.0 if np.issubdtype(dtype, np.floating) else 0
    vals = np.asarray(ak.fill_none(arr, fill), dtype=dtype)
    return vals, valid


class RustDump:
    def __init__(self, out_dir: pathlib.Path):
        self.dir = out_dir
        self.manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.buf = (out_dir / "arrays.bin").read_bytes()
        self.items: dict[str, dict[str, Any]] = self.manifest["items"]

    def _slice(self, offset: int, count: int, dtype: str) -> np.ndarray:
        dt = {"f64": "<f8", "i64": "<i8", "u64": "<u8", "bool": "u1"}[dtype]
        itemsize = np.dtype(dt).itemsize
        arr = np.frombuffer(self.buf, dtype=dt, count=count, offset=offset)
        if dtype == "bool":
            return arr.astype(np.bool_)
        return arr

    def flat(self, name: str) -> np.ndarray:
        m = self.items[name]
        assert m["kind"] == "flat", f"{name} is {m['kind']}"
        return self._slice(m["offset"], m["len"], m["dtype"])

    def flat_opt(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        m = self.items[name]
        assert m["kind"] == "flat_option", f"{name} is {m['kind']}"
        vals = self._slice(m["values_offset"], m["len"], m["dtype"])
        valid = self._slice(m["valid_offset"], m["len"], "bool")
        return vals, valid

    def jagged(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        m = self.items[name]
        assert m["kind"] == "jagged", f"{name} is {m['kind']}"
        off = self._slice(m["offsets_offset"], m["offsets_len"], "u64")
        vals = self._slice(m["values_offset"], m["values_len"], m["dtype"])
        return off, vals

    def jagged_opt(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.items[name]
        assert m["kind"] == "jagged_option", f"{name} is {m['kind']}"
        off = self._slice(m["offsets_offset"], m["offsets_len"], "u64")
        vals = self._slice(m["values_offset"], m["values_len"], m["dtype"])
        valid = self._slice(m["valid_offset"], m["values_len"], "bool")
        return off, vals, valid

    def jagged_match(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = self.items[name]
        assert m["kind"] == "jagged_match", f"{name} is {m['kind']}"
        off = self._slice(m["offsets_offset"], m["offsets_len"], "u64")
        idx = self._slice(m["index_offset"], m["values_len"], "i64")
        dr = self._slice(m["delta_r_offset"], m["values_len"], "f64")
        valid = self._slice(m["valid_offset"], m["values_len"], "bool")
        return off, idx, dr, valid

    def cutflow(self, name: str) -> list[dict[str, Any]]:
        m = self.items[name]
        assert m["kind"] == "cutflow", f"{name} is {m['kind']}"
        return m["steps"]


# ---------------------------------------------------------------------------
# 1. Deterministic NanoAOD fixture generator (TTree + Format 1.0 RNTuple)
# ---------------------------------------------------------------------------


def make_jagged(counts: np.ndarray, flat: np.ndarray) -> ak.Array:
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), ak.contents.NumpyArray(flat)))


def generate_fixtures(out_dir: pathlib.Path, n_events: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261207)

    # Event-level scalars
    runs = rng.choice(np.array([273158, 273302, 274094], dtype=np.uint32), size=n_events)
    lumis = rng.integers(1, 200, size=n_events, dtype=np.uint32)
    hlt = rng.random(n_events) < 0.72
    met_pt = rng.exponential(scale=45.0, size=n_events).astype(np.float32)
    met_phi = rng.uniform(-math.pi, math.pi, size=n_events).astype(np.float32)
    # Non-dyadic + signed MC weights to stress weighted histograms & WeightedMean profiles.
    weight_pool = np.array([0.1, 0.3, 0.7, 1.25, -0.3, 1.7, 0.9], dtype=np.float64)
    gen_weight = rng.choice(weight_pool, size=n_events)

    # Jagged Jets: include empty events (0), 1, 2, ..., 7 jets
    jet_counts = rng.choice(np.array([0, 1, 2, 3, 4, 5, 6, 7]), size=n_events, p=[0.08, 0.14, 0.22, 0.20, 0.16, 0.10, 0.06, 0.04])
    n_jets = int(jet_counts.sum())
    jet_pt = (rng.exponential(scale=55.0, size=n_jets) + 15.0).astype(np.float32)
    jet_eta = rng.uniform(-3.0, 3.0, size=n_jets).astype(np.float32)
    jet_phi = rng.uniform(-math.pi, math.pi, size=n_jets).astype(np.float32)
    if n_jets >= 4:
        # Inject exact boundary angles near +-pi.
        jet_phi[0] = np.float32(math.pi)
        jet_phi[1] = np.float32(-math.pi)
        jet_phi[2] = np.float32(3.1415)
        jet_phi[3] = np.float32(-3.1415)
    jet_mass = (rng.uniform(2.0, 22.0, size=n_jets)).astype(np.float32)
    jet_id = rng.choice(np.array([0, 1, 2, 6], dtype=np.int32), size=n_jets, p=[0.08, 0.12, 0.30, 0.50])
    jet_btag = rng.uniform(0.0, 1.0, size=n_jets).astype(np.float32)

    # Jagged Muons
    mu_counts = rng.choice(np.array([0, 1, 2, 3]), size=n_events, p=[0.35, 0.30, 0.25, 0.10])
    n_mu = int(mu_counts.sum())
    mu_pt = (rng.exponential(scale=35.0, size=n_mu) + 8.0).astype(np.float32)
    mu_eta = rng.uniform(-2.6, 2.6, size=n_mu).astype(np.float32)
    mu_phi = rng.uniform(-math.pi, math.pi, size=n_mu).astype(np.float32)
    mu_mass = np.full(n_mu, 0.105658, dtype=np.float32)
    mu_charge = rng.choice(np.array([-1, 1], dtype=np.int32), size=n_mu)
    mu_loose = rng.random(n_mu) < 0.85
    mu_iso = rng.exponential(scale=0.12, size=n_mu).astype(np.float32)
    # Muon_jetIdx: mix of valid event-local jet indices and -1 unmatched sentinels.
    mu_jidx = np.full(n_mu, -1, dtype=np.int32)
    mu_pos = 0
    for ev in range(n_events):
        nj = int(jet_counts[ev])
        nm = int(mu_counts[ev])
        for k in range(nm):
            if nj > 0 and rng.random() < 0.65:
                mu_jidx[mu_pos + k] = int(rng.integers(0, nj))
        mu_pos += nm

    # Jagged Electrons with realistic 10 x 3-bit VID bitmap
    el_counts = rng.choice(np.array([0, 1, 2]), size=n_events, p=[0.55, 0.30, 0.15])
    n_el = int(el_counts.sum())
    el_pt = (rng.exponential(scale=30.0, size=n_el) + 10.0).astype(np.float32)
    el_eta = rng.uniform(-2.5, 2.5, size=n_el).astype(np.float32)
    el_phi = rng.uniform(-math.pi, math.pi, size=n_el).astype(np.float32)
    el_mass = np.full(n_el, 0.000511, dtype=np.float32)
    el_charge = rng.choice(np.array([-1, 1], dtype=np.int32), size=n_el)
    el_vid = np.zeros(n_el, dtype=np.int32)
    for i in range(n_el):
        bits = 0
        # 50% pass all 9 non-iso cuts >= 3 (some fail iso cut 7 to test no-iso extraction).
        pass_med = rng.random() < 0.5
        for cut in range(10):
            if cut == 7:
                val = int(rng.integers(0, 5))
            elif pass_med:
                val = int(rng.integers(3, 5))
            else:
                val = int(rng.integers(0, 5))
            bits |= (val & 0x7) << (cut * 3)
        el_vid[i] = bits

    # Jagged GenPart decay chains (proton -> top -> top copy -> W -> b / mu) + empty events
    gp_mom_list: list[list[int]] = []
    gp_pdg_list: list[list[int]] = []
    gp_sf_list: list[list[int]] = []
    for ev in range(n_events):
        mode = ev % 4
        if mode == 0:
            gp_mom_list.append([])
            gp_pdg_list.append([])
            gp_sf_list.append([])
        elif mode == 1:
            # proton(2212) -> top(6) -> top(6) -> W(24) -> mu(13), plus b(5) from top(6)
            gp_mom_list.append([-1, 0, 1, 2, 3, 2])
            gp_pdg_list.append([2212, 6, 6, 24, 13, 5])
            gp_sf_list.append([0, 1 << 8, (1 << 8) | (1 << 13), (1 << 8) | (1 << 13), 1 | (1 << 8) | (1 << 13), (1 << 8) | (1 << 13)])
        elif mode == 2:
            # Drell-Yan: q(2) -> Z(23) -> Z(23) -> mu+( -13 ), mu-( 13 )
            gp_mom_list.append([-1, 0, 1, 2, 2])
            gp_pdg_list.append([2, 23, 23, -13, 13])
            gp_sf_list.append([1 << 7, 1 << 8, (1 << 8) | (1 << 13), (1 << 8) | (1 << 13), 1 << 13])
        else:
            # Anti-top copy chain (-6 -> -6 -> -6 -> -24 -> -11) + independent gluon(21)
            gp_mom_list.append([-1, 0, 1, 2, 3, -1])
            gp_pdg_list.append([21, -6, -6, -6, -24, 21])
            gp_sf_list.append([0, 1 << 8, 1 << 8, (1 << 8) | (1 << 13), (1 << 8) | (1 << 13), 0x3F01])

    gp_mom = ak.values_astype(ak.Array(gp_mom_list), np.int32)
    gp_pdg = ak.values_astype(ak.Array(gp_pdg_list), np.int32)
    gp_sf = ak.values_astype(ak.Array(gp_sf_list), np.int32)

    jet_ak = ak.zip({
        "pt": make_jagged(jet_counts, jet_pt),
        "eta": make_jagged(jet_counts, jet_eta),
        "phi": make_jagged(jet_counts, jet_phi),
        "mass": make_jagged(jet_counts, jet_mass),
        "jetId": make_jagged(jet_counts, jet_id),
        "btagDeepFlavB": make_jagged(jet_counts, jet_btag),
    })
    mu_ak = ak.zip({
        "pt": make_jagged(mu_counts, mu_pt),
        "eta": make_jagged(mu_counts, mu_eta),
        "phi": make_jagged(mu_counts, mu_phi),
        "mass": make_jagged(mu_counts, mu_mass),
        "charge": make_jagged(mu_counts, mu_charge),
        "looseId": make_jagged(mu_counts, mu_loose),
        "pfRelIso04_all": make_jagged(mu_counts, mu_iso),
        "jetIdx": make_jagged(mu_counts, mu_jidx),
    })
    el_ak = ak.zip({
        "pt": make_jagged(el_counts, el_pt),
        "eta": make_jagged(el_counts, el_eta),
        "phi": make_jagged(el_counts, el_phi),
        "mass": make_jagged(el_counts, el_mass),
        "charge": make_jagged(el_counts, el_charge),
        "vidNestedWPBitmap": make_jagged(el_counts, el_vid),
    })
    gp_ak = ak.zip({
        "genPartIdxMother": gp_mom,
        "pdgId": gp_pdg,
        "statusFlags": gp_sf,
    })

    # 1. Write standard CMS NanoAOD-style TTree via uproot.recreate
    ttree_path = out_dir / "nanoaod_fixture_ttree.root"
    with uproot.recreate(ttree_path) as f:
        branch_types = {
            "run": np.uint32,
            "luminosityBlock": np.uint32,
            "HLT_IsoMu24": np.bool_,
            "MET_pt": np.float32,
            "MET_phi": np.float32,
            "genWeight": np.float64,
            "Jet": jet_ak.type.content,
            "Muon": mu_ak.type.content,
            "Electron": el_ak.type.content,
            "GenPart": gp_ak.type.content,
        }
        t = f.mktree("Events", branch_types)
        t.extend({
            "run": runs,
            "luminosityBlock": lumis,
            "HLT_IsoMu24": hlt,
            "MET_pt": met_pt,
            "MET_phi": met_phi,
            "genWeight": gen_weight,
            "Jet": jet_ak,
            "Muon": mu_ak,
            "Electron": el_ak,
            "GenPart": gp_ak,
        })

    # 2. Write identical data as Format 1.0 ROOT::RNTuple via uproot.recreate
    rnt_path = out_dir / "nanoaod_fixture_rntuple.root"
    rnt_data = {
        "run": runs,
        "luminosityBlock": lumis,
        "HLT_IsoMu24": hlt,
        "MET_pt": met_pt,
        "MET_phi": met_phi,
        "genWeight": gen_weight,
        "Jet_pt": make_jagged(jet_counts, jet_pt),
        "Jet_eta": make_jagged(jet_counts, jet_eta),
        "Jet_phi": make_jagged(jet_counts, jet_phi),
        "Jet_mass": make_jagged(jet_counts, jet_mass),
        "Jet_jetId": make_jagged(jet_counts, jet_id),
        "Jet_btagDeepFlavB": make_jagged(jet_counts, jet_btag),
        "Muon_pt": make_jagged(mu_counts, mu_pt),
        "Muon_eta": make_jagged(mu_counts, mu_eta),
        "Muon_phi": make_jagged(mu_counts, mu_phi),
        "Muon_mass": make_jagged(mu_counts, mu_mass),
        "Muon_charge": make_jagged(mu_counts, mu_charge),
        "Muon_looseId": make_jagged(mu_counts, mu_loose),
        "Muon_pfRelIso04_all": make_jagged(mu_counts, mu_iso),
        "Muon_jetIdx": make_jagged(mu_counts, mu_jidx),
        "Electron_pt": make_jagged(el_counts, el_pt),
        "Electron_eta": make_jagged(el_counts, el_eta),
        "Electron_phi": make_jagged(el_counts, el_phi),
        "Electron_mass": make_jagged(el_counts, el_mass),
        "Electron_charge": make_jagged(el_counts, el_charge),
        "Electron_vidNestedWPBitmap": make_jagged(el_counts, el_vid),
        "GenPart_genPartIdxMother": gp_mom,
        "GenPart_pdgId": gp_pdg,
        "GenPart_statusFlags": gp_sf,
    }
    with uproot.recreate(rnt_path) as f:
        f.mkrntuple("Events", rnt_data)

    print(
        f"Generated {n_events}-event NanoAOD fixtures via uproot:\n"
        f"  TTree:   {ttree_path} ({ttree_path.stat().st_size:,} B)\n"
        f"  RNTuple: {rnt_path} ({rnt_path.stat().st_size:,} B)"
    )


# ---------------------------------------------------------------------------
# 2. Live Python oracle comparison against Rust dump
# ---------------------------------------------------------------------------


def read_uproot_events(root_path: pathlib.Path, max_events: int | None):
    f = uproot.open(root_path)
    ev = f["Events"]
    keys = set(ev.keys())
    n = ev.num_entries if max_events is None else min(ev.num_entries, max_events)

    def load(name: str) -> ak.Array:
        return ev[name].array(entry_stop=n, library="ak")

    return f, keys, n, load


def ref_distinct_parent(mom_ak: ak.Array, pdg_ak: ak.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference Coffea GenParticle.distinctParent walk (with cycle guard)."""
    offs, moms = ak_to_offsets_values(mom_ak, np.int64)
    _, pdgs = ak_to_offsets_values(pdg_ak, np.int64)
    vals = np.full(len(moms), -1, dtype=np.int64)
    valid = np.zeros(len(moms), dtype=np.bool_)
    for ev in range(len(offs) - 1):
        s, e = int(offs[ev]), int(offs[ev + 1])
        length = e - s
        for i in range(length):
            my_pdg = int(pdgs[s + i])
            cur = int(moms[s + i])
            steps = 0
            while 0 <= cur < length and steps < length:
                if int(pdgs[s + cur]) != my_pdg:
                    vals[s + i] = cur
                    valid[s + i] = True
                    break
                cur = int(moms[s + cur])
                steps += 1
    return offs, vals, valid


def ref_has_ancestor(mom_ak: ak.Array, pdg_ak: ak.Array, target_abs_pdg: int) -> tuple[np.ndarray, np.ndarray]:
    offs, moms = ak_to_offsets_values(mom_ak, np.int64)
    _, pdgs = ak_to_offsets_values(pdg_ak, np.int64)
    out = np.zeros(len(moms), dtype=np.bool_)
    for ev in range(len(offs) - 1):
        s, e = int(offs[ev]), int(offs[ev + 1])
        length = e - s
        for i in range(length):
            cur = int(moms[s + i])
            steps = 0
            while 0 <= cur < length and steps < length:
                if abs(int(pdgs[s + cur])) == target_abs_pdg:
                    out[s + i] = True
                    break
                cur = int(moms[s + cur])
                steps += 1
    return offs, out


def ref_children_counts(mom_ak: ak.Array) -> tuple[np.ndarray, np.ndarray]:
    offs, moms = ak_to_offsets_values(mom_ak, np.int64)
    out = np.zeros(len(moms), dtype=np.uint64)
    for ev in range(len(offs) - 1):
        s, e = int(offs[ev]), int(offs[ev + 1])
        length = e - s
        for i in range(length):
            m = int(moms[s + i])
            if 0 <= m < length:
                out[s + m] += 1
    return offs, out


def ref_ranked_match(
    a_eta: ak.Array,
    a_phi: ak.Array,
    b_eta: ak.Array,
    b_phi: ak.Array,
    rank: int | None = None,
    farthest: bool = False,
    self_match: bool = False,
    max_dr: float | None = None,
    unique: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference pure-NumPy/Awkward per-event delta-R matching oracle."""
    a_off, ae = ak_to_offsets_values(a_eta, np.float64)
    _, ap = ak_to_offsets_values(a_phi, np.float64)
    b_off, be = ak_to_offsets_values(b_eta, np.float64)
    _, bp = ak_to_offsets_values(b_phi, np.float64)
    n_ev = len(a_off) - 1
    idx_out = np.full(len(ae), -1, dtype=np.int64)
    dr_out = np.full(len(ae), np.nan, dtype=np.float64)
    valid_out = np.zeros(len(ae), dtype=np.bool_)

    for ev in range(n_ev):
        as_, ae_ = int(a_off[ev]), int(a_off[ev + 1])
        bs_, be_ = int(b_off[ev]), int(b_off[ev + 1])
        na, nb = ae_ - as_, be_ - bs_
        if na == 0 or nb == 0:
            continue
        deta = ae[as_:ae_, None] - be[None, bs_:be_]
        dphi = (ap[as_:ae_, None] - bp[None, bs_:be_] + math.pi) % (2.0 * math.pi) - math.pi
        dr = np.hypot(deta, dphi)
        if self_match:
            np.fill_diagonal(dr, np.nan)

        if unique:
            # Greedy 1-to-1 closest-pair matching within max_dr, breaking ties by (a_idx, b_idx).
            cands = []
            for i in range(na):
                for j in range(nb):
                    d = float(dr[i, j])
                    if not math.isnan(d) and (max_dr is None or d <= max_dr):
                        cands.append((d, i, j))
            cands.sort(key=lambda t: (t[0], t[1], t[2]))
            used_a = set()
            used_b = set()
            for d, i, j in cands:
                if i not in used_a and j not in used_b:
                    used_a.add(i)
                    used_b.add(j)
                    idx_out[as_ + i] = j
                    dr_out[as_ + i] = d
                    valid_out[as_ + i] = True
            continue

        for i in range(na):
            row = dr[i]
            pairs = [(float(row[j]), j) for j in range(nb) if not math.isnan(float(row[j]))]
            if not pairs:
                continue
            if farthest:
                # Farthest breaks ties by smaller target index.
                pairs.sort(key=lambda t: (-t[0], t[1]))
                d, j = pairs[0]
            else:
                pairs.sort(key=lambda t: (t[0], t[1]))
                k = 0 if rank is None else rank
                if k >= len(pairs):
                    continue
                d, j = pairs[k]
            if max_dr is not None and d > max_dr:
                continue
            idx_out[as_ + i] = j
            dr_out[as_ + i] = d
            valid_out[as_ + i] = True
    return a_off, idx_out, dr_out, valid_out


def compare_exact(
    results: list[CheckResult],
    name: str,
    oracle: str,
    got: np.ndarray,
    exp: np.ndarray,
    got_off: np.ndarray | None = None,
    exp_off: np.ndarray | None = None,
    got_valid: np.ndarray | None = None,
    exp_valid: np.ndarray | None = None,
) -> None:
    if got_off is not None and exp_off is not None:
        if not np.array_equal(got_off, exp_off):
            results.append(CheckResult(name, oracle, int(got.size), None, None, False, "offsets mismatch"))
            return
    if got_valid is not None and exp_valid is not None:
        if not np.array_equal(got_valid, exp_valid):
            results.append(CheckResult(name, oracle, int(got.size), None, None, False, "valid mask mismatch"))
            return
        ok = bool(np.array_equal(got[got_valid], exp[exp_valid]))
    else:
        ok = bool(got.shape == exp.shape and np.array_equal(got, exp))
    results.append(
        CheckResult(name, oracle, int(got.size), 0.0 if ok else None, 0 if ok else None, ok, "" if ok else "exact mismatch")
    )


def compare_float(
    results: list[CheckResult],
    name: str,
    oracle: str,
    got: np.ndarray,
    exp: np.ndarray,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    got_off: np.ndarray | None = None,
    exp_off: np.ndarray | None = None,
    got_valid: np.ndarray | None = None,
    exp_valid: np.ndarray | None = None,
) -> None:
    if got_off is not None and exp_off is not None:
        if not np.array_equal(got_off, exp_off):
            results.append(CheckResult(name, oracle, int(got.size), None, None, False, "offsets mismatch"))
            return
    if got_valid is not None and exp_valid is not None:
        if not np.array_equal(got_valid, exp_valid):
            results.append(CheckResult(name, oracle, int(got.size), None, None, False, "valid mask mismatch"))
            return
        g = got[got_valid].astype(np.float64, copy=False)
        e = exp[exp_valid].astype(np.float64, copy=False)
    else:
        g = got.astype(np.float64, copy=False)
        e = exp.astype(np.float64, copy=False)
    if g.shape != e.shape:
        results.append(CheckResult(name, oracle, int(g.size), None, None, False, f"shape {g.shape} != {e.shape}"))
        return
    nan_g = np.isnan(g)
    nan_e = np.isnan(e)
    if not np.array_equal(nan_g, nan_e):
        results.append(CheckResult(name, oracle, int(g.size), None, None, False, "NaN mask mismatch"))
        return
    fin = ~nan_e
    gf, ef = g[fin], e[fin]
    if gf.size == 0:
        results.append(CheckResult(name, oracle, int(g.size), 0.0, 0, True))
        return
    abs_diff = np.abs(gf - ef)
    max_abs = float(abs_diff.max())
    max_ulp = ulp_distance_f64(gf, ef)
    ok = bool(np.allclose(gf, ef, rtol=rtol, atol=atol))
    detail = "" if ok else f"max_abs={max_abs:.3e} > tol(rtol={rtol}, atol={atol})"
    results.append(CheckResult(name, oracle, int(g.size), max_abs, max_ulp, ok, detail))


def compare_match(
    results: list[CheckResult],
    name: str,
    oracle: str,
    got: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    exp: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    g_off, g_idx, g_dr, g_val = got
    e_off, e_idx, e_dr, e_val = exp
    if not np.array_equal(g_off, e_off):
        results.append(CheckResult(name, oracle, int(g_idx.size), None, None, False, "offsets mismatch"))
        return
    if not np.array_equal(g_val, e_val):
        results.append(CheckResult(name, oracle, int(g_idx.size), None, None, False, "valid mask mismatch"))
        return
    if not np.array_equal(g_idx[g_val], e_idx[e_val]):
        results.append(CheckResult(name, oracle, int(g_idx.size), None, None, False, "match index mismatch"))
        return
    compare_float(
        results,
        name,
        oracle,
        g_dr,
        e_dr,
        rtol=rtol,
        atol=atol,
        got_valid=g_val,
        exp_valid=e_val,
    )


def load_uhi_json_hist(obj: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extracts dense flow=True storage arrays from a UHI JSON histogram object (dense or sparse)."""
    st = obj["storage"]
    stype = st["type"]
    shape = []
    for ax in obj["axes"]:
        t = ax["type"]
        if t == "regular":
            shape.append(ax["bins"] + int(ax["underflow"]) + int(ax["overflow"]))
        elif t == "variable":
            shape.append(len(ax["edges"]) - 1 + int(ax["underflow"]) + int(ax["overflow"]))
        elif t in ("category_str", "category_int"):
            shape.append(len(ax["categories"]) + int(ax["flow"]))
        elif t == "boolean":
            shape.append(2)
        else:
            raise ValueError(f"unknown axis type {t}")
    keys = {
        "int": ["values"],
        "double": ["values"],
        "weighted": ["values", "variances"],
        "mean": ["counts", "values", "variances"],
        "weighted_mean": ["sum_of_weights", "sum_of_weights_squared", "values", "variances"],
    }[stype]

    if "index" in st:
        # Sparse UHI storage -> densify into row-major array of `shape`.
        idx = np.asarray(st["index"], dtype=np.int64)
        out: dict[str, np.ndarray] = {}
        for k in keys:
            fill = np.nan if (stype == "weighted_mean" and k == "variances") else 0.0
            arr = np.full(shape, fill, dtype=np.float64)
            if idx.size > 0:
                vals = np.asarray(st[k], dtype=np.float64)
                arr[tuple(idx[d] for d in range(len(shape)))] = vals
            out[k] = arr
        return out

    return {k: np.asarray(st[k], dtype=np.float64) for k in keys}


def load_uhi_zip_hist(zf: zipfile.ZipFile, name: str) -> dict[str, np.ndarray]:
    """Reads a histogram from a UHI zip archive (stored or Deflated, dense or sparse)."""
    obj = json.loads(zf.read(f"{name}.json").decode("utf-8"))
    for ax in obj["axes"]:
        if "edges" in ax and isinstance(ax["edges"], str):
            ax["edges"] = np.load(io.BytesIO(zf.read(ax["edges"])))
    st = obj["storage"]
    # Resolve `.npy` references back into arrays.
    for key, val in list(st.items()):
        if key != "type" and isinstance(val, str):
            st[key] = np.load(io.BytesIO(zf.read(val)))
    return load_uhi_json_hist(obj)


def compare_against_python_oracles(
    root_path: pathlib.Path,
    rust_dir: pathlib.Path,
    max_events: int | None,
    check_python_bindings: bool,
) -> int:
    vector.register_awkward()
    dump = RustDump(rust_dir)
    rf, keys, n_ev, load = read_uproot_events(root_path, max_events)
    assert dump.manifest["entries"] == n_ev, f"entry count mismatch: Rust={dump.manifest['entries']} vs uproot={n_ev}"

    # Read core NanoAOD columns via uproot.
    run = np.asarray(load("run"), dtype=np.uint32)
    lumi = np.asarray(load("luminosityBlock"), dtype=np.uint32)
    met_pt = np.asarray(load("MET_pt"), dtype=np.float32)
    met_phi = np.asarray(load("MET_phi"), dtype=np.float32)
    gen_w = np.asarray(load("genWeight"), dtype=np.float64) if "genWeight" in keys else np.ones(n_ev, dtype=np.float64)

    jet_pt = load("Jet_pt")
    jet_eta = load("Jet_eta")
    jet_phi = load("Jet_phi")
    jet_mass = load("Jet_mass")

    mu_pt = load("Muon_pt")
    mu_eta = load("Muon_eta")
    mu_phi = load("Muon_phi")
    mu_mass = load("Muon_mass")
    mu_charge = load("Muon_charge")

    # Promote to float64 to match hep-columns' lossless register widening of f32 branches.
    jet_pt64 = ak.values_astype(jet_pt, np.float64)
    jet_eta64 = ak.values_astype(jet_eta, np.float64)
    jet_phi64 = ak.values_astype(jet_phi, np.float64)
    jet_mass64 = ak.values_astype(jet_mass, np.float64)

    mu_pt64 = ak.values_astype(mu_pt, np.float64)
    mu_eta64 = ak.values_astype(mu_eta, np.float64)
    mu_phi64 = ak.values_astype(mu_phi, np.float64)
    mu_mass64 = ak.values_astype(mu_mass, np.float64)
    met_pt64 = met_pt.astype(np.float64)
    met_phi64 = met_phi.astype(np.float64)

    jet_p4 = vector.zip({"pt": jet_pt64, "eta": jet_eta64, "phi": jet_phi64, "mass": jet_mass64})
    mu_p4 = vector.zip({"pt": mu_pt64, "eta": mu_eta64, "phi": mu_phi64, "mass": mu_mass64})

    results: list[CheckResult] = []

    # --- 1. Layout & ROOT decode ---
    compare_float(
        results,
        "root.jet_pt_raw",
        "uproot+awkward",
        dump.jagged("jet_pt_raw")[1],
        ak_to_offsets_values(jet_pt64, np.float64)[1],
        rtol=0.0,
        atol=0.0,
        got_off=dump.jagged("jet_pt_raw")[0],
        exp_off=ak_to_offsets_values(jet_pt64, np.float64)[0],
    )
    compare_exact(results, "lib.jet_counts", "awkward.num", dump.flat("jet_counts"), np.asarray(ak.num(jet_pt), dtype=np.uint64))
    compare_exact(results, "lib.muon_counts", "awkward.num", dump.flat("muon_counts"), np.asarray(ak.num(mu_pt), dtype=np.uint64))
    tail_off, tail_val = ak_to_offsets_values(jet_pt64[n_ev // 2 :], np.float64)
    compare_float(
        results,
        "lib.jet_pt_tail_slice",
        "awkward slice",
        dump.jagged("jet_pt_tail_slice")[1],
        tail_val,
        rtol=0.0,
        atol=0.0,
        got_off=dump.jagged("jet_pt_tail_slice")[0],
        exp_off=tail_off,
    )

    # --- 2. Angles ---
    dphi_met = ((jet_phi64 - met_phi64 + math.pi) % (2.0 * math.pi)) - math.pi
    compare_float(
        results,
        "angles.jet_dphi_met",
        "coffea/numpy",
        dump.jagged("jet_dphi_met")[1],
        ak_to_offsets_values(dphi_met, np.float64)[1],
        got_off=dump.jagged("jet_dphi_met")[0],
        exp_off=ak_to_offsets_values(dphi_met, np.float64)[0],
    )
    dr_met = np.hypot(jet_eta64, dphi_met)
    compare_float(
        results,
        "angles.jet_dr_met",
        "vector/numpy",
        dump.jagged("jet_dr_met")[1],
        ak_to_offsets_values(dr_met, np.float64)[1],
        got_off=dump.jagged("jet_dr_met")[0],
        exp_off=ak_to_offsets_values(dr_met, np.float64)[0],
    )
    jp_a, jp_b = ak.unzip(ak.combinations(jet_p4, 2))
    jp_dphi = ((jp_a.phi - jp_b.phi + math.pi) % (2.0 * math.pi)) - math.pi
    jp_dr2 = (jp_a.eta - jp_b.eta) ** 2 + jp_dphi**2
    jp_dr = np.sqrt(jp_dr2)
    jp_dy_phi = np.hypot(jp_a.rapidity - jp_b.rapidity, jp_dphi)
    for key, arr, oracle in [
        ("jet_pair_dphi", jp_dphi, "vector/coffea"),
        ("jet_pair_dr", jp_dr, "vector.deltaR"),
        ("jet_pair_dr2", jp_dr2, "vector.deltaR2"),
        ("jet_pair_dy_phi", jp_dy_phi, "vector.rapidity"),
    ]:
        e_off, e_val = ak_to_offsets_values(arr, np.float64)
        g_off, g_val = dump.jagged(key)
        compare_float(results, f"angles.{key}", oracle, g_val, e_val, got_off=g_off, exp_off=e_off)

    # --- 3. Four-momenta & kinematics ---
    sum_px = np.asarray(ak.sum(jet_p4.px, axis=1), dtype=np.float64)
    sum_py = np.asarray(ak.sum(jet_p4.py, axis=1), dtype=np.float64)
    sum_pz = np.asarray(ak.sum(jet_p4.pz, axis=1), dtype=np.float64)
    sum_e = np.asarray(ak.sum(jet_p4.E, axis=1), dtype=np.float64)
    sum_v = vector.array({"px": sum_px, "py": sum_py, "pz": sum_pz, "E": sum_e})
    for key, exp, tol in [
        ("jet_sum_px", sum_px, 1e-11),
        ("jet_sum_py", sum_py, 1e-11),
        ("jet_sum_pz", sum_pz, 1e-11),
        ("jet_sum_e", sum_e, 1e-11),
        ("jet_sum_pt", np.asarray(sum_v.pt, dtype=np.float64), 1e-11),
        ("jet_sum_mass", np.asarray(sum_v.mass, dtype=np.float64), 1e-9),
    ]:
        compare_float(results, f"vectors.{key}", "vector 4-sum", dump.flat(key), exp, rtol=tol, atol=tol)

    ht_ref = np.asarray(ak.sum(jet_pt64, axis=1), dtype=np.float64)
    mht_px = -sum_px
    mht_py = -sum_py
    mht_pt_ref = np.hypot(mht_px, mht_py)
    mht_phi_ref = np.where((mht_px == 0.0) & (mht_py == 0.0), 0.0, np.arctan2(mht_py, mht_px))
    compare_float(results, "vectors.event_ht", "awkward.sum", dump.flat("event_ht"), ht_ref)
    compare_float(results, "vectors.event_mht_pt", "vector MHT", dump.flat("event_mht_pt"), mht_pt_ref, rtol=1e-11, atol=1e-11)
    compare_float(results, "vectors.event_mht_phi", "vector MHT", dump.flat("event_mht_phi"), mht_phi_ref, rtol=1e-11, atol=1e-11)

    pair_m_ref = (jp_a + jp_b).mass
    e_off, e_val = ak_to_offsets_values(pair_m_ref, np.float64)
    g_off, g_val = dump.jagged("jet_pair_masses")
    compare_float(results, "vectors.jet_pair_masses", "awkward+vector", g_val, e_val, rtol=1e-10, atol=1e-9, got_off=g_off, exp_off=e_off)

    t_a, t_b, t_c = ak.unzip(ak.combinations(jet_p4[:, :6], 3))
    trip_m_ref = (t_a + t_b + t_c).mass
    e_off, e_val = ak_to_offsets_values(trip_m_ref, np.float64)
    g_off, g_val = dump.jagged("jet_triplet_masses")
    compare_float(results, "vectors.jet_triplet_masses", "awkward+vector", g_val, e_val, rtol=1e-10, atol=1e-9, got_off=g_off, exp_off=e_off)

    c_j, c_m = ak.unzip(ak.cartesian([jet_p4, mu_p4]))
    cross_m_ref = (c_j + c_m).mass
    e_off, e_val = ak_to_offsets_values(cross_m_ref, np.float64)
    g_off, g_val = dump.jagged("jet_muon_cross_masses")
    compare_float(results, "vectors.jet_muon_cross_masses", "awkward+vector", g_val, e_val, rtol=1e-10, atol=1e-9, got_off=g_off, exp_off=e_off)

    # Leading muon M_T(W)
    lmu_pt = ak.firsts(mu_pt64)
    lmu_phi = ak.firsts(mu_phi64)
    lmu_valid = np.asarray(~ak.is_none(lmu_pt), dtype=np.bool_)
    lmu_pt_f = np.asarray(ak.fill_none(lmu_pt, 0.0), dtype=np.float64)
    lmu_phi_f = np.asarray(ak.fill_none(lmu_phi, 0.0), dtype=np.float64)
    dphi_w = ((lmu_phi_f - met_phi64 + math.pi) % (2.0 * math.pi)) - math.pi
    mt_w_ref = np.sqrt(np.maximum(0.0, 2.0 * lmu_pt_f * met_pt64 * (1.0 - np.cos(dphi_w))))
    g_v, g_m = dump.flat_opt("leading_muon_mt_w")
    compare_float(results, "vectors.leading_muon_mt_w", "numpy/coffea M_T", g_v, mt_w_ref, rtol=1e-11, atol=1e-11, got_valid=g_m, exp_valid=lmu_valid)

    # Leading jet boosted to dijet CM frame (`vector.boostCM_of`)
    has_2j = np.asarray(ak.num(jet_p4) >= 2, dtype=np.bool_)
    j0 = vector.array({
        "pt": np.asarray(ak.fill_none(ak.pad_none(jet_pt64, 2)[:, 0], 1.0), dtype=np.float64)[has_2j],
        "eta": np.asarray(ak.fill_none(ak.pad_none(jet_eta64, 2)[:, 0], 0.0), dtype=np.float64)[has_2j],
        "phi": np.asarray(ak.fill_none(ak.pad_none(jet_phi64, 2)[:, 0], 0.0), dtype=np.float64)[has_2j],
        "mass": np.asarray(ak.fill_none(ak.pad_none(jet_mass64, 2)[:, 0], 0.0), dtype=np.float64)[has_2j],
    })
    j1 = vector.array({
        "pt": np.asarray(ak.fill_none(ak.pad_none(jet_pt64, 2)[:, 1], 1.0), dtype=np.float64)[has_2j],
        "eta": np.asarray(ak.fill_none(ak.pad_none(jet_eta64, 2)[:, 1], 0.0), dtype=np.float64)[has_2j],
        "phi": np.asarray(ak.fill_none(ak.pad_none(jet_phi64, 2)[:, 1], 0.0), dtype=np.float64)[has_2j],
        "mass": np.asarray(ak.fill_none(ak.pad_none(jet_mass64, 2)[:, 1], 0.0), dtype=np.float64)[has_2j],
    })
    boosted = j0.boostCM_of(j0 + j1)
    for key, attr in [
        ("lead_jet_boost_cm_pt", "pt"),
        ("lead_jet_boost_cm_eta", "eta"),
        ("lead_jet_boost_cm_phi", "phi"),
        ("lead_jet_boost_cm_mass", "mass"),
        ("lead_jet_boost_cm_e", "E"),
    ]:
        exp_full = np.zeros(n_ev, dtype=np.float64)
        exp_full[has_2j] = np.asarray(getattr(boosted, attr), dtype=np.float64)
        g_v, g_m = dump.flat_opt(key)
        compare_float(results, f"vectors.{key}", "vector.boostCM_of", g_v, exp_full, rtol=1e-10, atol=1e-10, got_valid=g_m, exp_valid=has_2j)

    # --- 4. Lists, filtering, sorting, gathering, combinatorics & GenPart ---
    ord_ref = ak.argsort(jet_pt64, axis=1, ascending=False, stable=True)
    e_off, e_val = ak_to_offsets_values(ord_ref, np.uint64)
    g_off, g_val = dump.jagged("jet_argsort_desc")
    compare_exact(results, "lists.jet_argsort_desc", "awkward.argsort", g_val, e_val, g_off, e_off)

    srt_ref = ak.sort(jet_pt64, axis=1, ascending=False)
    e_off, e_val = ak_to_offsets_values(srt_ref, np.float64)
    g_off, g_val = dump.jagged("jet_pt_sorted_desc")
    compare_float(results, "lists.jet_pt_sorted_desc", "awkward.sort", g_val, e_val, rtol=0.0, atol=0.0, got_off=g_off, exp_off=e_off)

    ev_v, ev_m = ak_flat_opt(ak.firsts(jet_pt64), np.float64)
    g_v, g_m = dump.flat_opt("jet_first_pt")
    compare_float(results, "lists.jet_first_pt", "awkward.firsts", g_v, ev_v, rtol=0.0, atol=0.0, got_valid=g_m, exp_valid=ev_m)

    ev_v, ev_m = ak_flat_opt(ak.pad_none(jet_pt64, 2)[:, 1], np.float64)
    g_v, g_m = dump.flat_opt("jet_second_pt")
    compare_float(results, "lists.jet_second_pt", "awkward.pad_none", g_v, ev_v, rtol=0.0, atol=0.0, got_valid=g_m, exp_valid=ev_m)

    e_off, e_val, e_msk = ak_to_offsets_opt_values(ak.pad_none(jet_pt64, 3, clip=False), np.float64)
    g_off, g_val, g_msk = dump.jagged_opt("jet_pad3_pt")
    compare_float(results, "lists.jet_pad3_pt", "awkward.pad_none", g_val, e_val, rtol=0.0, atol=0.0, got_off=g_off, exp_off=e_off, got_valid=g_msk, exp_valid=e_msk)

    clip_ref = np.clip(ak_to_offsets_values(jet_pt64, np.float64)[1], 25.0, 150.0)
    g_off, g_val = dump.jagged("jet_clip_pt")
    compare_float(results, "lists.jet_clip_pt", "numpy.clip", g_val, clip_ref, rtol=0.0, atol=0.0, got_off=g_off, exp_off=ak_to_offsets_values(jet_pt64, np.float64)[0])

    if "Jet_jetId" in keys:
        jet_id = load("Jet_jetId")
        jet_tight_ak = (ak.values_astype(jet_id, np.int64) & 2) != 0
        e_off, e_val = ak_to_offsets_values(jet_tight_ak, np.bool_)
        g_off, g_val = dump.jagged("jet_tight_id")
        compare_exact(results, "bits.jet_tight_id", "numpy bitwise", g_val, e_val, g_off, e_off)
    else:
        jet_tight_ak = ak.ones_like(jet_pt, dtype=np.bool_)

    good_jet_mask_ak = (jet_pt > 30.0) & (abs(jet_eta) < 2.4) & jet_tight_ak
    good_jet_pt_ak = jet_pt64[good_jet_mask_ak]
    e_off, e_val = ak_to_offsets_values(good_jet_pt_ak, np.float64)
    g_off, g_val = dump.jagged("good_jet_pt")
    compare_float(results, "lists.good_jet_pt", "awkward filter", g_val, e_val, rtol=0.0, atol=0.0, got_off=g_off, exp_off=e_off)

    if "Muon_jetIdx" in keys and "Jet_btagDeepFlavB" in keys:
        mu_jidx = load("Muon_jetIdx")
        jet_btag = ak.values_astype(load("Jet_btagDeepFlavB"), np.float64)
        valid_idx = ak.mask(mu_jidx, (mu_jidx >= 0) & (mu_jidx < ak.num(jet_btag)))
        gathered = ak.fill_none(jet_btag[valid_idx], -1.0)
        e_off, e_val = ak_to_offsets_values(gathered, np.float64)
        g_off, g_val = dump.jagged("muon_matched_jet_btag")
        compare_float(results, "lists.muon_matched_jet_btag", "awkward gather", g_val, e_val, rtol=0.0, atol=0.0, got_off=g_off, exp_off=e_off)

    el_pt = load("Electron_pt") if "Electron_pt" in keys else None
    if el_pt is not None:
        joined_ak = ak.concatenate([mu_pt64, ak.values_astype(el_pt, np.float64)], axis=1)
        e_off, e_val = ak_to_offsets_values(joined_ak, np.float64)
        g_off, g_val = dump.jagged("lep_joined_pt")
        compare_float(results, "lists.lep_joined_pt", "awkward.concatenate", g_val, e_val, rtol=0.0, atol=0.0, got_off=g_off, exp_off=e_off)

    if "Electron_vidNestedWPBitmap" in keys:
        el_vid = ak.values_astype(load("Electron_vidNestedWPBitmap"), np.int64)
        med_noiso = ak.ones_like(el_vid, dtype=np.bool_)
        for cut in range(10):
            if cut == 7:
                continue
            med_noiso = med_noiso & (((el_vid >> (cut * 3)) & 0x7) >= 3)
        e_off, e_val = ak_to_offsets_values(med_noiso, np.bool_)
        g_off, g_val = dump.jagged("ele_vid_med_noiso")
        compare_exact(results, "bits.ele_vid_med_noiso", "numpy bitfield", g_val, e_val, g_off, e_off)

    mp_a, mp_b = ak.unzip(ak.combinations(mu_p4, 2))
    mq_a, mq_b = ak.unzip(ak.combinations(ak.values_astype(mu_charge, np.int64), 2))
    ossf_mask = (mq_a * mq_b) < 0
    ossf_m_ak = (mp_a + mp_b).mass[ossf_mask]
    e_off, e_val = ak_to_offsets_values(ossf_m_ak, np.float64)
    g_off, g_val = dump.jagged("ossf_dimuon_masses")
    compare_float(results, "lists.ossf_dimuon_masses", "awkward+vector OSSF", g_val, e_val, rtol=1e-10, atol=1e-9, got_off=g_off, exp_off=e_off)

    z_idx_ak = ak.argmin(abs(ossf_m_ak - M_Z), axis=1, keepdims=True)
    best_z_ak = ak.firsts(ossf_m_ak[z_idx_ak])
    ev_v, ev_m = ak_flat_opt(best_z_ak, np.float64)
    g_v, g_m = dump.flat_opt("best_z_dimuon_mass")
    compare_float(results, "lists.best_z_dimuon_mass", "awkward argmin+take", g_v, ev_v, rtol=1e-10, atol=1e-9, got_valid=g_m, exp_valid=ev_m)

    n_top6 = np.minimum(np.asarray(ak.num(jet_pt), dtype=np.uint64), 6)
    quad_ref = np.array([3 * math.comb(int(k), 4) for k in n_top6], dtype=np.uint64)
    compare_exact(results, "lists.disjoint_4jet_count", "combinatorics 3*C(n,4)", dump.flat("disjoint_4jet_count"), quad_ref)

    if "GenPart_genPartIdxMother" in keys and "GenPart_pdgId" in keys:
        gp_mom = load("GenPart_genPartIdxMother")
        gp_pdg = load("GenPart_pdgId")
        e_off, e_val, e_msk = ref_distinct_parent(gp_mom, gp_pdg)
        g_off, g_val, g_msk = dump.jagged_opt("genpart_distinct_parent")
        compare_exact(results, "lists.genpart_distinct_parent", "coffea GenPart walk", g_val, e_val, g_off, e_off, g_msk, e_msk)

        e_off, e_val = ref_has_ancestor(gp_mom, gp_pdg, 6)
        g_off, g_val = dump.jagged("genpart_has_top_ancestor")
        compare_exact(results, "lists.genpart_has_top_ancestor", "coffea GenPart walk", g_val, e_val, g_off, e_off)

        e_off, e_val = ref_children_counts(gp_mom)
        g_off, g_val = dump.jagged("genpart_n_children")
        compare_exact(results, "lists.genpart_n_children", "coffea GenPart children", g_val, e_val, g_off, e_off)

    if "GenPart_statusFlags" in keys:
        gp_sf = ak.values_astype(load("GenPart_statusFlags"), np.int64)
        mask_bits = (1 << 8) | (1 << 13)
        hp_last_ak = (gp_sf & mask_bits) == mask_bits
        e_off, e_val = ak_to_offsets_values(hp_last_ak, np.bool_)
        g_off, g_val = dump.jagged("gen_hp_last")
        compare_exact(results, "bits.gen_hp_last", "numpy bitwise", g_val, e_val, g_off, e_off)

        sf_off, sf_vals = ak_to_offsets_values(gp_sf, np.int64)
        pops_ref = np.array([int(int(v) & 0xFFFF_FFFF).bit_count() for v in sf_vals], dtype=np.uint64)
        g_off, g_val = dump.jagged("gen_status_popcount")
        compare_exact(results, "bits.gen_status_popcount", "python int.bit_count", g_val, pops_ref, g_off, sf_off)

    # --- 5. Per-event reductions & scans ---
    compare_float(results, "reduce.red_sum_pt", "awkward.sum", dump.flat("red_sum_pt"), np.asarray(ak.sum(jet_pt64, axis=1), dtype=np.float64))
    for key, ak_arr, oracle in [
        ("red_mean_pt", ak.mean(jet_pt64, axis=1, mask_identity=True), "awkward.mean"),
        ("red_var_ddof0_pt", ak.var(jet_pt64, axis=1, mask_identity=True), "awkward.var(ddof=0)"),
        ("red_min_pt", ak.min(jet_pt64, axis=1), "awkward.min"),
        ("red_max_pt", ak.max(jet_pt64, axis=1), "awkward.max"),
        ("red_ptp_pt", ak.ptp(jet_pt64, axis=1), "awkward.ptp"),
    ]:
        ev_v, ev_m = ak_flat_opt(ak_arr, np.float64)
        g_v, g_m = dump.flat_opt(key)
        compare_float(results, f"reduce.{key}", oracle, g_v, ev_v, rtol=1e-11, atol=1e-11, got_valid=g_m, exp_valid=ev_m)

    # ddof=1 std: None when event count <= 1 (matching hep-columns / numpy ddof=1).
    std1_v = np.zeros(n_ev, dtype=np.float64)
    std1_m = np.zeros(n_ev, dtype=np.bool_)
    j_off, j_flat = ak_to_offsets_values(jet_pt64, np.float64)
    for ev in range(n_ev):
        seg = j_flat[int(j_off[ev]) : int(j_off[ev + 1])]
        if len(seg) > 1:
            std1_v[ev] = float(np.std(seg, ddof=1))
            std1_m[ev] = True
    g_v, g_m = dump.flat_opt("red_std_ddof1_pt")
    compare_float(results, "reduce.red_std_ddof1_pt", "numpy.std(ddof=1)", g_v, std1_v, rtol=1e-11, atol=1e-11, got_valid=g_m, exp_valid=std1_m)

    for key, ak_arr, oracle in [
        ("red_argmin_pt", ak.argmin(jet_pt64, axis=1), "awkward.argmin"),
        ("red_argmax_pt", ak.argmax(jet_pt64, axis=1), "awkward.argmax"),
    ]:
        ev_v, ev_m = ak_flat_opt(ak_arr, np.uint64)
        g_v, g_m = dump.flat_opt(key)
        compare_exact(results, f"reduce.{key}", oracle, g_v, ev_v, got_valid=g_m, exp_valid=ev_m)

    compare_exact(results, "reduce.red_any_pt50", "awkward.any", dump.flat("red_any_pt50"), np.asarray(ak.any(jet_pt > 50.0, axis=1), dtype=np.bool_))
    compare_exact(results, "reduce.red_all_pt20", "awkward.all", dump.flat("red_all_pt20"), np.asarray(ak.all(jet_pt > 20.0, axis=1), dtype=np.bool_))
    compare_exact(results, "reduce.red_count_pt30", "awkward.count_nonzero", dump.flat("red_count_pt30"), np.asarray(ak.count_nonzero(jet_pt > 30.0, axis=1), dtype=np.uint64))
    compare_float(results, "reduce.scan_ht_cumsum", "numpy.cumsum", dump.flat("scan_ht_cumsum"), np.cumsum(ht_ref), rtol=1e-11, atol=1e-11)
    compare_float(results, "reduce.scan_ht_diff", "numpy.diff", dump.flat("scan_ht_diff"), np.diff(ht_ref) if n_ev >= 2 else np.empty(0, dtype=np.float64))

    # --- 6. Delta-R matching & overlap removal (Coffea + NumPy) ---
    c_jets = ak.zip(
        {"pt": ak.ones_like(jet_eta64), "eta": jet_eta64, "phi": jet_phi64, "mass": ak.zeros_like(jet_eta64)},
        with_name="PtEtaPhiMLorentzVector",
        behavior=coffea_vec.behavior,
    )
    c_muons = ak.zip(
        {"pt": ak.ones_like(mu_eta64), "eta": mu_eta64, "phi": mu_phi64, "mass": ak.zeros_like(mu_eta64)},
        with_name="PtEtaPhiMLorentzVector",
        behavior=coffea_vec.behavior,
    )
    mtbl = c_jets.metric_table(c_muons)
    clean_ak = ak.all(mtbl > 0.4, axis=2)
    any_near_ak = ak.any(mtbl <= 0.4, axis=2)
    cnt_near_ak = ak.sum(mtbl <= 0.4, axis=2)
    min_dr_ak = ak.min(mtbl, axis=2)

    e_off, e_val = ak_to_offsets_values(clean_ak, np.bool_)
    g_off, g_val = dump.jagged("jet_clean_from_muon")
    compare_exact(results, "tables.jet_clean_from_muon", "coffea metric_table", g_val, e_val, g_off, e_off)

    e_off, e_val = ak_to_offsets_values(any_near_ak, np.bool_)
    g_off, g_val = dump.jagged("jet_any_near_muon")
    compare_exact(results, "tables.jet_any_near_muon", "coffea metric_table", g_val, e_val, g_off, e_off)

    e_off, e_val = ak_to_offsets_values(cnt_near_ak, np.uint64)
    g_off, g_val = dump.jagged("jet_count_near_muon")
    compare_exact(results, "tables.jet_count_near_muon", "coffea metric_table", g_val, e_val, g_off, e_off)

    e_off, e_val, e_msk = ak_to_offsets_opt_values(min_dr_ak, np.float64)
    g_off, g_val, g_msk = dump.jagged_opt("jet_min_dr_muon")
    compare_float(results, "tables.jet_min_dr_muon", "coffea metric_table", g_val, e_val, got_off=g_off, exp_off=e_off, got_valid=g_msk, exp_valid=e_msk)

    # Verify nearest metric directly against coffea.nearest AND verify all ranked/unique variants against reference.
    _, cf_dr_only = c_jets.nearest(c_muons, return_metric=True)
    cf_dr_off, cf_dr_val, cf_dr_msk = ak_to_offsets_opt_values(cf_dr_only, np.float64)
    g_off, g_idx, g_dr, g_val = dump.jagged_match("jet_nearest_muon")
    compare_float(results, "tables.jet_nearest_muon (metric)", "coffea.nearest", g_dr, cf_dr_val, got_off=g_off, exp_off=cf_dr_off, got_valid=g_val, exp_valid=cf_dr_msk)

    compare_match(results, "tables.jet_nearest_muon", "numpy+coffea", dump.jagged_match("jet_nearest_muon"), ref_ranked_match(jet_eta64, jet_phi64, mu_eta64, mu_phi64))
    compare_match(results, "tables.jet_nearest_muon_04", "numpy+coffea", dump.jagged_match("jet_nearest_muon_04"), ref_ranked_match(jet_eta64, jet_phi64, mu_eta64, mu_phi64, max_dr=0.4))
    compare_match(results, "tables.jet_second_nearest_muon", "numpy+awkward", dump.jagged_match("jet_second_nearest_muon"), ref_ranked_match(jet_eta64, jet_phi64, mu_eta64, mu_phi64, rank=1))
    compare_match(results, "tables.jet_farthest_muon", "numpy+awkward", dump.jagged_match("jet_farthest_muon"), ref_ranked_match(jet_eta64, jet_phi64, mu_eta64, mu_phi64, farthest=True))
    compare_match(results, "tables.jet_nearest_self", "numpy+awkward", dump.jagged_match("jet_nearest_self"), ref_ranked_match(jet_eta64, jet_phi64, jet_eta64, jet_phi64, self_match=True))
    compare_match(results, "tables.jet_match_unique_muon_04", "greedy 1-to-1", dump.jagged_match("jet_match_unique_muon_04"), ref_ranked_match(jet_eta64, jet_phi64, mu_eta64, mu_phi64, max_dr=0.4, unique=True))

    # --- 8. Analysis bookkeeping (Coffea LumiMask, PackedSelection, Weights) ---
    run_lumis: dict[int, list[int]] = {}
    for r, l in zip(run.tolist(), lumi.tolist()):
        run_lumis.setdefault(r, []).append(l)
    golden = {}
    for r in sorted(run_lumis):
        ls = sorted(run_lumis[r])
        golden[str(r)] = [[ls[0], ls[len(ls) // 2]]]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(golden, tf)
        golden_path = tf.name
    try:
        cf_lumi = CoffeaLumiMask(golden_path)
        pass_lumi_ref = np.asarray(cf_lumi(run, lumi), dtype=np.bool_)
    finally:
        os.unlink(golden_path)
    compare_exact(results, "analysis.lumi_mask", "coffea.LumiMask", dump.flat("lumi_mask"), pass_lumi_ref)

    hlt = np.asarray(load("HLT_IsoMu24"), dtype=np.bool_) if "HLT_IsoMu24" in keys else np.ones(n_ev, dtype=np.bool_)
    n_mu_np = np.asarray(ak.num(mu_pt), dtype=np.int64)
    n_good_jet_np = np.asarray(ak.num(good_jet_pt_ak), dtype=np.int64)
    cf_sel = CoffeaSelection()
    cf_sel.add("lumi", pass_lumi_ref)
    cf_sel.add("hlt", hlt)
    cf_sel.add("ge1_mu", n_mu_np >= 1)
    cf_sel.add("ge2_good_jet", n_good_jet_np >= 2)
    cf_sel.add("ht_gt_100", ht_ref > 100.0)
    cut_names = ["lumi", "hlt", "ge1_mu", "ge2_good_jet", "ht_gt_100"]

    # Sequential cutflow (unweighted & weighted) vs coffea.PackedSelection.all(...)
    cf_counts = [n_ev]
    cf_wsums = [float(gen_w.sum())]
    cf_w2sums = [float((gen_w**2).sum())]
    for k in range(1, len(cut_names) + 1):
        m = np.asarray(cf_sel.all(*cut_names[:k]), dtype=np.bool_)
        cf_counts.append(int(m.sum()))
        cf_wsums.append(float(gen_w[m].sum()))
        cf_w2sums.append(float((gen_w[m] ** 2).sum()))
    rust_cf_unw = dump.cutflow("cutflow_unweighted")
    rust_cf_w = dump.cutflow("cutflow_weighted")
    compare_exact(
        results,
        "analysis.cutflow_counts",
        "coffea.PackedSelection",
        np.array([s["count"] for s in rust_cf_unw], dtype=np.int64),
        np.array(cf_counts, dtype=np.int64),
    )
    compare_float(
        results,
        "analysis.cutflow_sum_weights",
        "coffea.PackedSelection",
        np.array([s["sum_weights"] for s in rust_cf_w], dtype=np.float64),
        np.array(cf_wsums, dtype=np.float64),
        rtol=1e-11,
        atol=1e-11,
    )
    compare_float(
        results,
        "analysis.cutflow_sum_weights_sq",
        "coffea.PackedSelection",
        np.array([s["sum_weights_sq"] for s in rust_cf_w], dtype=np.float64),
        np.array(cf_w2sums, dtype=np.float64),
        rtol=1e-11,
        atol=1e-11,
    )

    # N-1 table vs coffea.PackedSelection (one entry per dropped cut)
    n1_counts = []
    n1_wsums = []
    for drop_idx in range(len(cut_names)):
        keep = [c for j, c in enumerate(cut_names) if j != drop_idx]
        m = np.asarray(cf_sel.all(*keep), dtype=np.bool_)
        n1_counts.append(int(m.sum()))
        n1_wsums.append(float(gen_w[m].sum()))
    rust_n1 = dump.cutflow("n_minus_one_weighted")
    compare_exact(
        results,
        "analysis.n_minus_one_counts",
        "coffea.PackedSelection",
        np.array([s["count"] for s in rust_n1], dtype=np.int64),
        np.array(n1_counts, dtype=np.int64),
    )
    compare_float(
        results,
        "analysis.n_minus_one_weights",
        "coffea.PackedSelection",
        np.array([s["sum_weights"] for s in rust_n1], dtype=np.float64),
        np.array(n1_wsums, dtype=np.float64),
        rtol=1e-11,
        atol=1e-11,
    )

    # Weights vs coffea.analysis_tools.Weights
    idx_ev = np.arange(n_ev, dtype=np.int64)
    pu_nom = np.where(idx_ev % 11 == 0, 0.0, 0.85 + 0.03 * (idx_ev % 10))
    pu_up = 0.95 + 0.03 * (idx_ev % 10)
    pu_down = 0.75 + 0.02 * (idx_ev % 10)
    jes_up = 1.0 + 0.01 * ((idx_ev % 5) + 1.0)
    jes_down = 1.0 - 0.01 * ((idx_ev % 5) + 1.0)

    cf_w = CoffeaWeights(n_ev, storeIndividual=True)
    cf_w.add("gen", gen_w.copy())
    cf_w.add("pu", pu_nom.copy(), pu_up.copy(), pu_down.copy())
    cf_w.add("jes", np.ones(n_ev, dtype=np.float64), jes_up.copy(), jes_down.copy(), shift=False)
    # Note: for zero nominal PU factors (`i % 11 == 0`), hep-columns cleanly substitutes
    # `pu_up`/`pu_down` without Coffea's `0/0` loss; verify exact Coffea parity on all
    # non-zero nominal events AND exact substitution (`gen * puUp/Down`) on all events.
    nonzero_pu = pu_nom != 0.0
    for key, exp in [
        ("weights_nominal", cf_w.weight()),
        ("weights_jes_up", cf_w.weight("jesUp")),
        ("weights_jes_down", cf_w.weight("jesDown")),
        ("weights_partial_no_pu", cf_w.partial_weight(exclude=["pu"])),
    ]:
        compare_float(results, f"analysis.{key}", "coffea.Weights", dump.flat(key), np.asarray(exp, dtype=np.float64))
    for key, cf_var, exact_exp in [
        ("weights_pu_up", cf_w.weight("puUp"), gen_w * pu_up),
        ("weights_pu_down", cf_w.weight("puDown"), gen_w * pu_down),
    ]:
        got_w = dump.flat(key)
        compare_float(
            results,
            f"analysis.{key} (nonzero nom)",
            "coffea.Weights",
            got_w[nonzero_pu],
            np.asarray(cf_var, dtype=np.float64)[nonzero_pu],
        )
        compare_float(
            results,
            f"analysis.{key} (all, 0-safe)",
            "exact gen*pu_var",
            got_w,
            exact_exp,
        )

    # --- 9. Binning & UHI histograms / profiles (NumPy + boost-histogram) ---
    ss_edges = np.array([0.0, 20.0, 40.0, 80.0, 150.0, 300.0], dtype=np.float64)
    jet_pt_flat = ak_to_offsets_values(jet_pt64, np.float64)[1]
    compare_exact(results, "hist.searchsorted_left", "numpy.searchsorted", dump.flat("jet_pt_searchsorted_left"), np.searchsorted(ss_edges, jet_pt_flat, side="left").astype(np.uint64))
    compare_exact(results, "hist.searchsorted_right", "numpy.searchsorted", dump.flat("jet_pt_searchsorted_right"), np.searchsorted(ss_edges, jet_pt_flat, side="right").astype(np.uint64))

    # Build all 10 reference histograms/profiles with boost-histogram and compare against
    # Rust's dense JSON, sparse JSON, AND Deflated sparse ZIP!
    jet_abs_eta_flat = np.abs(ak_to_offsets_values(jet_eta64, np.float64)[1])
    jet_mass_flat = ak_to_offsets_values(jet_mass64, np.float64)[1]
    jet_w_flat = np.repeat(gen_w, np.asarray(ak.num(jet_pt), dtype=np.int64))
    mu_q_flat = ak_to_offsets_values(ak.values_astype(mu_charge, np.int64), np.int64)[1]
    mu_w_flat = np.repeat(gen_w, np.asarray(ak.num(mu_pt), dtype=np.int64))
    n_el_np = np.asarray(ak.num(el_pt), dtype=np.int64) if el_pt is not None else np.zeros(n_ev, dtype=np.int64)
    channels = [
        "mumu" if n_mu_np[i] >= 2 else ("ee" if n_el_np[i] >= 2 else ("emu" if (n_mu_np[i] >= 1 and n_el_np[i] >= 1) else "other"))
        for i in range(n_ev)
    ]

    bh_ht = bh.Histogram(bh.axis.Regular(20, 0.0, 1000.0), storage=bh.storage.Weight())
    bh_ht.fill(ht_ref, weight=gen_w)

    bh_2d = bh.Histogram(
        bh.axis.Regular(10, 0.0, 250.0),
        bh.axis.Variable([0.0, 0.8, 1.6, 2.4], underflow=False),
        storage=bh.storage.Weight(),
    )
    bh_2d.fill(jet_pt_flat, jet_abs_eta_flat, weight=jet_w_flat)

    bh_muq = bh.Histogram(bh.axis.IntCategory([-1, 1]), storage=bh.storage.Weight())
    bh_muq.fill(mu_q_flat, weight=mu_w_flat)

    bh_chan = bh.Histogram(bh.axis.StrCategory(["ee", "mumu", "emu"]), storage=bh.storage.Weight())
    bh_chan.fill(channels, weight=gen_w)

    bh_lumi = bh.Histogram(bh.axis.Boolean(), storage=bh.storage.Weight())
    bh_lumi.fill(pass_lumi_ref, weight=gen_w)

    bh_mean = bh.Histogram(bh.axis.Regular(10, 0.0, 250.0), storage=bh.storage.Mean())
    bh_mean.fill(jet_pt_flat, sample=jet_mass_flat)

    bh_wmean = bh.Histogram(bh.axis.Regular(10, 0.0, 250.0), storage=bh.storage.WeightedMean())
    bh_wmean.fill(jet_pt_flat, sample=jet_mass_flat, weight=jet_w_flat)

    bh_wmean_2d = bh.Histogram(
        bh.axis.Regular(5, 0.0, 250.0),
        bh.axis.Variable([0.0, 1.2, 2.4], underflow=False),
        storage=bh.storage.WeightedMean(),
    )
    bh_wmean_2d.fill(jet_pt_flat, jet_abs_eta_flat, sample=jet_mass_flat, weight=jet_w_flat)

    bh_refs: dict[str, bh.Histogram] = {
        "ht_1d": bh_ht,
        "ht_1d_par": bh_ht,
        "jet_pt_eta_2d": bh_2d,
        "jet_pt_eta_2d_par": bh_2d,
        "muon_charge_cat_int": bh_muq,
        "channel_cat_str": bh_chan,
        "lumi_pass_bool": bh_lumi,
        "jet_mass_vs_pt_mean": bh_mean,
        "jet_mass_vs_pt_wmean": bh_wmean,
        "jet_mass_vs_pt_eta_wmean_2d": bh_wmean_2d,
    }

    dense_hists = json.loads((rust_dir / "histograms.json").read_text(encoding="utf-8"))
    sparse_hists = json.loads((rust_dir / "histograms_sparse.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(rust_dir / "histograms.zip", "r") as zf:
        for hname, bh_ref in bh_refs.items():
            ref_st = bh_ref._to_uhi_()["storage"]
            got_dense = load_uhi_json_hist(dense_hists[hname])
            got_sparse = load_uhi_json_hist(sparse_hists[hname])
            got_zip = load_uhi_zip_hist(zf, hname)
            for field in got_dense:
                # Verify dense JSON, sparse JSON, and Deflate+sparse ZIP are bit-identical to each other!
                for enc_name, enc_map in [("sparse_json", got_sparse), ("deflate_zip", got_zip)]:
                    a, b = got_dense[field], enc_map[field]
                    nan_eq = np.array_equal(np.isnan(a), np.isnan(b))
                    fin = ~np.isnan(a)
                    bit_eq = nan_eq and np.array_equal(a[fin].view(np.uint64), b[fin].view(np.uint64))
                    if not bit_eq:
                        results.append(CheckResult(f"hist.{hname}.{field} ({enc_name})", "hep-hist I/O", int(a.size), None, None, False, "encoding round-trip mismatch"))
                exp_arr = np.asarray(ref_st[field], dtype=np.float64)
                got_arr = got_dense[field]
                if ref_st["type"] == "weighted_mean" and field == "variances":
                    # When effective sample size n_eff = W^2 / W2 <= 1 (e.g. NLO negative weights
                    # yielding W^2 == W2 while M2 > 0), hep-columns & hep-hist::Histogram::merge
                    # return NaN (undefined variance), while boost-histogram divides M2 / 0.0 -> +/-inf.
                    w_arr = np.asarray(ref_st["sum_of_weights"], dtype=np.float64)
                    w2_arr = np.asarray(ref_st["sum_of_weights_squared"], dtype=np.float64)
                    undef_neff = (w_arr == 0.0) | ((w_arr * w_arr - w2_arr) <= 0.0)
                    exp_norm = np.where(undef_neff & np.isinf(exp_arr), np.nan, exp_arr)
                    compare_float(
                        results,
                        f"hist.{hname}.{field}",
                        "boost-histogram",
                        got_arr,
                        exp_norm,
                        rtol=1e-11,
                        atol=1e-11,
                    )
                else:
                    compare_float(
                        results,
                        f"hist.{hname}.{field}",
                        "boost-histogram",
                        got_arr,
                        exp_arr,
                        rtol=1e-11,
                        atol=1e-11,
                    )

    # --- 10. Optional: Python `hep_columns` bindings 0-ULP parity with Rust binary ---
    if check_python_bindings:
        import hep_columns as hc

        # Spot-check every major module via Python bindings directly on the uproot Awkward arrays!
        py_ht = np.asarray(hc.ht(jet_pt), dtype=np.float64)
        compare_float(results, "py_binding.ht (0-ULP vs Rust)", "hep_columns(py)", dump.flat("event_ht"), py_ht, rtol=0.0, atol=0.0)

        py_pm = hc.pair_masses(jet_pt, jet_eta, jet_phi, jet_mass)
        e_off, e_val = ak_to_offsets_values(py_pm, np.float64)
        g_off, g_val = dump.jagged("jet_pair_masses")
        compare_float(results, "py_binding.pair_masses (0-ULP vs Rust)", "hep_columns(py)", g_val, e_val, rtol=0.0, atol=0.0, got_off=g_off, exp_off=e_off)

        py_clean = hc.none_within_dr(jet_eta, jet_phi, mu_eta, mu_phi, 0.4)
        e_off, e_val = ak_to_offsets_values(py_clean, np.bool_)
        g_off, g_val = dump.jagged("jet_clean_from_muon")
        compare_exact(results, "py_binding.none_within_dr (vs Rust)", "hep_columns(py)", g_val, e_val, g_off, e_off)

        py_near = hc.nearest(jet_eta, jet_phi, mu_eta, mu_phi)
        e_off, e_idx, e_val = ak_to_offsets_opt_values(py_near.index, np.int64)
        _, e_dr, _ = ak_to_offsets_opt_values(py_near.delta_r, np.float64)
        compare_match(results, "py_binding.nearest (0-ULP vs Rust)", "hep_columns(py)", dump.jagged_match("jet_nearest_muon"), (e_off, e_idx, e_dr, e_val), rtol=0.0, atol=0.0)

        py_sort = hc.sort_desc(jet_pt)
        e_off, e_val = ak_to_offsets_values(ak.values_astype(py_sort, np.float64), np.float64)
        g_off, g_val = dump.jagged("jet_pt_sorted_desc")
        compare_float(results, "py_binding.sort_desc (0-ULP vs Rust)", "hep_columns(py)", g_val, e_val, rtol=0.0, atol=0.0, got_off=g_off, exp_off=e_off)

        py_sw, py_sw2 = hc.fill_weighted_1d_regular(20, 0.0, 1000.0, py_ht, gen_w)
        compare_float(results, "py_binding.fill_weighted_1d (0-ULP vs Rust)", "hep_columns(py)", load_uhi_json_hist(dense_hists["ht_1d"])["values"], py_sw, rtol=0.0, atol=0.0)
        compare_float(results, "py_binding.fill_weighted_1d_var (0-ULP vs Rust)", "hep_columns(py)", load_uhi_json_hist(dense_hists["ht_1d"])["variances"], py_sw2, rtol=0.0, atol=0.0)

    rf.close()

    # Print crisp verification table
    passed = sum(1 for r in results if r.ok)
    failed = len(results) - passed
    print(f"\nCross-tool parity report for {root_path.name} ({dump.manifest['format']}, {n_ev} events):")
    print(f"{'CHECK':<46} {'ORACLE':<22} {'ELEMS':>8} {'MAX_ABS':>11} {'MAX_ULP':>9}  STATUS")
    print("-" * 108)
    for r in results:
        abs_s = "-" if r.max_abs is None else f"{r.max_abs:.2e}"
        ulp_s = "-" if r.max_ulp is None else str(r.max_ulp)
        status = "PASS" if r.ok else f"FAIL ({r.detail})"
        print(f"{r.name:<46} {r.oracle:<22} {r.elements:>8} {abs_s:>11} {ulp_s:>9}  {status}")
    print("-" * 108)
    print(f"Summary: {passed}/{len(results)} checks passed, {failed} failed.")
    return 0 if failed == 0 else 1


def compare_two_rust_dumps(dir_a: pathlib.Path, dir_b: pathlib.Path) -> int:
    da, db = RustDump(dir_a), RustDump(dir_b)
    assert da.manifest["entries"] == db.manifest["entries"], "entries mismatch"
    assert set(da.items.keys()) == set(db.items.keys()), "item key mismatch"
    assert da.buf == db.buf, "arrays.bin differs between TTree and RNTuple dumps!"
    for fname in ("histograms.json", "histograms_sparse.json"):
        assert (dir_a / fname).read_text(encoding="utf-8") == (dir_b / fname).read_text(encoding="utf-8"), f"{fname} differs!"
    print(
        f"TTree vs Format 1.0 RNTuple bit-exact check: PASS "
        f"({len(da.items)} items, {len(da.buf):,} bytes arrays.bin, identical UHI JSON/sparse JSON)"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate deterministic NanoAOD TTree & RNTuple .root fixtures via uproot")
    g.add_argument("out_dir", type=pathlib.Path)
    g.add_argument("--events", type=int, default=500)

    c = sub.add_parser("compare", help="Compare Rust verify_parity output against live Python HEP oracles on the same .root file")
    c.add_argument("root_file", type=pathlib.Path)
    c.add_argument("rust_out_dir", type=pathlib.Path)
    c.add_argument("--max-events", type=int, default=None)
    c.add_argument("--check-python-bindings", action="store_true")

    d = sub.add_parser("compare-dumps", help="Assert 0-ULP bit-for-bit identity between two Rust dumps (e.g. TTree vs RNTuple)")
    d.add_argument("dir_a", type=pathlib.Path)
    d.add_argument("dir_b", type=pathlib.Path)

    args = ap.parse_args()
    if args.cmd == "generate":
        generate_fixtures(args.out_dir, args.events)
        return 0
    if args.cmd == "compare":
        return compare_against_python_oracles(
            args.root_file,
            args.rust_out_dir,
            args.max_events,
            args.check_python_bindings,
        )
    if args.cmd == "compare-dumps":
        return compare_two_rust_dumps(args.dir_a, args.dir_b)
    return 2


if __name__ == "__main__":
    sys.exit(main())
