from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

__version__: str

JaggedLike: TypeAlias = Any
FlatLike: TypeAlias = Any

class MomentumArrays(NamedTuple):
    px: NDArray[np.float64]
    py: NDArray[np.float64]
    pz: NDArray[np.float64]
    e: NDArray[np.float64]

class JaggedMomentumArrays(NamedTuple):
    offsets: NDArray[np.int64]
    px: NDArray[np.float64]
    py: NDArray[np.float64]
    pz: NDArray[np.float64]
    e: NDArray[np.float64]

class TransverseArrays(NamedTuple):
    px: NDArray[np.float64]
    py: NDArray[np.float64]

class MatchArrays(NamedTuple):
    offsets: NDArray[np.int64]
    index: NDArray[np.int64]
    delta_r: NDArray[np.float64]

class PairsArrays(NamedTuple):
    offsets: NDArray[np.int64]
    first: NDArray[np.int64]
    second: NDArray[np.int64]

class TripletsArrays(NamedTuple):
    offsets: NDArray[np.int64]
    first: NDArray[np.int64]
    second: NDArray[np.int64]
    third: NDArray[np.int64]

class CartesianArrays(NamedTuple):
    offsets: NDArray[np.int64]
    left: NDArray[np.int64]
    right: NDArray[np.int64]

class DisjointPairsArrays(NamedTuple):
    offsets: NDArray[np.int64]
    a: NDArray[np.int64]
    b: NDArray[np.int64]
    c: NDArray[np.int64]
    d: NDArray[np.int64]

class CutflowStep(NamedTuple):
    name: str
    count: int
    sum_weights: float
    sum_weights_sq: float

class WeightStats(NamedTuple):
    sumw: float
    sumw2: float
    minw: float
    maxw: float
    count: int

# Interop helpers
def to_awkward(
    offsets_or_jagged: Any,
    values: ArrayLike | None = None,
    valid: ArrayLike | None = None,
) -> Any: ...
def to_arrow(
    offsets_or_jagged: Any,
    values: ArrayLike | None = None,
    valid: ArrayLike | None = None,
) -> Any: ...

# Angles
def delta_phi(a: FlatLike | JaggedLike, b: FlatLike | JaggedLike) -> Any: ...
def delta_eta(eta_a: FlatLike | JaggedLike, eta_b: FlatLike | JaggedLike) -> Any: ...
def delta_r(
    eta_a: FlatLike | JaggedLike,
    phi_a: FlatLike | JaggedLike,
    eta_b: FlatLike | JaggedLike,
    phi_b: FlatLike | JaggedLike,
) -> Any: ...
def delta_r2(
    eta_a: FlatLike | JaggedLike,
    phi_a: FlatLike | JaggedLike,
    eta_b: FlatLike | JaggedLike,
    phi_b: FlatLike | JaggedLike,
) -> Any: ...
def delta_rapidity_phi(
    rapidity_a: FlatLike | JaggedLike,
    phi_a: FlatLike | JaggedLike,
    rapidity_b: FlatLike | JaggedLike,
    phi_b: FlatLike | JaggedLike,
) -> Any: ...
def delta_rapidity_phi2(
    rapidity_a: FlatLike | JaggedLike,
    phi_a: FlatLike | JaggedLike,
    rapidity_b: FlatLike | JaggedLike,
    phi_b: FlatLike | JaggedLike,
) -> Any: ...
def delta_phi_to_event(obj_phi: JaggedLike, event_phi: FlatLike) -> Any: ...
def delta_r_to_event(
    obj_eta: JaggedLike,
    obj_phi: JaggedLike,
    event_eta: FlatLike,
    event_phi: FlatLike,
) -> Any: ...
def delta_r2_to_event(
    obj_eta: JaggedLike,
    obj_phi: JaggedLike,
    event_eta: FlatLike,
    event_phi: FlatLike,
) -> Any: ...

# Vectors
def sum_per_event(
    pt: JaggedLike, eta: JaggedLike, phi: JaggedLike, mass: JaggedLike | None = None
) -> Any: ...
def mass_per_event(
    pt: JaggedLike, eta: JaggedLike, phi: JaggedLike, mass: JaggedLike | None = None
) -> Any: ...
def pair_masses(
    pt: JaggedLike, eta: JaggedLike, phi: JaggedLike, mass: JaggedLike | None = None
) -> Any: ...
def pair_sums(
    pt: JaggedLike, eta: JaggedLike, phi: JaggedLike, mass: JaggedLike | None = None
) -> Any: ...
def pair_masses_of(
    pairs_table: Any,
    pt: FlatLike | JaggedLike,
    eta: FlatLike | JaggedLike,
    phi: FlatLike | JaggedLike,
    mass: FlatLike | JaggedLike | None = None,
) -> Any: ...
def pair_sums_of(
    pairs_table: Any,
    pt: FlatLike | JaggedLike,
    eta: FlatLike | JaggedLike,
    phi: FlatLike | JaggedLike,
    mass: FlatLike | JaggedLike | None = None,
) -> Any: ...
def triplet_masses(
    pt: JaggedLike, eta: JaggedLike, phi: JaggedLike, mass: JaggedLike | None = None
) -> Any: ...
def triplet_masses_of(
    triplets_table: Any,
    pt: FlatLike | JaggedLike,
    eta: FlatLike | JaggedLike,
    phi: FlatLike | JaggedLike,
    mass: FlatLike | JaggedLike | None = None,
) -> Any: ...
def triplet_sums_of(
    triplets_table: Any,
    pt: FlatLike | JaggedLike,
    eta: FlatLike | JaggedLike,
    phi: FlatLike | JaggedLike,
    mass: FlatLike | JaggedLike | None = None,
) -> Any: ...
def cross_pair_masses(
    a_pt: JaggedLike,
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_pt: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    a_mass: JaggedLike | None = None,
    b_mass: JaggedLike | None = None,
) -> Any: ...
def cross_pair_masses_of(
    cartesian_table: Any,
    a_pt: FlatLike | JaggedLike,
    a_eta: FlatLike | JaggedLike,
    a_phi: FlatLike | JaggedLike,
    b_pt: FlatLike | JaggedLike,
    b_eta: FlatLike | JaggedLike,
    b_phi: FlatLike | JaggedLike,
    a_mass: FlatLike | JaggedLike | None = None,
    b_mass: FlatLike | JaggedLike | None = None,
) -> Any: ...
def ht(pt: JaggedLike) -> Any: ...
def mht(pt: JaggedLike, phi: JaggedLike) -> Any: ...
def transverse_mass(
    pt1: FlatLike | JaggedLike,
    phi1: FlatLike | JaggedLike,
    pt2: FlatLike | JaggedLike,
    phi2: FlatLike | JaggedLike,
) -> Any: ...
def type1_met_shift(
    met_pt: FlatLike,
    met_phi: FlatLike,
    raw_pt: JaggedLike,
    raw_phi: JaggedLike,
    corr_pt: JaggedLike,
    corr_phi: JaggedLike,
) -> Any: ...
def boost_to_rest_of(
    pt: FlatLike | JaggedLike,
    eta: FlatLike | JaggedLike,
    phi: FlatLike | JaggedLike,
    mass: FlatLike | JaggedLike | None,
    parent_pt: FlatLike | JaggedLike,
    parent_eta: FlatLike | JaggedLike,
    parent_phi: FlatLike | JaggedLike,
    parent_mass: FlatLike | JaggedLike | None = None,
) -> Any: ...
def boost_to_rest_of_cartesian(
    px: FlatLike,
    py: FlatLike,
    pz: FlatLike,
    e: FlatLike,
    parent_px: FlatLike,
    parent_py: FlatLike,
    parent_pz: FlatLike,
    parent_e: FlatLike,
) -> Any: ...

# Lists & combinatorics
def counts(x: JaggedLike | FlatLike) -> Any: ...
def counts_to_offsets(counts_arr: FlatLike) -> Any: ...
def filter(x: JaggedLike, mask: FlatLike | JaggedLike) -> Any: ...
def filter_events(x: JaggedLike, event_mask: FlatLike) -> Any: ...
def slice_prefix(x: JaggedLike, max_len: int) -> Any: ...
def firsts(x: JaggedLike) -> Any: ...
def nth(x: JaggedLike, k: int) -> Any: ...
def pad_none(x: JaggedLike, target: int, clip: bool = False) -> Any: ...
def argsort(x: JaggedLike, ascending: bool = True) -> Any: ...
def argsort_asc(x: JaggedLike) -> Any: ...
def argsort_desc(x: JaggedLike) -> Any: ...
def sort(x: JaggedLike, ascending: bool = True) -> Any: ...
def sort_asc(x: JaggedLike) -> Any: ...
def sort_desc(x: JaggedLike) -> Any: ...
def permute(x: JaggedLike, order: JaggedLike) -> Any: ...
def take_indices(x_or_offsets: JaggedLike | FlatLike, positions: JaggedLike) -> Any: ...
def take_values(x: JaggedLike, positions: JaggedLike) -> Any: ...
def take_values_or(x: JaggedLike, positions: JaggedLike, fill: Any) -> Any: ...
def take_one(x: JaggedLike, per_event_idx: FlatLike) -> Any: ...
def join(arrays: Iterable[JaggedLike]) -> Any: ...
def concat_events(chunks: Iterable[JaggedLike]) -> Any: ...
def pairs(x_or_offsets: JaggedLike | FlatLike) -> Any: ...
def pair_count(x_or_offsets: JaggedLike | FlatLike) -> int: ...
def triplets(x_or_offsets: JaggedLike | FlatLike) -> Any: ...
def triplet_count(x_or_offsets: JaggedLike | FlatLike) -> int: ...
def cartesian(
    a_or_offsets: JaggedLike | FlatLike, b_or_offsets: JaggedLike | FlatLike
) -> Any: ...
def cartesian_count(
    a_or_offsets: JaggedLike | FlatLike, b_or_offsets: JaggedLike | FlatLike
) -> int: ...
def disjoint_pair_of_pairs(x_or_offsets: JaggedLike | FlatLike) -> Any: ...
def local_index(x_or_offsets: JaggedLike | FlatLike) -> Any: ...
def broadcast_event(x_or_offsets: JaggedLike | FlatLike, event_values: FlatLike) -> Any: ...
def run_lengths(x: JaggedLike) -> Any: ...
def clip(values: FlatLike | JaggedLike, min_val: float, max_val: float) -> Any: ...
def nan_to_num(
    values: FlatLike | JaggedLike,
    nan: float = 0.0,
    posinf: float | None = None,
    neginf: float | None = None,
) -> Any: ...
def distinct_parent(mother_idx: JaggedLike, pdg_id: JaggedLike) -> Any: ...
def has_ancestor(
    mother_idx: JaggedLike, pdg_id: JaggedLike, target_pdg: int, abs_pdg: bool = False
) -> Any: ...
def children(mother_idx: JaggedLike) -> Any: ...

# Reductions
def sum(x: JaggedLike) -> Any: ...
def sum_int(x: JaggedLike) -> Any: ...
def prod(x: JaggedLike) -> Any: ...
def any(x: JaggedLike) -> Any: ...
def all(x: JaggedLike) -> Any: ...
def count_true(x: JaggedLike) -> Any: ...
def count_nonzero(x: JaggedLike) -> Any: ...
def min(x: JaggedLike) -> Any: ...
def max(x: JaggedLike) -> Any: ...
def nan_min(x: JaggedLike) -> Any: ...
def nan_max(x: JaggedLike) -> Any: ...
def argmin(x: JaggedLike) -> Any: ...
def argmax(x: JaggedLike) -> Any: ...
def nan_argmin(x: JaggedLike) -> Any: ...
def nan_argmax(x: JaggedLike) -> Any: ...
def mean(x: JaggedLike) -> Any: ...
def var(x: JaggedLike, ddof: int = 0) -> Any: ...
def std(x: JaggedLike, ddof: int = 0) -> Any: ...
def ptp(x: JaggedLike) -> Any: ...
def cumsum(values: FlatLike) -> Any: ...
def diff(values: FlatLike) -> Any: ...
def isin(values: FlatLike | JaggedLike, test: FlatLike) -> Any: ...

# Tables
def nearest(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    max_dr: float | None = None,
) -> Any: ...
def nearest_within(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    max_dr: float,
) -> Any: ...
def farthest(
    a_eta: JaggedLike, a_phi: JaggedLike, b_eta: JaggedLike, b_phi: JaggedLike
) -> Any: ...
def ranked_nearest(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    rank: int,
) -> Any: ...
def ranked_farthest(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    rank: int,
) -> Any: ...
def none_within_dr(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    max_dr: float,
) -> Any: ...
def any_within_dr(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    max_dr: float,
) -> Any: ...
def count_within_dr(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    max_dr: float,
) -> Any: ...
def min_dr(
    a_eta: JaggedLike, a_phi: JaggedLike, b_eta: JaggedLike, b_phi: JaggedLike
) -> Any: ...
def nearest_self(eta: JaggedLike, phi: JaggedLike) -> Any: ...
def match_unique(
    a_eta: JaggedLike,
    a_phi: JaggedLike,
    b_eta: JaggedLike,
    b_phi: JaggedLike,
    max_dr: float,
) -> Any: ...

# Bits
def has_bit(values: FlatLike | JaggedLike, bit: int) -> Any: ...
def has_all_bits(values: FlatLike | JaggedLike, mask: int) -> Any: ...
def has_any_bits(values: FlatLike | JaggedLike, mask: int) -> Any: ...
def extract_bits(values: FlatLike | JaggedLike, shift: int, width: int) -> Any: ...
def bit_and(values: FlatLike | JaggedLike, mask: int) -> Any: ...
def bit_or(values: FlatLike | JaggedLike, mask: int) -> Any: ...
def bit_xor(values: FlatLike | JaggedLike, mask: int) -> Any: ...
def bit_not(values: FlatLike | JaggedLike) -> Any: ...
def shift_left(values: FlatLike | JaggedLike, places: int) -> Any: ...
def shift_right(values: FlatLike | JaggedLike, places: int) -> Any: ...
def popcount(values: FlatLike | JaggedLike) -> Any: ...

# Analysis bookkeeping
class PackedSelection:
    def __init__(self, n_events: int) -> None: ...
    @property
    def n_events(self) -> int: ...
    @property
    def names(self) -> list[str]: ...
    def add(self, name: str, mask: FlatLike) -> None: ...
    def all(self, *names: str | Sequence[str]) -> NDArray[np.bool_]: ...
    def any(self, *names: str | Sequence[str]) -> NDArray[np.bool_]: ...
    def all_false(self, *names: str | Sequence[str]) -> NDArray[np.bool_]: ...
    def require(
        self,
        reqs: Mapping[str, bool] | Sequence[tuple[str, bool]] | None = None,
        **kwargs: bool,
    ) -> NDArray[np.bool_]: ...
    def cutflow(
        self, names: Sequence[str], weights: FlatLike | None = None
    ) -> list[CutflowStep]: ...
    def n_minus_one(
        self, names: Sequence[str], weights: FlatLike | None = None
    ) -> list[CutflowStep]: ...

class Weights:
    def __init__(self, n_events: int) -> None: ...
    @property
    def n_events(self) -> int: ...
    @property
    def variations(self) -> list[str]: ...
    def add_nominal(self, name: str, weight: FlatLike) -> None: ...
    def add(
        self,
        name: str,
        weight: FlatLike,
        weight_up: FlatLike | None = None,
        weight_down: FlatLike | None = None,
        *,
        shift: bool = False,
    ) -> None: ...
    def add_shift(
        self, name: str, weight: FlatLike, shift_up: FlatLike, shift_down: FlatLike
    ) -> None: ...
    def weight(self, modifier: str | None = None) -> NDArray[np.float64]: ...
    def partial_weight(
        self,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
    ) -> NDArray[np.float64]: ...
    def stats(self, modifier: str | None = None) -> WeightStats: ...

class LumiMask:
    def __init__(
        self,
        ranges: str | os.PathLike[str] | Mapping[str, Sequence[Sequence[int]]] | Iterable[tuple[int, int, int]],
    ) -> None: ...
    @classmethod
    def from_ranges(cls, ranges: Iterable[tuple[int, int, int]]) -> LumiMask: ...
    @classmethod
    def from_json(
        cls, path_or_dict: str | os.PathLike[str] | Mapping[str, Sequence[Sequence[int]]]
    ) -> LumiMask: ...
    def contains(self, run: int, lumi: int) -> bool: ...
    def mask(self, runs: FlatLike, lumis: FlatLike) -> Any: ...
    def __call__(self, runs: FlatLike, lumis: FlatLike) -> Any: ...

# Histograms & bin search
def searchsorted_left(edges: FlatLike, values: FlatLike | JaggedLike) -> Any: ...
def searchsorted_right(edges: FlatLike, values: FlatLike | JaggedLike) -> Any: ...
def fill_1d_regular(
    bins: int,
    lower: float,
    upper: float,
    values: FlatLike,
    counts: NDArray[np.int64] | None = None,
) -> NDArray[np.int64]: ...
def fill_1d_variable(
    edges: FlatLike,
    values: FlatLike,
    counts: NDArray[np.int64] | None = None,
) -> NDArray[np.int64]: ...
def fill_weighted_1d_regular(
    bins: int,
    lower: float,
    upper: float,
    values: FlatLike,
    weights: FlatLike,
    sumw: NDArray[np.float64] | None = None,
    sumw2: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def fill_weighted_1d_variable(
    edges: FlatLike,
    values: FlatLike,
    weights: FlatLike,
    sumw: NDArray[np.float64] | None = None,
    sumw2: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def fill_multi_weight_1d_regular(
    bins: int,
    lower: float,
    upper: float,
    values: FlatLike,
    weights: NDArray[np.floating[Any]] | Sequence[FlatLike],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def fill_multi_weight_1d_variable(
    edges: FlatLike,
    values: FlatLike,
    weights: NDArray[np.floating[Any]] | Sequence[FlatLike],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def fill_weighted_2d_regular(
    x_bins: int,
    x_low: float,
    x_up: float,
    y_bins: int,
    y_low: float,
    y_up: float,
    x: FlatLike,
    y: FlatLike,
    weights: FlatLike | None = None,
    sumw: NDArray[np.float64] | None = None,
    sumw2: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def fill_weighted_2d_variable(
    x_edges: FlatLike,
    y_edges: FlatLike,
    x: FlatLike,
    y: FlatLike,
    weights: FlatLike | None = None,
    sumw: NDArray[np.float64] | None = None,
    sumw2: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
