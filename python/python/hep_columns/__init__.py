"""Fast, deterministic columnar operations on HEP event and jagged arrays.

Wraps the Rust ``hep-columns`` engine with zero-copy NumPy, Awkward Array, and PyArrow adapters.
Every computational kernel releases the Python GIL so SIMD and Rayon thread parallelism run
unblocked, widening ``float32`` NanoAOD branches losslessly to ``float64`` in registers without
allocating intermediate copies.
"""

from __future__ import annotations

import json as _json
import os as _os
from typing import NamedTuple

import numpy as _np

from . import _hep_columns as _ext
from ._hep_columns import __version__


class MomentumArrays(NamedTuple):
    """Per-event Cartesian 4-momentum columns ``(px, py, pz, e)``."""

    px: _np.ndarray
    py: _np.ndarray
    pz: _np.ndarray
    e: _np.ndarray


class JaggedMomentumArrays(NamedTuple):
    """Jagged Cartesian 4-momentum columns ``(offsets, px, py, pz, e)``."""

    offsets: _np.ndarray
    px: _np.ndarray
    py: _np.ndarray
    pz: _np.ndarray
    e: _np.ndarray


class TransverseArrays(NamedTuple):
    """Per-event 2D transverse momentum columns ``(px, py)``."""

    px: _np.ndarray
    py: _np.ndarray


class MatchArrays(NamedTuple):
    """Jagged delta-R match columns ``(offsets, index, delta_r)`` (``-1`` / ``nan`` if unmatched)."""

    offsets: _np.ndarray
    index: _np.ndarray
    delta_r: _np.ndarray


class PairsArrays(NamedTuple):
    """Jagged global pair index table ``(offsets, first, second)``."""

    offsets: _np.ndarray
    first: _np.ndarray
    second: _np.ndarray


class TripletsArrays(NamedTuple):
    """Jagged global triplet index table ``(offsets, first, second, third)``."""

    offsets: _np.ndarray
    first: _np.ndarray
    second: _np.ndarray
    third: _np.ndarray


class CartesianArrays(NamedTuple):
    """Jagged cross-collection global pair table ``(offsets, left, right)``."""

    offsets: _np.ndarray
    left: _np.ndarray
    right: _np.ndarray


class DisjointPairsArrays(NamedTuple):
    """Jagged disjoint pair-of-pairs table ``(offsets, a, b, c, d)``."""

    offsets: _np.ndarray
    a: _np.ndarray
    b: _np.ndarray
    c: _np.ndarray
    d: _np.ndarray


class CutflowStep(NamedTuple):
    """Summary counts and weighted yields for one step of a cutflow or N-1 table."""

    name: str
    count: int
    sum_weights: float
    sum_weights_sq: float


class WeightStats(NamedTuple):
    """Summary statistics for an event-weight vector."""

    sumw: float
    sumw2: float
    minw: float
    maxw: float
    count: int


# ---------------------------------------------------------------------------
# Internal adapters (zero-copy for Awkward, PyArrow, and NumPy)
# ---------------------------------------------------------------------------


def _needs(module: str, what: str):
    try:
        return __import__(module)
    except ImportError:
        raise ImportError(f"{what} needs {module}: pip install {module}") from None


def _is_awkward(x) -> bool:
    mod = type(x).__module__
    return mod == "awkward" or mod.startswith("awkward.")


def _is_arrow(x) -> bool:
    mod = type(x).__module__
    return mod == "pyarrow" or mod.startswith("pyarrow.")


def _is_jagged_input(x) -> bool:
    if isinstance(x, tuple) and len(x) == 2:
        return True
    if _is_awkward(x):
        return x.ndim >= 2
    if _is_arrow(x):
        import pyarrow as pa

        if isinstance(x, pa.ChunkedArray):
            t = x.type
        else:
            t = getattr(x, "type", None)
        return t is not None and (pa.types.is_list(t) or pa.types.is_large_list(t))
    return isinstance(x, _np.ndarray) and x.ndim == 2


def _as_jagged(x, *, default_empty_dtype=_np.float64):
    """Extracts ``(offsets, values, kind)`` from an Awkward Array, PyArrow List/LargeListArray,
    ``(offsets, values)`` tuple, or 2D NumPy array without copying contiguous buffers."""
    if isinstance(x, tuple) and len(x) == 2:
        return _np.asarray(x[0]), _np.asarray(x[1]), "tuple"

    if _is_awkward(x):
        import awkward as ak

        layout = x.layout
        if isinstance(layout, ak.contents.ListOffsetArray):
            content = layout.content
            if isinstance(content, ak.contents.NumpyArray) and content.data.ndim == 1:
                return _np.asarray(layout.offsets.data), _np.asarray(content.data), "awkward"
            if isinstance(content, ak.contents.EmptyArray):
                return (
                    _np.asarray(layout.offsets.data),
                    _np.empty(0, dtype=default_empty_dtype),
                    "awkward",
                )
        elif isinstance(layout, ak.contents.RegularArray):
            content = layout.content
            if isinstance(content, ak.contents.NumpyArray) and content.data.ndim == 1:
                n_ev = layout.length
                size = layout.size
                offsets = _np.arange(0, (n_ev + 1) * size, size, dtype=_np.int64)
                return offsets, _np.asarray(content.data), "awkward"
        packed = ak.to_packed(x)
        pl = packed.layout
        if isinstance(pl, ak.contents.ListOffsetArray):
            if isinstance(pl.content, ak.contents.NumpyArray) and pl.content.data.ndim == 1:
                return _np.asarray(pl.offsets.data), _np.asarray(pl.content.data), "awkward"
            if isinstance(pl.content, ak.contents.EmptyArray):
                return (
                    _np.asarray(pl.offsets.data),
                    _np.empty(0, dtype=default_empty_dtype),
                    "awkward",
                )
        elif isinstance(pl, ak.contents.RegularArray):
            if isinstance(pl.content, ak.contents.NumpyArray) and pl.content.data.ndim == 1:
                n_ev = pl.length
                size = pl.size
                offsets = _np.arange(0, (n_ev + 1) * size, size, dtype=_np.int64)
                return offsets, _np.asarray(pl.content.data), "awkward"
        raise TypeError(
            f"expected a 1-level jagged numeric/boolean Awkward Array, got layout {type(pl).__name__}"
        )

    if _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        if isinstance(arr, (pa.ListArray, pa.LargeListArray)):
            if arr.null_count != 0:
                raise ValueError("list-level nulls in PyArrow ListArray are not supported")
            offsets = arr.offsets.to_numpy(zero_copy_only=False)
            values = arr.values.to_numpy(zero_copy_only=False)
            return offsets, values, "arrow"
        raise TypeError(f"expected PyArrow ListArray or LargeListArray, got {type(x).__name__}")

    if isinstance(x, _np.ndarray) and x.ndim == 2:
        n_ev, width = x.shape
        offsets = _np.arange(0, (n_ev + 1) * width, width, dtype=_np.int64)
        values = _np.ascontiguousarray(x).reshape(-1)
        return offsets, values, "tuple"

    raise TypeError(
        f"expected an Awkward Array, PyArrow ListArray/LargeListArray, or (offsets, values) tuple; "
        f"got {type(x).__name__}"
    )


def _as_jagged_index(x):
    """Like ``_as_jagged``, converting optional Awkward/Arrow integer elements (``None``) to ``-1``."""
    if _is_awkward(x):
        import awkward as ak

        layout = x.layout
        if isinstance(layout, ak.contents.ListOffsetArray) and isinstance(
            layout.content,
            (ak.contents.IndexedOptionArray, ak.contents.ByteMaskedArray, ak.contents.BitMaskedArray),
        ):
            x = ak.fill_none(x, -1, axis=1)
    elif _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        if isinstance(arr, (pa.ListArray, pa.LargeListArray)) and arr.values.null_count > 0:
            if arr.null_count != 0:
                raise ValueError("list-level nulls in PyArrow ListArray are not supported")
            offsets = arr.offsets.to_numpy(zero_copy_only=False)
            values = arr.values.fill_null(-1).to_numpy(zero_copy_only=False)
            return offsets, values, "arrow"
    return _as_jagged(x, default_empty_dtype=_np.int64)


def _as_offsets(x):
    """Extracts ``(offsets, kind)`` from either a jagged array or a 1D offsets array."""
    if _is_jagged_input(x):
        off, _, kind = _as_jagged(x)
        return off, kind
    if _is_awkward(x):
        arr, _ = _as_flat(x)
        return arr, "awkward"
    if _is_arrow(x):
        arr, _ = _as_flat(x)
        return arr, "arrow"
    return _np.asarray(x), "tuple"


def _as_flat(x):
    """Extracts ``(values_1d, kind)`` from a NumPy, Awkward, PyArrow array, or sequence."""
    if isinstance(x, _np.ndarray):
        return x, "numpy"
    if _is_awkward(x):
        import awkward as ak

        layout = x.layout
        if isinstance(layout, ak.contents.NumpyArray) and layout.data.ndim == 1:
            return _np.asarray(layout.data), "awkward"
        if isinstance(layout, ak.contents.EmptyArray):
            return _np.empty(0, dtype=_np.float64), "awkward"
        return _np.asarray(ak.to_numpy(x)), "awkward"
    if _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        return arr.to_numpy(zero_copy_only=False), "arrow"
    return _np.asarray(x), "numpy"


def _as_flat_index(x):
    """Like ``_as_flat``, mapping optional ``None`` / Arrow null indices to ``-1``."""
    if _is_awkward(x):
        import awkward as ak

        if isinstance(
            x.layout,
            (ak.contents.IndexedOptionArray, ak.contents.ByteMaskedArray, ak.contents.BitMaskedArray),
        ):
            return _np.asarray(ak.to_numpy(ak.fill_none(x, -1))), "awkward"
    elif _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        if arr.null_count > 0:
            return arr.fill_null(-1).to_numpy(zero_copy_only=False), "arrow"
    return _as_flat(x)


def _align_jagged(pairs: list[tuple[_np.ndarray, _np.ndarray]], names: list[str]):
    """Aligns jagged ``(offsets, values)`` columns sharing the same per-event counts.

    Fast path: when all offset arrays match directly, returns ``(off0, values)`` unchanged.
    When inputs differ only by starting offset (e.g. a derived array with ``offsets[0] == 0``
    paired with a sliced Awkward/Arrow array with ``offsets[0] > 0``), returns normalized offsets
    and zero-copy active slices of each values buffer.
    """
    off0 = pairs[0][0]
    all_same = True
    for o, _ in pairs[1:]:
        if o is not off0 and (o.shape != off0.shape or not _np.array_equal(o, off0)):
            all_same = False
            break
    if all_same:
        return off0, [v for _, v in pairs]
    norm0 = _normalize_offsets(off0)
    aligned = [_extract_active(off0, pairs[0][1])]
    for (o, v), name in zip(pairs[1:], names[1:]):
        no = _normalize_offsets(o)
        if no.shape != norm0.shape or not _np.array_equal(no, norm0):
            raise ValueError(f"{name}: jagged offsets do not match primary array offsets")
        aligned.append(_extract_active(o, v))
    return norm0, aligned


def _as_kinematics(pt, eta, phi, mass=None):
    """Extracts shared offsets and kinematic arrays, verifying alignment across branches."""
    off, pt_v, kind = _as_jagged(pt)
    eta_off, eta_v, _ = _as_jagged(eta)
    phi_off, phi_v, _ = _as_jagged(phi)
    if mass is not None:
        m_off, m_v, _ = _as_jagged(mass)
        off, (pt_v, eta_v, phi_v, m_v) = _align_jagged(
            [(off, pt_v), (eta_off, eta_v), (phi_off, phi_v), (m_off, m_v)],
            ["pt", "eta", "phi", "mass"],
        )
    else:
        off, (pt_v, eta_v, phi_v) = _align_jagged(
            [(off, pt_v), (eta_off, eta_v), (phi_off, phi_v)],
            ["pt", "eta", "phi"],
        )
        m_v = None
    return off, pt_v, eta_v, phi_v, m_v, kind


def _check_same_offsets(a_off: _np.ndarray, b_off: _np.ndarray, name: str) -> None:
    if a_off is b_off:
        return
    if a_off.shape != b_off.shape or not _np.array_equal(a_off, b_off):
        na, nb = _normalize_offsets(a_off), _normalize_offsets(b_off)
        if na.shape != nb.shape or not _np.array_equal(na, nb):
            raise ValueError(f"{name}: jagged offsets do not match primary array offsets")


def _extract_active(off: _np.ndarray, vals: _np.ndarray) -> _np.ndarray:
    """Returns the contiguous active slice ``vals[off[0]:off[-1]]`` (zero-copy view)."""
    if len(off) == 0:
        return vals[:0]
    return vals[int(off[0]) : int(off[-1])]


def _normalize_offsets(off: _np.ndarray) -> _np.ndarray:
    off64 = _np.asarray(off, dtype=_np.int64)
    if len(off64) == 0:
        return _np.zeros(1, dtype=_np.int64)
    base = int(off64[0])
    return off64 if base == 0 else off64 - base


def _wrap_flat(values: _np.ndarray, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(ak.contents.NumpyArray(values))
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.array(values)
    return values


def _wrap_option_1d(values: _np.ndarray, opt_idx: _np.ndarray, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.IndexedOptionArray(
                ak.index.Index64(opt_idx), ak.contents.NumpyArray(values)
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.array(values, mask=(opt_idx < 0))
    return values, (opt_idx >= 0)


def _wrap_jagged(offsets: _np.ndarray, values: _np.ndarray, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets), ak.contents.NumpyArray(values)
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.LargeListArray.from_arrays(offsets, pa.array(values))
    return offsets, values


def _wrap_jagged_option(
    offsets: _np.ndarray, values: _np.ndarray, opt_idx: _np.ndarray, kind: str
):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets),
                ak.contents.IndexedOptionArray(
                    ak.index.Index64(opt_idx), ak.contents.NumpyArray(values)
                ),
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.LargeListArray.from_arrays(offsets, pa.array(values, mask=(opt_idx < 0)))
    return offsets, values, (opt_idx >= 0)


def _wrap_jagged_match(
    offsets: _np.ndarray,
    index: _np.ndarray,
    dr: _np.ndarray,
    opt_idx: _np.ndarray,
    kind: str,
):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        rec = ak.contents.RecordArray(
            [ak.contents.NumpyArray(index), ak.contents.NumpyArray(dr)],
            ["index", "delta_r"],
        )
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets),
                ak.contents.IndexedOptionArray(ak.index.Index64(opt_idx), rec),
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        struct = pa.StructArray.from_arrays(
            [pa.array(index), pa.array(dr)],
            names=["index", "delta_r"],
            mask=pa.array(opt_idx < 0),
        )
        return pa.LargeListArray.from_arrays(offsets, struct)
    return MatchArrays(offsets, index, dr)


def _wrap_momenta(px, py, pz, e, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.RecordArray(
                [
                    ak.contents.NumpyArray(px),
                    ak.contents.NumpyArray(py),
                    ak.contents.NumpyArray(pz),
                    ak.contents.NumpyArray(e),
                ],
                ["px", "py", "pz", "e"],
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.StructArray.from_arrays(
            [pa.array(px), pa.array(py), pa.array(pz), pa.array(e)],
            names=["px", "py", "pz", "e"],
        )
    return MomentumArrays(px, py, pz, e)


def _wrap_jagged_momenta(offsets, px, py, pz, e, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        rec = ak.contents.RecordArray(
            [
                ak.contents.NumpyArray(px),
                ak.contents.NumpyArray(py),
                ak.contents.NumpyArray(pz),
                ak.contents.NumpyArray(e),
            ],
            ["px", "py", "pz", "e"],
        )
        return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), rec))
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        struct = pa.StructArray.from_arrays(
            [pa.array(px), pa.array(py), pa.array(pz), pa.array(e)],
            names=["px", "py", "pz", "e"],
        )
        return pa.LargeListArray.from_arrays(offsets, struct)
    return JaggedMomentumArrays(offsets, px, py, pz, e)


def _wrap_transverse(px, py, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.RecordArray(
                [ak.contents.NumpyArray(px), ak.contents.NumpyArray(py)],
                ["px", "py"],
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.StructArray.from_arrays([pa.array(px), pa.array(py)], names=["px", "py"])
    return TransverseArrays(px, py)


def _wrap_jagged_record(offsets, arrays, names, tuple_cls, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        rec = ak.contents.RecordArray([ak.contents.NumpyArray(a) for a in arrays], list(names))
        return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), rec))
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        struct = pa.StructArray.from_arrays([pa.array(a) for a in arrays], names=list(names))
        return pa.LargeListArray.from_arrays(offsets, struct)
    return tuple_cls(offsets, *arrays)


def _extract_jagged_record(obj, fields: tuple[str, ...]):
    """Extracts ``(offsets, field_arrays..., kind)`` from an index-table output."""
    if isinstance(obj, tuple) and len(obj) == 1 + len(fields):
        return _np.asarray(obj[0]), *(_np.asarray(x) for x in obj[1:]), "tuple"
    if _is_awkward(obj):
        import awkward as ak

        layout = obj.layout
        if not isinstance(layout, ak.contents.ListOffsetArray):
            layout = ak.to_packed(obj).layout
        offsets = _np.asarray(layout.offsets.data)
        rec = layout.content
        if not isinstance(rec, ak.contents.RecordArray):
            raise TypeError(f"expected jagged RecordArray with fields {fields}")
        cols = [_np.asarray(rec.content(f).data) for f in fields]
        return offsets, *cols, "awkward"
    if _is_arrow(obj):
        import pyarrow as pa

        arr = obj.combine_chunks() if isinstance(obj, pa.ChunkedArray) else obj
        if not isinstance(arr, (pa.ListArray, pa.LargeListArray)):
            raise TypeError(f"expected PyArrow ListArray/LargeListArray of structs {fields}")
        offsets = arr.offsets.to_numpy(zero_copy_only=False)
        struct = arr.values
        cols = [struct.field(f).to_numpy(zero_copy_only=False) for f in fields]
        return offsets, *cols, "arrow"
    raise TypeError(f"expected index table with fields {fields}, got {type(obj).__name__}")


def _extract_backing_values(x):
    """Extracts backing 1D flat values from either a flat array or a jagged array (preserving full
    backing buffer so global indices from sliced arrays stay aligned)."""
    if _is_jagged_input(x):
        _, vals, _ = _as_jagged(x)
        return vals
    vals, _ = _as_flat(x)
    return vals


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def to_awkward(offsets_or_jagged, values=None, valid=None):
    """Wraps ``(offsets, values[, valid])`` as an Awkward ``ListOffsetArray`` zero-copy.

    Accepts either ``to_awkward(offsets, values[, valid])`` or ``to_awkward((offsets, values))``
    or ``to_awkward((offsets, values, valid))``.
    """
    ak = _needs("awkward", "to_awkward()")
    if values is None:
        if _is_awkward(offsets_or_jagged):
            return offsets_or_jagged
        if isinstance(offsets_or_jagged, tuple) and len(offsets_or_jagged) == 3:
            offsets, values, valid = offsets_or_jagged
        else:
            offsets, values, _ = _as_jagged(offsets_or_jagged)
    else:
        offsets = offsets_or_jagged
    off = _np.asarray(offsets, dtype=_np.int64)
    val = _np.asarray(values)
    if valid is None:
        return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(off), ak.contents.NumpyArray(val)))
    mask = _np.asarray(valid, dtype=_np.bool_)
    opt_idx = _np.where(mask, _np.arange(len(mask), dtype=_np.int64), -1)
    return _wrap_jagged_option(off, val, opt_idx, "awkward")


def to_arrow(offsets_or_jagged, values=None, valid=None):
    """Wraps ``(offsets, values[, valid])`` as a PyArrow ``LargeListArray``.

    Accepts either ``to_arrow(offsets, values[, valid])`` or ``to_arrow((offsets, values))``
    or ``to_arrow((offsets, values, valid))``.
    """
    pa = _needs("pyarrow", "to_arrow()")
    if values is None:
        if _is_arrow(offsets_or_jagged):
            return offsets_or_jagged
        if isinstance(offsets_or_jagged, tuple) and len(offsets_or_jagged) == 3:
            offsets, values, valid = offsets_or_jagged
        else:
            offsets, values, _ = _as_jagged(offsets_or_jagged)
    else:
        offsets = offsets_or_jagged
    off = _np.asarray(offsets, dtype=_np.int64)
    val = _np.asarray(values)
    if valid is None:
        return pa.LargeListArray.from_arrays(off, pa.array(val))
    mask = ~_np.asarray(valid, dtype=_np.bool_)
    return pa.LargeListArray.from_arrays(off, pa.array(val, mask=mask))


# ---------------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------------


def delta_phi(a, b):
    """Azimuthal difference ``a - b`` wrapped into ``[-pi, pi]`` in 64-bit precision.

    Accepts flat 1D arrays or matching jagged arrays (Awkward, PyArrow, or ``(offsets, values)``).
    """
    if _is_jagged_input(a) or _is_jagged_input(b):
        off_a, va, kind = _as_jagged(a)
        off_b, vb, _ = _as_jagged(b)
        _check_same_offsets(off_a, off_b, "b")
        out = _ext.delta_phi(_extract_active(off_a, va), _extract_active(off_b, vb))
        return _wrap_jagged(_normalize_offsets(off_a), out, kind)
    va, kind = _as_flat(a)
    vb, _ = _as_flat(b)
    return _wrap_flat(_ext.delta_phi(va, vb), kind)


def delta_eta(eta_a, eta_b):
    """Signed pseudorapidity difference ``eta_a - eta_b`` in 64-bit precision."""
    if _is_jagged_input(eta_a) or _is_jagged_input(eta_b):
        off_a, va, kind = _as_jagged(eta_a)
        off_b, vb, _ = _as_jagged(eta_b)
        _check_same_offsets(off_a, off_b, "eta_b")
        out = _ext.delta_eta(_extract_active(off_a, va), _extract_active(off_b, vb))
        return _wrap_jagged(_normalize_offsets(off_a), out, kind)
    va, kind = _as_flat(eta_a)
    vb, _ = _as_flat(eta_b)
    return _wrap_flat(_ext.delta_eta(va, vb), kind)


def delta_r(eta_a, phi_a, eta_b, phi_b):
    """Angular separation ``sqrt(delta_eta^2 + delta_phi^2)`` in 64-bit precision."""
    if _is_jagged_input(eta_a):
        off, ea, kind = _as_jagged(eta_a)
        off_pa, pa_v, _ = _as_jagged(phi_a)
        off_eb, eb, _ = _as_jagged(eta_b)
        off_pb, pb_v, _ = _as_jagged(phi_b)
        _check_same_offsets(off, off_pa, "phi_a")
        _check_same_offsets(off, off_eb, "eta_b")
        _check_same_offsets(off, off_pb, "phi_b")
        out = _ext.delta_r(
            _extract_active(off, ea),
            _extract_active(off_pa, pa_v),
            _extract_active(off_eb, eb),
            _extract_active(off_pb, pb_v),
        )
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    ea, kind = _as_flat(eta_a)
    pa_v, _ = _as_flat(phi_a)
    eb, _ = _as_flat(eta_b)
    pb_v, _ = _as_flat(phi_b)
    return _wrap_flat(_ext.delta_r(ea, pa_v, eb, pb_v), kind)


def delta_r2(eta_a, phi_a, eta_b, phi_b):
    """Squared angular separation ``delta_eta^2 + delta_phi^2`` in 64-bit precision."""
    if _is_jagged_input(eta_a):
        off, ea, kind = _as_jagged(eta_a)
        off_pa, pa_v, _ = _as_jagged(phi_a)
        off_eb, eb, _ = _as_jagged(eta_b)
        off_pb, pb_v, _ = _as_jagged(phi_b)
        _check_same_offsets(off, off_pa, "phi_a")
        _check_same_offsets(off, off_eb, "eta_b")
        _check_same_offsets(off, off_pb, "phi_b")
        out = _ext.delta_r2(
            _extract_active(off, ea),
            _extract_active(off_pa, pa_v),
            _extract_active(off_eb, eb),
            _extract_active(off_pb, pb_v),
        )
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    ea, kind = _as_flat(eta_a)
    pa_v, _ = _as_flat(phi_a)
    eb, _ = _as_flat(eta_b)
    pb_v, _ = _as_flat(phi_b)
    return _wrap_flat(_ext.delta_r2(ea, pa_v, eb, pb_v), kind)


def delta_rapidity_phi(rapidity_a, phi_a, rapidity_b, phi_b):
    """Boost-invariant rapidity-azimuth separation ``sqrt((y_a - y_b)^2 + delta_phi^2)``."""
    if _is_jagged_input(rapidity_a):
        off, ya, kind = _as_jagged(rapidity_a)
        off_pa, pa_v, _ = _as_jagged(phi_a)
        off_yb, yb, _ = _as_jagged(rapidity_b)
        off_pb, pb_v, _ = _as_jagged(phi_b)
        _check_same_offsets(off, off_pa, "phi_a")
        _check_same_offsets(off, off_yb, "rapidity_b")
        _check_same_offsets(off, off_pb, "phi_b")
        out = _ext.delta_rapidity_phi(
            _extract_active(off, ya),
            _extract_active(off_pa, pa_v),
            _extract_active(off_yb, yb),
            _extract_active(off_pb, pb_v),
        )
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    ya, kind = _as_flat(rapidity_a)
    pa_v, _ = _as_flat(phi_a)
    yb, _ = _as_flat(rapidity_b)
    pb_v, _ = _as_flat(phi_b)
    return _wrap_flat(_ext.delta_rapidity_phi(ya, pa_v, yb, pb_v), kind)


def delta_rapidity_phi2(rapidity_a, phi_a, rapidity_b, phi_b):
    """Squared boost-invariant rapidity-azimuth separation ``(y_a - y_b)^2 + delta_phi^2``."""
    if _is_jagged_input(rapidity_a):
        off, ya, kind = _as_jagged(rapidity_a)
        off_pa, pa_v, _ = _as_jagged(phi_a)
        off_yb, yb, _ = _as_jagged(rapidity_b)
        off_pb, pb_v, _ = _as_jagged(phi_b)
        _check_same_offsets(off, off_pa, "phi_a")
        _check_same_offsets(off, off_yb, "rapidity_b")
        _check_same_offsets(off, off_pb, "phi_b")
        out = _ext.delta_rapidity_phi2(
            _extract_active(off, ya),
            _extract_active(off_pa, pa_v),
            _extract_active(off_yb, yb),
            _extract_active(off_pb, pb_v),
        )
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    ya, kind = _as_flat(rapidity_a)
    pa_v, _ = _as_flat(phi_a)
    yb, _ = _as_flat(rapidity_b)
    pb_v, _ = _as_flat(phi_b)
    return _wrap_flat(_ext.delta_rapidity_phi2(ya, pa_v, yb, pb_v), kind)


def delta_phi_to_event(obj_phi, event_phi):
    """Broadcasts per-event ``event_phi`` against jagged ``obj_phi``, returning jagged ``delta_phi``."""
    off, op, kind = _as_jagged(obj_phi)
    ep, _ = _as_flat(event_phi)
    out_off, out_vals = _ext.delta_phi_to_event(off, op, ep)
    return _wrap_jagged(out_off, out_vals, kind)


def delta_r_to_event(obj_eta, obj_phi, event_eta, event_phi):
    """Broadcasts per-event ``(event_eta, event_phi)`` against jagged ``(obj_eta, obj_phi)``."""
    off, oe, kind = _as_jagged(obj_eta)
    p_off, op, _ = _as_jagged(obj_phi)
    off, (oe, op) = _align_jagged([(off, oe), (p_off, op)], ["obj_eta", "obj_phi"])
    ee, _ = _as_flat(event_eta)
    ep, _ = _as_flat(event_phi)
    out_off, out_vals = _ext.delta_r_to_event(off, oe, op, ee, ep)
    return _wrap_jagged(out_off, out_vals, kind)


def delta_r2_to_event(obj_eta, obj_phi, event_eta, event_phi):
    """Broadcasts per-event ``(event_eta, event_phi)`` against jagged ``(obj_eta, obj_phi)`` for ``delta_r2``."""
    off, oe, kind = _as_jagged(obj_eta)
    p_off, op, _ = _as_jagged(obj_phi)
    off, (oe, op) = _align_jagged([(off, oe), (p_off, op)], ["obj_eta", "obj_phi"])
    ee, _ = _as_flat(event_eta)
    ep, _ = _as_flat(event_phi)
    out_off, out_vals = _ext.delta_r2_to_event(off, oe, op, ee, ep)
    return _wrap_jagged(out_off, out_vals, kind)


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------


def sum_per_event(pt, eta, phi, mass=None):
    """Four-momentum vector sum of every particle in each event."""
    off, pt_v, eta_v, phi_v, mass_v, kind = _as_kinematics(pt, eta, phi, mass)
    px, py, pz, e = _ext.sum_per_event(off, pt_v, eta_v, phi_v, mass_v)
    return _wrap_momenta(px, py, pz, e, kind)


def mass_per_event(pt, eta, phi, mass=None):
    """Invariant mass of the summed 4-momentum of each event (``0.0`` for empty events)."""
    off, pt_v, eta_v, phi_v, mass_v, kind = _as_kinematics(pt, eta, phi, mass)
    out = _ext.mass_per_event(off, pt_v, eta_v, phi_v, mass_v)
    return _wrap_flat(out, kind)


def pair_masses(pt, eta, phi, mass=None):
    """Invariant mass of every unordered within-event pair ``(i < j)``."""
    off, pt_v, eta_v, phi_v, mass_v, kind = _as_kinematics(pt, eta, phi, mass)
    out_off, out_vals = _ext.pair_masses(off, pt_v, eta_v, phi_v, mass_v)
    return _wrap_jagged(out_off, out_vals, kind)


def pair_sums(pt, eta, phi, mass=None):
    """Four-momentum sum of every unordered within-event pair ``(i < j)``."""
    off, pt_v, eta_v, phi_v, mass_v, kind = _as_kinematics(pt, eta, phi, mass)
    out_off, px, py, pz, e = _ext.pair_sums(off, pt_v, eta_v, phi_v, mass_v)
    return _wrap_jagged_momenta(out_off, px, py, pz, e, kind)


def pair_masses_of(pairs_table, pt, eta, phi, mass=None):
    """Invariant masses for a pre-selected ``pairs`` index table."""
    poff, first, second, kind = _extract_jagged_record(pairs_table, ("first", "second"))
    pt_v = _extract_backing_values(pt)
    eta_v = _extract_backing_values(eta)
    phi_v = _extract_backing_values(phi)
    mass_v = _extract_backing_values(mass) if mass is not None else None
    out_off, out_vals = _ext.pair_masses_of(poff, first, second, pt_v, eta_v, phi_v, mass_v)
    return _wrap_jagged(out_off, out_vals, kind)


def pair_sums_of(pairs_table, pt, eta, phi, mass=None):
    """Four-momentum sums for a pre-selected ``pairs`` index table."""
    poff, first, second, kind = _extract_jagged_record(pairs_table, ("first", "second"))
    pt_v = _extract_backing_values(pt)
    eta_v = _extract_backing_values(eta)
    phi_v = _extract_backing_values(phi)
    mass_v = _extract_backing_values(mass) if mass is not None else None
    out_off, px, py, pz, e = _ext.pair_sums_of(poff, first, second, pt_v, eta_v, phi_v, mass_v)
    return _wrap_jagged_momenta(out_off, px, py, pz, e, kind)


def triplet_masses(pt, eta, phi, mass=None):
    """Invariant mass of every unordered within-event triplet ``(i < j < k)``."""
    off, pt_v, eta_v, phi_v, mass_v, kind = _as_kinematics(pt, eta, phi, mass)
    out_off, out_vals = _ext.triplet_masses(off, pt_v, eta_v, phi_v, mass_v)
    return _wrap_jagged(out_off, out_vals, kind)


def triplet_masses_of(triplets_table, pt, eta, phi, mass=None):
    """Invariant masses for a pre-selected ``triplets`` index table."""
    toff, first, second, third, kind = _extract_jagged_record(
        triplets_table, ("first", "second", "third")
    )
    pt_v = _extract_backing_values(pt)
    eta_v = _extract_backing_values(eta)
    phi_v = _extract_backing_values(phi)
    mass_v = _extract_backing_values(mass) if mass is not None else None
    out_off, out_vals = _ext.triplet_masses_of(
        toff, first, second, third, pt_v, eta_v, phi_v, mass_v
    )
    return _wrap_jagged(out_off, out_vals, kind)


def triplet_sums_of(triplets_table, pt, eta, phi, mass=None):
    """Four-momentum sums for a pre-selected ``triplets`` index table."""
    toff, first, second, third, kind = _extract_jagged_record(
        triplets_table, ("first", "second", "third")
    )
    pt_v = _extract_backing_values(pt)
    eta_v = _extract_backing_values(eta)
    phi_v = _extract_backing_values(phi)
    mass_v = _extract_backing_values(mass) if mass is not None else None
    out_off, px, py, pz, e = _ext.triplet_sums_of(
        toff, first, second, third, pt_v, eta_v, phi_v, mass_v
    )
    return _wrap_jagged_momenta(out_off, px, py, pz, e, kind)


def cross_pair_masses(
    a_pt, a_eta, a_phi, b_pt, b_eta, b_phi, a_mass=None, b_mass=None
):
    """Invariant mass of every cross-collection pair ``(a, b)`` within each event."""
    a_off, ap, ae, aph, am, kind = _as_kinematics(a_pt, a_eta, a_phi, a_mass)
    b_off, bp, be, bph, bm, _ = _as_kinematics(b_pt, b_eta, b_phi, b_mass)
    out_off, out_vals = _ext.cross_pair_masses(a_off, ap, ae, aph, b_off, bp, be, bph, am, bm)
    return _wrap_jagged(out_off, out_vals, kind)


def cross_pair_masses_of(
    cartesian_table, a_pt, a_eta, a_phi, b_pt, b_eta, b_phi, a_mass=None, b_mass=None
):
    """Invariant masses for a pre-selected ``cartesian`` cross-collection index table."""
    poff, left, right, kind = _extract_jagged_record(cartesian_table, ("left", "right"))
    ap = _extract_backing_values(a_pt)
    ae = _extract_backing_values(a_eta)
    aph = _extract_backing_values(a_phi)
    am = _extract_backing_values(a_mass) if a_mass is not None else None
    bp = _extract_backing_values(b_pt)
    be = _extract_backing_values(b_eta)
    bph = _extract_backing_values(b_phi)
    bm = _extract_backing_values(b_mass) if b_mass is not None else None
    out_off, out_vals = _ext.cross_pair_masses_of(
        poff, left, right, ap, ae, aph, bp, be, bph, am, bm
    )
    return _wrap_jagged(out_off, out_vals, kind)


def ht(pt):
    """Scalar transverse momentum sum ``H_T = sum(pt)`` per event."""
    off, pt_v, kind = _as_jagged(pt)
    return _wrap_flat(_ext.ht(off, pt_v), kind)


def mht(pt, phi):
    """Missing hadronic transverse momentum ``-sum(p_T)`` per event as ``(px, py)``."""
    off, pt_v, kind = _as_jagged(pt)
    p_off, phi_v, _ = _as_jagged(phi)
    off, (pt_v, phi_v) = _align_jagged([(off, pt_v), (p_off, phi_v)], ["pt", "phi"])
    px, py = _ext.mht(off, pt_v, phi_v)
    return _wrap_transverse(px, py, kind)


def transverse_mass(pt1, phi1, pt2, phi2):
    """Transverse mass ``sqrt(2 * pt1 * pt2 * (1 - cos(delta_phi(phi1, phi2))))``."""
    if _is_jagged_input(pt1):
        off, p1, kind = _as_jagged(pt1)
        o2, ph1, _ = _as_jagged(phi1)
        o3, p2, _ = _as_jagged(pt2)
        o4, ph2, _ = _as_jagged(phi2)
        _check_same_offsets(off, o2, "phi1")
        _check_same_offsets(off, o3, "pt2")
        _check_same_offsets(off, o4, "phi2")
        out = _ext.transverse_mass(
            _extract_active(off, p1),
            _extract_active(o2, ph1),
            _extract_active(o3, p2),
            _extract_active(o4, ph2),
        )
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    p1, kind = _as_flat(pt1)
    ph1, _ = _as_flat(phi1)
    p2, _ = _as_flat(pt2)
    ph2, _ = _as_flat(phi2)
    return _wrap_flat(_ext.transverse_mass(p1, ph1, p2, ph2), kind)


def type1_met_shift(met_pt, met_phi, raw_pt, raw_phi, corr_pt, corr_phi):
    """CMS Type-1 MET propagation: ``MET_corr = MET_raw - (sum(p_T_corr) - sum(p_T_raw))``."""
    mp, kind_met = _as_flat(met_pt)
    mph, _ = _as_flat(met_phi)
    r_off, rp, kind_j = _as_jagged(raw_pt)
    r_poff, rph, _ = _as_jagged(raw_phi)
    r_off, (rp, rph) = _align_jagged([(r_off, rp), (r_poff, rph)], ["raw_pt", "raw_phi"])
    c_off, cp, _ = _as_jagged(corr_pt)
    c_poff, cph, _ = _as_jagged(corr_phi)
    c_off, (cp, cph) = _align_jagged([(c_off, cp), (c_poff, cph)], ["corr_pt", "corr_phi"])
    out_kind = kind_met if kind_met != "numpy" else kind_j
    px, py = _ext.type1_met_shift(mp, mph, r_off, rp, rph, c_off, cp, cph)
    return _wrap_transverse(px, py, out_kind)


def boost_to_rest_of(
    pt, eta, phi, mass, parent_pt, parent_eta, parent_phi, parent_mass=None
):
    """Batch 4-vector boost into the rest frame of ``parent`` (``vector``'s ``boostCM_of``).

    Supports:
    - flat 1-to-1 arrays (child and parent length ``N``) -> ``(px, py, pz, e)``
    - jagged children + flat per-event parent -> jagged ``(offsets, px, py, pz, e)``
    - matching jagged children + jagged parents -> jagged ``(offsets, px, py, pz, e)``
    """
    if _is_jagged_input(pt):
        off, pt_v, eta_v, phi_v, mass_v, kind = _as_kinematics(pt, eta, phi, mass)
        if _is_jagged_input(parent_pt):
            poff, ppt, peta, pphi, pmass, _ = _as_kinematics(
                parent_pt, parent_eta, parent_phi, parent_mass
            )
            _check_same_offsets(off, poff, "parent_pt")
            px, py, pz, e = _ext.boost_to_rest_of(
                _extract_active(off, pt_v),
                _extract_active(off, eta_v),
                _extract_active(off, phi_v),
                _extract_active(off, mass_v) if mass_v is not None else None,
                _extract_active(poff, ppt),
                _extract_active(poff, peta),
                _extract_active(poff, pphi),
                _extract_active(poff, pmass) if pmass is not None else None,
            )
            return _wrap_jagged_momenta(_normalize_offsets(off), px, py, pz, e, kind)
        ppt, _ = _as_flat(parent_pt)
        peta, _ = _as_flat(parent_eta)
        pphi, _ = _as_flat(parent_phi)
        pmass = _as_flat(parent_mass)[0] if parent_mass is not None else None
        out_off, px, py, pz, e = _ext.boost_to_rest_of_jagged(
            off, pt_v, eta_v, phi_v, mass_v, ppt, peta, pphi, pmass
        )
        return _wrap_jagged_momenta(out_off, px, py, pz, e, kind)
    pt_v, kind = _as_flat(pt)
    eta_v, _ = _as_flat(eta)
    phi_v, _ = _as_flat(phi)
    mass_v = _as_flat(mass)[0] if mass is not None else None
    ppt, _ = _as_flat(parent_pt)
    peta, _ = _as_flat(parent_eta)
    pphi, _ = _as_flat(parent_phi)
    pmass = _as_flat(parent_mass)[0] if parent_mass is not None else None
    px, py, pz, e = _ext.boost_to_rest_of(pt_v, eta_v, phi_v, mass_v, ppt, peta, pphi, pmass)
    return _wrap_momenta(px, py, pz, e, kind)


def boost_to_rest_of_cartesian(px, py, pz, e, parent_px, parent_py, parent_pz, parent_e):
    """Batch 4-vector boost of Cartesian ``(px, py, pz, e)`` into a Cartesian parent's rest frame."""
    cpx, kind = _as_flat(px)
    cpy, _ = _as_flat(py)
    cpz, _ = _as_flat(pz)
    ce, _ = _as_flat(e)
    ppx, _ = _as_flat(parent_px)
    ppy, _ = _as_flat(parent_py)
    ppz, _ = _as_flat(parent_pz)
    pe, _ = _as_flat(parent_e)
    ox, oy, oz, oe = _ext.boost_to_rest_of_cartesian(cpx, cpy, cpz, ce, ppx, ppy, ppz, pe)
    return _wrap_momenta(ox, oy, oz, oe, kind)


# ---------------------------------------------------------------------------
# Lists & Combinatorics
# ---------------------------------------------------------------------------


def counts(x):
    """Number of elements in each event's list (``ak.num(x, axis=1)``)."""
    off, kind = _as_offsets(x)
    return _wrap_flat(_ext.counts(off), kind)


def counts_to_offsets(counts_arr):
    """Builds jagged ``offsets`` (length ``len(counts) + 1``) from per-event counts."""
    c, kind = _as_flat(counts_arr)
    return _wrap_flat(_ext.counts_to_offsets(c), kind)


def filter(x, mask):
    """Filters elements of each event's list by a per-element boolean ``mask``."""
    off, vals, kind = _as_jagged(x)
    if _is_jagged_input(mask):
        m_off, m_vals, _ = _as_jagged(mask, default_empty_dtype=_np.bool_)
        _check_same_offsets(_normalize_offsets(off), _normalize_offsets(m_off), "mask")
        m_active = _extract_active(m_off, m_vals)
    else:
        m_active, _ = _as_flat(mask)
    out_off, out_vals = _ext.filter(off, vals, _np.asarray(m_active, dtype=_np.bool_))
    return _wrap_jagged(out_off, out_vals, kind)


def filter_events(x, event_mask):
    """Keeps entire events where ``event_mask`` is ``True``."""
    off, vals, kind = _as_jagged(x)
    m, _ = _as_flat(event_mask)
    out_off, out_vals = _ext.filter_events(off, vals, _np.asarray(m, dtype=_np.bool_))
    return _wrap_jagged(out_off, out_vals, kind)


def slice_prefix(x, max_len: int):
    """Keeps at most the first ``max_len`` elements of each event."""
    off, vals, kind = _as_jagged(x)
    out_off, out_vals = _ext.slice_prefix(off, vals, max_len)
    return _wrap_jagged(out_off, out_vals, kind)


def firsts(x):
    """First element of each event, or ``None`` for empty events (``ak.firsts``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.firsts(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def nth(x, k: int):
    """0-indexed ``k``-th element of each event, or ``None`` if the event has ``<= k`` elements."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.nth(off, vals, k)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def pad_none(x, target: int, clip: bool = False):
    """Pads each event's list to at least ``target`` entries with ``None`` (``ak.pad_none``)."""
    off, vals, kind = _as_jagged(x)
    out_off, out_vals, opt_idx = _ext.pad_none(off, vals, target, clip)
    return _wrap_jagged_option(out_off, out_vals, opt_idx, kind)


def argsort_asc(x):
    """Event-local permutation sorting each event in ascending order (stable, ``NaN`` first)."""
    off, vals, kind = _as_jagged(x)
    out_off, out_idx = _ext.argsort_asc(off, vals)
    return _wrap_jagged(out_off, out_idx, kind)


def argsort_desc(x):
    """Event-local permutation sorting each event in descending order (stable, ``NaN`` first)."""
    off, vals, kind = _as_jagged(x)
    out_off, out_idx = _ext.argsort_desc(off, vals)
    return _wrap_jagged(out_off, out_idx, kind)


def argsort(x, ascending: bool = True):
    """Event-local permutation sorting each event (ascending by default)."""
    return argsort_asc(x) if ascending else argsort_desc(x)


def sort_asc(x):
    """Sorts each event's list in ascending order (stable, ``NaN`` first, matching ``ak.sort``)."""
    off, vals, kind = _as_jagged(x)
    out_off, out_vals = _ext.sort_asc(off, vals)
    return _wrap_jagged(out_off, out_vals, kind)


def sort_desc(x):
    """Sorts each event's list in descending order (stable, ``NaN`` first, matching ``ak.sort``)."""
    off, vals, kind = _as_jagged(x)
    out_off, out_vals = _ext.sort_desc(off, vals)
    return _wrap_jagged(out_off, out_vals, kind)


def sort(x, ascending: bool = True):
    """Sorts each event's list (ascending by default)."""
    return sort_asc(x) if ascending else sort_desc(x)


def permute(x, order):
    """Reorders each event of ``x`` by an event-local index permutation from ``argsort``."""
    off, vals, kind = _as_jagged(x)
    ord_off, ord_idx, _ = _as_jagged(order, default_empty_dtype=_np.int64)
    out_off, out_vals = _ext.permute(off, vals, ord_off, ord_idx)
    return _wrap_jagged(out_off, out_vals, kind)


def take_indices(x_or_offsets, positions):
    """Converts jagged event-local ``positions`` into global indices into ``x``, or ``None`` if invalid."""
    off, _ = _as_offsets(x_or_offsets)
    poff, pos, kind = _as_jagged_index(positions)
    out_off, out_vals, opt_idx = _ext.take_indices(off, poff, pos)
    return _wrap_jagged_option(out_off, out_vals, opt_idx, kind)


def take_values(x, positions):
    """Fused gather of values from ``x`` at jagged event-local ``positions`` (negative/OOB -> ``None``)."""
    off, vals, kind = _as_jagged(x)
    poff, pos, _ = _as_jagged_index(positions)
    out_off, out_vals, opt_idx = _ext.take_values(off, vals, poff, pos)
    return _wrap_jagged_option(out_off, out_vals, opt_idx, kind)


def take_values_or(x, positions, fill):
    """Fused gather of values from ``x`` at jagged event-local ``positions``, using ``fill`` if missing."""
    off, vals, kind = _as_jagged(x)
    poff, pos, _ = _as_jagged_index(positions)
    out_off, out_vals = _ext.take_values_or(off, vals, poff, pos, fill)
    return _wrap_jagged(out_off, out_vals, kind)


def take_one(x, per_event_idx):
    """Gathers at most one element per event from ``x`` at ``per_event_idx`` (``None`` / negative -> ``None``)."""
    off, vals, kind = _as_jagged(x)
    idx, _ = _as_flat_index(per_event_idx)
    out_vals, opt_idx = _ext.take_one(off, vals, idx)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def join(arrays):
    """Concatenates jagged lists elementwise within each event (``ak.concatenate(arrays, axis=1)``)."""
    items = list(arrays)
    if not items:
        return _np.zeros(1, dtype=_np.int64), _np.empty(0, dtype=_np.float64)
    parsed = [_as_jagged(a) for a in items]
    kind = parsed[0][2]
    out_off, out_vals = _ext.join([(o, v) for o, v, _ in parsed])
    return _wrap_jagged(out_off, out_vals, kind)


def concat_events(chunks):
    """Stacks jagged chunks vertically along the event axis (``ak.concatenate(chunks, axis=0)``)."""
    items = list(chunks)
    if not items:
        return _np.zeros(1, dtype=_np.int64), _np.empty(0, dtype=_np.float64)
    parsed = [_as_jagged(a) for a in items]
    kind = parsed[0][2]
    out_off, out_vals = _ext.concat_events([(o, v) for o, v, _ in parsed])
    return _wrap_jagged(out_off, out_vals, kind)


def pairs(x_or_offsets):
    """Every unordered within-event pair ``(i < j)`` as global indices ``(first, second)``."""
    off, kind = _as_offsets(x_or_offsets)
    out_off, first, second = _ext.pairs(off)
    return _wrap_jagged_record(out_off, [first, second], ("first", "second"), PairsArrays, kind)


def pair_count(x_or_offsets) -> int:
    """Total number of unordered within-event pairs across all events."""
    off, _ = _as_offsets(x_or_offsets)
    return _ext.pair_count(off)


def triplets(x_or_offsets):
    """Every unordered within-event triplet ``(i < j < k)`` as global indices ``(first, second, third)``."""
    off, kind = _as_offsets(x_or_offsets)
    out_off, first, second, third = _ext.triplets(off)
    return _wrap_jagged_record(
        out_off, [first, second, third], ("first", "second", "third"), TripletsArrays, kind
    )


def triplet_count(x_or_offsets) -> int:
    """Total number of unordered within-event triplets across all events."""
    off, _ = _as_offsets(x_or_offsets)
    return _ext.triplet_count(off)


def cartesian(a_or_offsets, b_or_offsets):
    """Within-event Cartesian product of ``a`` and ``b`` as global indices ``(left, right)``."""
    a_off, kind = _as_offsets(a_or_offsets)
    b_off, _ = _as_offsets(b_or_offsets)
    out_off, left, right = _ext.cartesian(a_off, b_off)
    return _wrap_jagged_record(out_off, [left, right], ("left", "right"), CartesianArrays, kind)


def cartesian_count(a_or_offsets, b_or_offsets) -> int:
    """Total number of within-event Cartesian pairs across all events."""
    a_off, _ = _as_offsets(a_or_offsets)
    b_off, _ = _as_offsets(b_or_offsets)
    return _ext.cartesian_count(a_off, b_off)


def disjoint_pair_of_pairs(x_or_offsets):
    """Distinct 4-body disjoint pairings ``((a, b), (c, d))`` within each event (``3 * C(n, 4)``)."""
    off, kind = _as_offsets(x_or_offsets)
    out_off, a, b, c, d = _ext.disjoint_pair_of_pairs(off)
    return _wrap_jagged_record(
        out_off, [a, b, c, d], ("a", "b", "c", "d"), DisjointPairsArrays, kind
    )


def local_index(x_or_offsets):
    """0-based event-local indices ``[0, 1, ..., n-1]`` per event (``ak.local_index``)."""
    off, kind = _as_offsets(x_or_offsets)
    out_off, out_vals = _ext.local_index(off)
    return _wrap_jagged(out_off, out_vals, kind)


def broadcast_event(x_or_offsets, event_values):
    """Broadcasts one scalar per event across every element of that event's list."""
    off, kind = _as_offsets(x_or_offsets)
    ev, _ = _as_flat(event_values)
    out_off, out_vals = _ext.broadcast_event(off, ev)
    return _wrap_jagged(out_off, out_vals, kind)


def run_lengths(x):
    """Lengths of consecutive runs of equal elements within each event (``ak.run_lengths``)."""
    off, vals, kind = _as_jagged(x)
    out_off, out_vals = _ext.run_lengths(off, vals)
    return _wrap_jagged(out_off, out_vals, kind)


def clip(values, min_val: float, max_val: float):
    """Clamps ``values`` to ``[min_val, max_val]`` in 64-bit precision (matching ``np.clip``)."""
    if _is_jagged_input(values):
        off, vals, kind = _as_jagged(values)
        out = _ext.clip(_extract_active(off, vals), float(min_val), float(max_val))
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    vals, kind = _as_flat(values)
    return _wrap_flat(_ext.clip(vals, float(min_val), float(max_val)), kind)


def nan_to_num(
    values,
    nan: float = 0.0,
    posinf: float | None = None,
    neginf: float | None = None,
):
    """Replaces ``NaN``, ``+inf``, and ``-inf`` in 64-bit precision (matching ``np.nan_to_num``)."""
    hi = float(_np.finfo(_np.float64).max) if posinf is None else float(posinf)
    lo = float(_np.finfo(_np.float64).min) if neginf is None else float(neginf)
    if _is_jagged_input(values):
        off, vals, kind = _as_jagged(values)
        out = _ext.nan_to_num(_extract_active(off, vals), float(nan), hi, lo)
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    vals, kind = _as_flat(values)
    return _wrap_flat(_ext.nan_to_num(vals, float(nan), hi, lo), kind)


def distinct_parent(mother_idx, pdg_id):
    """Cycle-guarded ``GenPart`` walk to first ancestor with a different signed ``pdg_id``."""
    off, mom, kind = _as_jagged_index(mother_idx)
    poff, pdg, _ = _as_jagged(pdg_id, default_empty_dtype=_np.int32)
    off, (mom, pdg) = _align_jagged([(off, mom), (poff, pdg)], ["mother_idx", "pdg_id"])
    out_off, out_vals, opt_idx = _ext.distinct_parent(off, mom, pdg)
    return _wrap_jagged_option(out_off, out_vals, opt_idx, kind)


def has_ancestor(mother_idx, pdg_id, target_pdg: int, abs_pdg: bool = False):
    """Cycle-guarded ``GenPart`` walk testing whether any strict ancestor has ``pdg_id == target_pdg``."""
    off, mom, kind = _as_jagged_index(mother_idx)
    poff, pdg, _ = _as_jagged(pdg_id, default_empty_dtype=_np.int32)
    off, (mom, pdg) = _align_jagged([(off, mom), (poff, pdg)], ["mother_idx", "pdg_id"])
    out_off, out_vals = _ext.has_ancestor(off, mom, pdg, int(target_pdg), bool(abs_pdg))
    return _wrap_jagged(out_off, out_vals, kind)


def children(mother_idx):
    """Direct child event-local index lists for every ``GenPart`` (depth-2 jagged)."""
    off, mom, kind = _as_jagged_index(mother_idx)
    outer_off, inner_off, vals = _ext.children(off, mom)
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(outer_off),
                ak.contents.ListOffsetArray(
                    ak.index.Index64(inner_off), ak.contents.NumpyArray(vals)
                ),
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.LargeListArray.from_arrays(
            outer_off, pa.LargeListArray.from_arrays(inner_off, pa.array(vals))
        )
    return outer_off, inner_off, vals


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def sum(x):
    """Per-event sum (``f64`` for floats, exact ``i64`` for integers/booleans)."""
    off, vals, kind = _as_jagged(x)
    if vals.dtype == _np.bool_:
        return _wrap_flat(_ext.count_true(off, vals), kind)
    if _np.issubdtype(vals.dtype, _np.integer):
        return _wrap_flat(_ext.sum_int(off, vals), kind)
    return _wrap_flat(_ext.sum(off, vals), kind)


def sum_int(x):
    """Exact per-event integer sum accumulated in ``int64``."""
    off, vals, kind = _as_jagged(x, default_empty_dtype=_np.int64)
    return _wrap_flat(_ext.sum_int(off, vals), kind)


def prod(x):
    """Per-event product in ``float64`` (``1.0`` for empty events)."""
    off, vals, kind = _as_jagged(x)
    return _wrap_flat(_ext.prod(off, vals), kind)


def any(x):
    """Per-event logical OR (``False`` for empty events)."""
    off, vals, kind = _as_jagged(x, default_empty_dtype=_np.bool_)
    return _wrap_flat(_ext.any(off, _np.asarray(vals, dtype=_np.bool_)), kind)


def all(x):
    """Per-event logical AND (``True`` vacuously for empty events)."""
    off, vals, kind = _as_jagged(x, default_empty_dtype=_np.bool_)
    return _wrap_flat(_ext.all(off, _np.asarray(vals, dtype=_np.bool_)), kind)


def count_true(x):
    """Counts ``True`` entries per event."""
    off, vals, kind = _as_jagged(x, default_empty_dtype=_np.bool_)
    return _wrap_flat(_ext.count_true(off, _np.asarray(vals, dtype=_np.bool_)), kind)


def count_nonzero(x):
    """Counts non-zero entries per event (``NaN`` counts as non-zero)."""
    off, vals, kind = _as_jagged(x)
    return _wrap_flat(_ext.count_nonzero(off, vals), kind)


def min(x):
    """Per-event minimum (``None`` if empty; propagates ``NaN``, never leaks ``+inf``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.min(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def max(x):
    """Per-event maximum (``None`` if empty; propagates ``NaN``, never leaks ``-inf``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.max(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def nan_min(x):
    """Per-event minimum ignoring ``NaN`` (``None`` if empty or all-``NaN``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.nan_min(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def nan_max(x):
    """Per-event maximum ignoring ``NaN`` (``None`` if empty or all-``NaN``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.nan_max(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def argmin(x):
    """Event-local index of the minimum element per event (``None`` if empty)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.argmin(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def argmax(x):
    """Event-local index of the maximum element per event (``None`` if empty)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.argmax(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def nan_argmin(x):
    """Event-local index of the minimum non-``NaN`` element per event."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.nan_argmin(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def nan_argmax(x):
    """Event-local index of the maximum non-``NaN`` element per event."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.nan_argmax(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def mean(x):
    """Per-event arithmetic mean in ``float64`` (``None`` if empty)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.mean(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def var(x, ddof: int = 0):
    """Per-event numerically stable two-pass variance in ``float64`` (``None`` when ``n <= ddof``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.var(off, vals, int(ddof))
    return _wrap_option_1d(out_vals, opt_idx, kind)


def std(x, ddof: int = 0):
    """Per-event standard deviation ``sqrt(var)`` in ``float64`` (``None`` when ``n <= ddof``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.std(off, vals, int(ddof))
    return _wrap_option_1d(out_vals, opt_idx, kind)


def ptp(x):
    """Per-event peak-to-peak range ``max - min`` (``None`` if empty; propagates ``NaN``)."""
    off, vals, kind = _as_jagged(x)
    out_vals, opt_idx = _ext.ptp(off, vals)
    return _wrap_option_1d(out_vals, opt_idx, kind)


def cumsum(values):
    """Cumulative prefix sum in ``float64``."""
    vals, kind = _as_flat(values)
    return _wrap_flat(_ext.cumsum(vals), kind)


def diff(values):
    """First discrete difference ``values[i + 1] - values[i]`` in ``float64``."""
    vals, kind = _as_flat(values)
    return _wrap_flat(_ext.diff(vals), kind)


def isin(values, test):
    """Elementwise set membership test (matching ``np.isin``)."""
    tst, _ = _as_flat(test)
    if _is_jagged_input(values):
        off, vals, kind = _as_jagged(values)
        active = _extract_active(off, vals)
        out = _ext.isin(active, _np.asarray(tst, dtype=active.dtype))
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    vals, kind = _as_flat(values)
    return _wrap_flat(_ext.isin(vals, _np.asarray(tst, dtype=vals.dtype)), kind)


# ---------------------------------------------------------------------------
# Tables (delta R matching & cleaning)
# ---------------------------------------------------------------------------


def _as_pair_dirs(a_eta, a_phi, b_eta, b_phi):
    a_off, ae, kind = _as_jagged(a_eta)
    ap_off, ap, _ = _as_jagged(a_phi)
    a_off, (ae, ap) = _align_jagged([(a_off, ae), (ap_off, ap)], ["a_eta", "a_phi"])
    b_off, be, _ = _as_jagged(b_eta)
    bp_off, bp, _ = _as_jagged(b_phi)
    b_off, (be, bp) = _align_jagged([(b_off, be), (bp_off, bp)], ["b_eta", "b_phi"])
    return a_off, ae, ap, b_off, be, bp, kind


def nearest(a_eta, a_phi, b_eta, b_phi, max_dr: float | None = None):
    """Nearest ``b`` object in ``delta_r`` for each ``a`` object, optionally within ``max_dr``."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    if max_dr is None:
        out_off, idx, dr, opt_idx = _ext.nearest(a_off, ae, ap, b_off, be, bp)
    else:
        out_off, idx, dr, opt_idx = _ext.nearest_within(a_off, ae, ap, b_off, be, bp, float(max_dr))
    return _wrap_jagged_match(out_off, idx, dr, opt_idx, kind)


def nearest_within(a_eta, a_phi, b_eta, b_phi, max_dr: float):
    """Nearest ``b`` object with ``delta_r < max_dr`` for each ``a`` object."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, idx, dr, opt_idx = _ext.nearest_within(a_off, ae, ap, b_off, be, bp, float(max_dr))
    return _wrap_jagged_match(out_off, idx, dr, opt_idx, kind)


def farthest(a_eta, a_phi, b_eta, b_phi):
    """Farthest ``b`` object in ``delta_r`` for each ``a`` object."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, idx, dr, opt_idx = _ext.farthest(a_off, ae, ap, b_off, be, bp)
    return _wrap_jagged_match(out_off, idx, dr, opt_idx, kind)


def ranked_nearest(a_eta, a_phi, b_eta, b_phi, rank: int):
    """``rank``-th nearest ``b`` object (0-indexed) in ``delta_r`` for each ``a`` object."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, idx, dr, opt_idx = _ext.ranked_nearest(a_off, ae, ap, b_off, be, bp, int(rank))
    return _wrap_jagged_match(out_off, idx, dr, opt_idx, kind)


def ranked_farthest(a_eta, a_phi, b_eta, b_phi, rank: int):
    """``rank``-th farthest ``b`` object (0-indexed) in ``delta_r`` for each ``a`` object."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, idx, dr, opt_idx = _ext.ranked_farthest(a_off, ae, ap, b_off, be, bp, int(rank))
    return _wrap_jagged_match(out_off, idx, dr, opt_idx, kind)


def none_within_dr(a_eta, a_phi, b_eta, b_phi, max_dr: float):
    """``True`` for each ``a`` object having NO ``b`` object with ``delta_r < max_dr`` (overlap cleaning)."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, out_vals = _ext.none_within_dr(a_off, ae, ap, b_off, be, bp, float(max_dr))
    return _wrap_jagged(out_off, out_vals, kind)


def any_within_dr(a_eta, a_phi, b_eta, b_phi, max_dr: float):
    """``True`` for each ``a`` object having at least one ``b`` object with ``delta_r < max_dr``."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, out_vals = _ext.any_within_dr(a_off, ae, ap, b_off, be, bp, float(max_dr))
    return _wrap_jagged(out_off, out_vals, kind)


def count_within_dr(a_eta, a_phi, b_eta, b_phi, max_dr: float):
    """Counts ``b`` objects with ``delta_r < max_dr`` for each ``a`` object."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, out_vals = _ext.count_within_dr(a_off, ae, ap, b_off, be, bp, float(max_dr))
    return _wrap_jagged(out_off, out_vals, kind)


def min_dr(a_eta, a_phi, b_eta, b_phi):
    """Minimum ``delta_r`` to any ``b`` object for each ``a`` object (``None`` if ``b`` is empty)."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, out_vals, opt_idx = _ext.min_dr(a_off, ae, ap, b_off, be, bp)
    return _wrap_jagged_option(out_off, out_vals, opt_idx, kind)


def nearest_self(eta, phi):
    """Nearest other object within the same collection in ``delta_r``."""
    off, e, kind = _as_jagged(eta)
    p_off, p, _ = _as_jagged(phi)
    off, (e, p) = _align_jagged([(off, e), (p_off, p)], ["eta", "phi"])
    out_off, idx, dr, opt_idx = _ext.nearest_self(off, e, p)
    return _wrap_jagged_match(out_off, idx, dr, opt_idx, kind)


def match_unique(a_eta, a_phi, b_eta, b_phi, max_dr: float):
    """Greedy global-minimum-``delta_r`` 1-to-1 matching between ``a`` and ``b`` within ``max_dr``."""
    a_off, ae, ap, b_off, be, bp, kind = _as_pair_dirs(a_eta, a_phi, b_eta, b_phi)
    out_off, idx, dr, opt_idx = _ext.match_unique(a_off, ae, ap, b_off, be, bp, float(max_dr))
    return _wrap_jagged_match(out_off, idx, dr, opt_idx, kind)


# ---------------------------------------------------------------------------
# Bits (native i8..i64, u8..u64 widths, both flat and jagged)
# ---------------------------------------------------------------------------


def _apply_bits(values, fn, *args):
    if _is_jagged_input(values):
        off, vals, kind = _as_jagged(values, default_empty_dtype=_np.int64)
        out = fn(_extract_active(off, vals), *args)
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    vals, kind = _as_flat(values)
    return _wrap_flat(fn(vals, *args), kind)


def has_bit(values, bit: int):
    """Tests whether 0-indexed ``bit`` is set in each integer element."""
    return _apply_bits(values, _ext.has_bit, int(bit))


def has_all_bits(values, mask: int):
    """Tests ``(values & mask) == mask`` at native integer width."""
    return _apply_bits(values, _ext.has_all_bits, int(mask))


def has_any_bits(values, mask: int):
    """Tests ``(values & mask) != 0`` at native integer width."""
    return _apply_bits(values, _ext.has_any_bits, int(mask))


def extract_bits(values, shift: int, width: int):
    """Extracts an unsigned ``width``-bit field starting at ``shift`` from raw two's-complement bits."""
    return _apply_bits(values, _ext.extract_bits, int(shift), int(width))


def bit_and(values, mask: int):
    """Elementwise bitwise AND preserving native integer dtype."""
    return _apply_bits(values, _ext.bit_and, int(mask))


def bit_or(values, mask: int):
    """Elementwise bitwise OR preserving native integer dtype."""
    return _apply_bits(values, _ext.bit_or, int(mask))


def bit_xor(values, mask: int):
    """Elementwise bitwise XOR preserving native integer dtype."""
    return _apply_bits(values, _ext.bit_xor, int(mask))


def bit_not(values):
    """Elementwise bitwise NOT preserving native integer dtype."""
    return _apply_bits(values, _ext.bit_not)


def shift_left(values, places: int):
    """Elementwise logical left shift clamped to ``0`` when ``places >= bit_width``."""
    return _apply_bits(values, _ext.shift_left, int(places))


def shift_right(values, places: int):
    """Elementwise right shift (arithmetic for signed, logical for unsigned, clamped on overshift)."""
    return _apply_bits(values, _ext.shift_right, int(places))


def popcount(values):
    """Population count of set 1-bits in each integer's two's-complement bit representation."""
    return _apply_bits(values, _ext.popcount)


# ---------------------------------------------------------------------------
# Analysis bookkeeping (PackedSelection, Weights, LumiMask)
# ---------------------------------------------------------------------------


def _unpack_names(names) -> list[str]:
    if len(names) == 1 and not isinstance(names[0], str):
        return [str(n) for n in names[0]]
    return [str(n) for n in names]


class PackedSelection:
    """Bit-packed boolean event selection container supporting arbitrarily many named cuts."""

    def __init__(self, n_events: int):
        self._inner = _ext.PackedSelection(int(n_events))

    @property
    def n_events(self) -> int:
        return self._inner.n_events

    @property
    def names(self) -> list[str]:
        return self._inner.names

    def add(self, name: str, mask) -> None:
        arr, _ = _as_flat(mask)
        self._inner.add(name, _np.asarray(arr, dtype=_np.bool_))

    def all(self, *names) -> _np.ndarray:
        return self._inner.all(_unpack_names(names))

    def any(self, *names) -> _np.ndarray:
        return self._inner.any(_unpack_names(names))

    def all_false(self, *names) -> _np.ndarray:
        return self._inner.all_false(_unpack_names(names))

    def require(self, reqs=None, **kwargs) -> _np.ndarray:
        pairs_list: list[tuple[str, bool]] = []
        if reqs is not None:
            if isinstance(reqs, dict):
                pairs_list.extend((str(k), bool(v)) for k, v in reqs.items())
            else:
                pairs_list.extend((str(k), bool(v)) for k, v in reqs)
        pairs_list.extend((str(k), bool(v)) for k, v in kwargs.items())
        return self._inner.require(pairs_list)

    def cutflow(self, names, weights=None) -> list[CutflowStep]:
        w = _as_flat(weights)[0] if weights is not None else None
        return [CutflowStep(*step) for step in self._inner.cutflow(list(names), w)]

    def n_minus_one(self, names, weights=None) -> list[CutflowStep]:
        w = _as_flat(weights)[0] if weights is not None else None
        return [CutflowStep(*step) for step in self._inner.n_minus_one(list(names), w)]

    def __repr__(self) -> str:
        return repr(self._inner)


class Weights:
    """Multiplicative event-weight and systematic-variation tracker (Coffea ``Weights`` semantics)."""

    def __init__(self, n_events: int):
        self._inner = _ext.Weights(int(n_events))

    @property
    def n_events(self) -> int:
        return self._inner.n_events

    @property
    def variations(self) -> list[str]:
        return self._inner.variations

    def add_nominal(self, name: str, weight) -> None:
        w, _ = _as_flat(weight)
        self._inner.add_nominal(name, w)

    def add(
        self,
        name: str,
        weight,
        weight_up=None,
        weight_down=None,
        *,
        shift: bool = False,
    ) -> None:
        w, _ = _as_flat(weight)
        wu = _as_flat(weight_up)[0] if weight_up is not None else None
        wd = _as_flat(weight_down)[0] if weight_down is not None else None
        self._inner.add(name, w, wu, wd, shift)

    def add_shift(self, name: str, weight, shift_up, shift_down) -> None:
        w, _ = _as_flat(weight)
        su, _ = _as_flat(shift_up)
        sd, _ = _as_flat(shift_down)
        self._inner.add_shift(name, w, su, sd)

    def weight(self, modifier: str | None = None) -> _np.ndarray:
        return self._inner.weight(modifier)

    def partial_weight(self, include=None, exclude=None) -> _np.ndarray:
        inc = list(include) if include is not None else None
        exc = list(exclude) if exclude is not None else None
        return self._inner.partial_weight(inc, exc)

    def stats(self, modifier: str | None = None) -> WeightStats:
        return WeightStats(*self._inner.stats(modifier))

    def __repr__(self) -> str:
        return repr(self._inner)


def _golden_json_to_ranges(data: dict) -> list[tuple[int, int, int]]:
    ranges: list[tuple[int, int, int]] = []
    for run_str, intervals in data.items():
        run = int(run_str)
        for start, end in intervals:
            ranges.append((run, int(start), int(end)))
    return ranges


class LumiMask:
    """CMS Golden JSON certified ``(run, luminosityBlock)`` interval filter."""

    def __init__(self, ranges):
        if isinstance(ranges, (str, _os.PathLike)):
            with open(ranges, "r", encoding="utf-8") as fh:
                ranges = _golden_json_to_ranges(_json.load(fh))
        elif isinstance(ranges, dict):
            ranges = _golden_json_to_ranges(ranges)
        else:
            ranges = [(int(r), int(s), int(e)) for r, s, e in ranges]
        self._inner = _ext.LumiMask(ranges)

    @classmethod
    def from_ranges(cls, ranges) -> LumiMask:
        return cls(ranges)

    @classmethod
    def from_json(cls, path_or_dict) -> LumiMask:
        return cls(path_or_dict)

    def contains(self, run: int, lumi: int) -> bool:
        return self._inner.contains(int(run), int(lumi))

    def mask(self, runs, lumis):
        r, kind = _as_flat(runs)
        l, _ = _as_flat(lumis)
        return _wrap_flat(self._inner.mask(r, l), kind)

    def __call__(self, runs, lumis):
        return self.mask(runs, lumis)

    def __repr__(self) -> str:
        return repr(self._inner)


# ---------------------------------------------------------------------------
# Histograms & bin search
# ---------------------------------------------------------------------------


def searchsorted_left(edges, values):
    """Insertion indices in sorted ``edges`` placing equal values on the left (``np.searchsorted``)."""
    e, _ = _as_flat(edges)
    if _is_jagged_input(values):
        off, vals, kind = _as_jagged(values)
        out = _ext.searchsorted_left(e, _extract_active(off, vals))
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    vals, kind = _as_flat(values)
    return _wrap_flat(_ext.searchsorted_left(e, vals), kind)


def searchsorted_right(edges, values):
    """Insertion indices in sorted ``edges`` placing equal values on the right (``np.searchsorted``)."""
    e, _ = _as_flat(edges)
    if _is_jagged_input(values):
        off, vals, kind = _as_jagged(values)
        out = _ext.searchsorted_right(e, _extract_active(off, vals))
        return _wrap_jagged(_normalize_offsets(off), out, kind)
    vals, kind = _as_flat(values)
    return _wrap_flat(_ext.searchsorted_right(e, vals), kind)


def fill_1d_regular(bins: int, lower: float, upper: float, values, counts=None) -> _np.ndarray:
    """Fills a 1D regular-axis ``flow=True`` count buffer of length ``bins + 2``."""
    v, _ = _as_flat(values)
    return _ext.fill_1d_regular(int(bins), float(lower), float(upper), v, counts)


def fill_1d_variable(edges, values, counts=None) -> _np.ndarray:
    """Fills a 1D variable-axis ``flow=True`` count buffer of length ``len(edges) + 1``."""
    e, _ = _as_flat(edges)
    v, _ = _as_flat(values)
    return _ext.fill_1d_variable(e, v, counts)


def fill_weighted_1d_regular(
    bins: int, lower: float, upper: float, values, weights, sumw=None, sumw2=None
) -> tuple[_np.ndarray, _np.ndarray]:
    """Fills 1D regular-axis ``flow=True`` weighted ``(sumw, sumw2)`` buffers of length ``bins + 2``."""
    v, _ = _as_flat(values)
    w, _ = _as_flat(weights)
    return _ext.fill_weighted_1d_regular(int(bins), float(lower), float(upper), v, w, sumw, sumw2)


def fill_weighted_1d_variable(
    edges, values, weights, sumw=None, sumw2=None
) -> tuple[_np.ndarray, _np.ndarray]:
    """Fills 1D variable-axis ``flow=True`` weighted ``(sumw, sumw2)`` buffers."""
    e, _ = _as_flat(edges)
    v, _ = _as_flat(values)
    w, _ = _as_flat(weights)
    return _ext.fill_weighted_1d_variable(e, v, w, sumw, sumw2)


def fill_multi_weight_1d_regular(
    bins: int, lower: float, upper: float, values, weights
) -> tuple[_np.ndarray, _np.ndarray]:
    """Bins ``values`` once on a 1D regular axis and accumulates ``K`` systematic weight columns."""
    v, _ = _as_flat(values)
    if isinstance(weights, _np.ndarray) and weights.ndim == 2:
        w_list = [weights[k] for k in range(weights.shape[0])]
    else:
        w_list = [_as_flat(w)[0] for w in weights]
    return _ext.fill_multi_weight_1d_regular(int(bins), float(lower), float(upper), v, w_list)


def fill_multi_weight_1d_variable(
    edges, values, weights
) -> tuple[_np.ndarray, _np.ndarray]:
    """Bins ``values`` once on a 1D variable axis and accumulates ``K`` systematic weight columns."""
    e, _ = _as_flat(edges)
    v, _ = _as_flat(values)
    if isinstance(weights, _np.ndarray) and weights.ndim == 2:
        w_list = [weights[k] for k in range(weights.shape[0])]
    else:
        w_list = [_as_flat(w)[0] for w in weights]
    return _ext.fill_multi_weight_1d_variable(e, v, w_list)


def fill_weighted_2d_regular(
    x_bins: int,
    x_low: float,
    x_up: float,
    y_bins: int,
    y_low: float,
    y_up: float,
    x,
    y,
    weights=None,
    sumw=None,
    sumw2=None,
) -> tuple[_np.ndarray, _np.ndarray]:
    """Fills 2D regular-axis ``flow=True`` buffers of shape ``(x_bins + 2, y_bins + 2)``."""
    xv, _ = _as_flat(x)
    yv, _ = _as_flat(y)
    wv = _as_flat(weights)[0] if weights is not None else None
    return _ext.fill_weighted_2d_regular(
        int(x_bins),
        float(x_low),
        float(x_up),
        int(y_bins),
        float(y_low),
        float(y_up),
        xv,
        yv,
        wv,
        sumw,
        sumw2,
    )


def fill_weighted_2d_variable(
    x_edges, y_edges, x, y, weights=None, sumw=None, sumw2=None
) -> tuple[_np.ndarray, _np.ndarray]:
    """Fills 2D variable-axis ``flow=True`` buffers of shape ``(len(x_edges)+1, len(y_edges)+1)``."""
    xe, _ = _as_flat(x_edges)
    ye, _ = _as_flat(y_edges)
    xv, _ = _as_flat(x)
    yv, _ = _as_flat(y)
    wv = _as_flat(weights)[0] if weights is not None else None
    return _ext.fill_weighted_2d_variable(xe, ye, xv, yv, wv, sumw, sumw2)


__all__ = [
    "__version__",
    # NamedTuple containers
    "MomentumArrays",
    "JaggedMomentumArrays",
    "TransverseArrays",
    "MatchArrays",
    "PairsArrays",
    "TripletsArrays",
    "CartesianArrays",
    "DisjointPairsArrays",
    "CutflowStep",
    "WeightStats",
    # Interop helpers
    "to_awkward",
    "to_arrow",
    # Angles
    "delta_phi",
    "delta_eta",
    "delta_r",
    "delta_r2",
    "delta_rapidity_phi",
    "delta_rapidity_phi2",
    "delta_phi_to_event",
    "delta_r_to_event",
    "delta_r2_to_event",
    # Vectors
    "sum_per_event",
    "mass_per_event",
    "pair_masses",
    "pair_sums",
    "pair_masses_of",
    "pair_sums_of",
    "triplet_masses",
    "triplet_masses_of",
    "triplet_sums_of",
    "cross_pair_masses",
    "cross_pair_masses_of",
    "ht",
    "mht",
    "transverse_mass",
    "type1_met_shift",
    "boost_to_rest_of",
    "boost_to_rest_of_cartesian",
    # Lists & combinatorics
    "counts",
    "counts_to_offsets",
    "filter",
    "filter_events",
    "slice_prefix",
    "firsts",
    "nth",
    "pad_none",
    "argsort",
    "argsort_asc",
    "argsort_desc",
    "sort",
    "sort_asc",
    "sort_desc",
    "permute",
    "take_indices",
    "take_values",
    "take_values_or",
    "take_one",
    "join",
    "concat_events",
    "pairs",
    "pair_count",
    "triplets",
    "triplet_count",
    "cartesian",
    "cartesian_count",
    "disjoint_pair_of_pairs",
    "local_index",
    "broadcast_event",
    "run_lengths",
    "clip",
    "nan_to_num",
    "distinct_parent",
    "has_ancestor",
    "children",
    # Reductions
    "sum",
    "sum_int",
    "prod",
    "any",
    "all",
    "count_true",
    "count_nonzero",
    "min",
    "max",
    "nan_min",
    "nan_max",
    "argmin",
    "argmax",
    "nan_argmin",
    "nan_argmax",
    "mean",
    "var",
    "std",
    "ptp",
    "cumsum",
    "diff",
    "isin",
    # Tables
    "nearest",
    "nearest_within",
    "farthest",
    "ranked_nearest",
    "ranked_farthest",
    "none_within_dr",
    "any_within_dr",
    "count_within_dr",
    "min_dr",
    "nearest_self",
    "match_unique",
    # Bits
    "has_bit",
    "has_all_bits",
    "has_any_bits",
    "extract_bits",
    "bit_and",
    "bit_or",
    "bit_xor",
    "bit_not",
    "shift_left",
    "shift_right",
    "popcount",
    # Analysis & hist
    "PackedSelection",
    "Weights",
    "LumiMask",
    "searchsorted_left",
    "searchsorted_right",
    "fill_1d_regular",
    "fill_1d_variable",
    "fill_weighted_1d_regular",
    "fill_weighted_1d_variable",
    "fill_multi_weight_1d_regular",
    "fill_multi_weight_1d_variable",
    "fill_weighted_2d_regular",
    "fill_weighted_2d_variable",
]
