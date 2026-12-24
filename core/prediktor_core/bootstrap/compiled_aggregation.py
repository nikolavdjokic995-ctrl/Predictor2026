"""Experimental optional integer aggregation kernel (R10B4).

Only called after sample_history has validated weights and the Int64 bound.
No production dependency or default dispatch change. No fastmath or parallel
reductions; all arithmetic is exact signed Int64 for valid block tables.
"""
import numpy as np


def _kernel(weights, rows):
    out = np.zeros(rows.shape[1], dtype=np.int64)
    for g in range(rows.shape[0]):
        w = weights[g]
        if w != 0:
            for j in range(rows.shape[1]):
                out[j] += w * np.int64(rows[g, j])
    return out


_compiled = None


def aggregate_compiled(weights, counts):
    """Explicit experimental dispatch; lazy dependency, no disk JIT cache."""
    global _compiled
    if _compiled is None:
        from numba import njit
        _compiled = njit(cache=False, fastmath=False)(_kernel)
    rows = counts.reshape(counts.shape[0], -1)
    return _compiled(weights, rows).reshape(counts.shape[1:])


def check_backend():
    """Fail explicitly before admitting a run if optional JIT is unusable."""
    from prediktor_core.common.exceptions import ResourceError
    try:
        import numba, llvmlite
        result = aggregate_compiled(np.array([2, 0], dtype=np.int64),
                                    np.array([[[[3]]], [[[5]]]], dtype=np.uint8))
        if result.dtype != np.int64 or result.shape != (1, 1, 1) or int(result[0, 0, 0]) != 6:
            raise RuntimeError("Unexpected JIT smoke result")
    except Exception as exc:
        raise ResourceError(f"Optional Numba bootstrap backend unavailable: {exc}") from exc
    return {"numba_version":numba.__version__, "llvmlite_version":llvmlite.__version__}
