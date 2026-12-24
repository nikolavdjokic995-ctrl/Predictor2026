"""Allocation policies recorded in MDR-VER47 (D3, D4). Research layer; Core LP unchanged.

backstop_suitability: S = (1-delta)*S_primary + delta*S_fallback, renormalised.
 - Cells with primary support keep their primary ranking (delta far below any
   meaningful primary score step) and ties among equal primary scores are
   broken by the fallback score (secondary criterion).
 - Cells without primary support become feasible only when primary support
   cannot satisfy the CTMC quotas; every such change is counted as a
   backstop allocation by the hindcast (dict key 'primary_support').
"""
import numpy as np

DELTA = 1e-6


def backstop_suitability(S_primary, S_fallback, mask, *, delta=DELTA):
    Sp = np.asarray(S_primary, dtype=np.float64); Sf = np.asarray(S_fallback, dtype=np.float64)
    if Sp.shape != Sf.shape or Sp.ndim != 3 or Sp.shape[1:] != mask.shape:
        raise ValueError('Primary and fallback suitability must have shape K×H×W')
    if not 0 < delta < 1e-3:
        raise ValueError('delta must be small and positive')
    for S in (Sp, Sf):
        if not np.allclose(S[:, mask].sum(0), 1.0, atol=1e-9) or (S[:, mask] < 0).any():
            raise ValueError('Inputs must be normalised suitability stacks')
    if (Sf[:, mask] <= 0).any():
        raise ValueError('Fallback must be strictly positive on the domain')
    S = (1 - delta) * Sp + delta * Sf
    S = np.where(mask, S, 0.0)
    S = S / np.where(mask, S.sum(0, keepdims=True), 1.0)
    return {'S': S, 'primary_support': Sp > 0, 'delta': delta}
