"""Exact zero-support witness for likelihood-flat generator rows.
Research only; no rounding, pruning, prior, or changes to the solver.
This is a sufficient witness for a given candidate, not a global test of MLE
existence, uniqueness, or practical identifiability.
"""
from dataclasses import dataclass
import numpy as np
from .generator import validate_generator

@dataclass(frozen=True)
class ReachabilityDiagnostic:
    observed_origins: tuple[int, ...]
    reachable: tuple[int, ...]
    unreachable: tuple[int, ...]
    unobserved_origins_but_reachable: tuple[int, ...]
    projection_mass_unreachable: int | None


def diagnose_reachability(counts, generator, projection_origin=None):
    """From observed initial rows, take transitive closure of strictly positive rates.

    In ordering R,U, Q has blocks [[A,0],[B,D]]. The rows of exp(tQ)
    corresponding to R equal [exp(tA),0] regardless of valid B,D.
    For any finite-likelihood candidate, arbitrary changes to rows U leave
    the observed likelihood unchanged. If projection mass on U is positive,
    projections can depend on the otherwise unconstrained rows. Tiny positive
    rates are not treated as zero. Does not certify finite likelihood.
    """
    Q=validate_generator(generator); k=len(Q); C=np.asarray(counts)
    if C.ndim!=3 or not len(C) or C.shape[1:]!=(k,k) or C.dtype.kind not in 'iuf' or not np.isfinite(C).all() or np.any(C<0) or not np.any(C>0):
        raise ValueError('Expected nonempty nonnegative finite history counts')
    observed=np.any(C>0,axis=(0,2)); reachable=observed.copy(); adj=Q>0
    for _ in range(k):
        new=reachable|adj[reachable].any(axis=0)
        if np.array_equal(new,reachable):break
        reachable=new
    # Finite likelihood requires reachability for every observed origin/destination
    # pair, not just from the union of observed origins. The old union-only
    # check missed incompatible transitions into a different observed class.
    closure=adj.copy(); np.fill_diagonal(closure,True)
    for j in range(k): closure |= closure[:,j,None] & closure[None,j,:]
    if np.any(np.any(C>0,axis=0) & ~closure):
        raise ValueError('Observed destination unreachable from its origin; incompatible candidate')
    u=~reachable; mass=None
    if projection_origin is not None:
        a=np.asarray(projection_origin)
        if a.shape!=(k,) or a.dtype.kind not in 'iu' or np.any(a<0) or not np.any(a>0):raise ValueError('Expected nonempty nonnegative integer projection counts')
        mass=sum(map(int,a[u]))
    ids=lambda m:tuple(map(int,np.flatnonzero(m)))
    return ReachabilityDiagnostic(ids(observed),ids(reachable),ids(u),ids(reachable&~observed),mass)
