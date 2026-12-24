"""Strict input contracts for reference FLUS; no corrections of spatial inputs."""
import numpy as np
from prediktor_core.common.exceptions import InvariantViolationError,NumericalError
from prediktor_core.common.types import integer


def require_mask(mask):
    m=np.asarray(mask)
    if m.dtype!=bool or m.ndim!=2 or not m.any() or int(m.sum())>2**31-1:raise InvariantViolationError('Expected nonempty 2D Bool mask, N <= Int32 max')
    return m


def require_map(a,m,K,*,preserve_storage=False):
    K=integer(K,'class count')
    if K<1:raise InvariantViolationError('Empty class axis')
    a=np.asarray(a)
    if a.shape!=m.shape or a.dtype.kind not in 'iu' or np.any(a[m]<0) or np.any(a[m]>=K) or np.any(a[~m]!=-1):raise InvariantViolationError('Invalid internal map')
    # Only read-only aggregate consumers opt into narrow signed storage.
    # Simulation and arithmetic callers retain the original Int64 contract.
    if preserve_storage and a.dtype.kind=='i':return a
    return a.astype(np.int64,copy=False)


def require_suitability(S,m,K):
    S=np.asarray(S)
    if S.dtype.kind not in 'iuf':raise NumericalError('RF suitability must be real numeric')
    S=S.astype(np.float64,copy=False)
    if S.shape!=(K,*m.shape) or not np.isfinite(S[:,m]).all() or np.any(S[:,m]<0) or np.any(S[:,m]>1) or np.any(abs(S[:,m].sum(axis=0)-1)>1e-10):raise NumericalError('Invalid RF suitability')
    return S


def hard_allowed(initial,mask,K,no_change=None,destination_masks=(),transition_allowed=None):
    m=require_mask(mask);K=integer(K,'K');a=require_map(initial,m,K);allowed=np.zeros((K,*m.shape),bool)
    trans=np.ones((K,K),bool) if transition_allowed is None else np.asarray(transition_allowed)
    if trans.shape!=(K,K) or trans.dtype!=bool or not trans.diagonal().all():raise InvariantViolationError('Invalid transition restrictions')
    fixed=np.zeros_like(m) if no_change is None else np.asarray(no_change)
    if fixed.shape!=m.shape or fixed.dtype!=bool:raise InvariantViolationError('Invalid no-change mask')
    for k in range(K):allowed[k,m]=trans[a[m],k]&~fixed[m]
    for k,d in destination_masks:
        k=integer(k,'destination class');d=np.asarray(d)
        if not 0<=k<K or d.shape!=m.shape or d.dtype!=bool:raise InvariantViolationError('Invalid destination restriction')
        allowed[k,d]=False
    for k in range(K):allowed[k,m&(a==k)]=True
    return allowed


def require_quotas(quotas,N):
    q=np.asarray(quotas)
    if q.ndim!=1 or not len(q) or q.dtype.kind not in 'iu' or np.any(q<0) or sum(map(int,q))!=N:raise InvariantViolationError('Invalid quota axis or total')
    return q.astype(np.int64,copy=False)
