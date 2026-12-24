"""Research-only bounds on regional endpoint summaries under global integer quotas.
No RF/hard support restrictions are used: bounds are sharp for the relaxed
assignment problem, outer bounds for any supported allocation. Region bounds
are marginal, not jointly attainable. No probabilistic coverage claim.
"""
import numpy as np
from prediktor_core.common.types import I64


def _inputs(quotas, region_counts):
    q=np.asarray(quotas); r=np.asarray(region_counts)
    if q.ndim!=2 or not len(q) or q.shape[0]!=q.shape[1] or q.dtype.kind not in 'iu' or r.ndim!=2 or not len(r) or r.shape[1]!=len(q) or r.dtype.kind not in 'iu' or np.any(q<0) or np.any(r<0):
        raise ValueError('Expected nonnegative integer KxK quotas and RxK region origin counts')
    n=sum(map(int,q.ravel()))
    if not 0<n<=I64.max or any(int(x)>n for x in r.ravel()):raise ValueError('Invalid total')
    q=q.astype(np.int64);r=r.astype(np.int64);a=q.sum(1)
    if np.any(r>a) or np.any(r.sum(1)==0):raise ValueError('Region must be a nonempty subset of origin population')
    return q,r,a


def regional_class_bounds(quotas, region_counts):
    """Return lower/upper counts and homogeneous exchangeable quota reference.
    For origin i, region r with m cells and global destination quota q_ij,
    max(0,m-(a_i-q_ij)) <= regional count <= min(m,q_ij).
    Summing independent origin rows gives sharp marginal bounds.
    """
    q,r,a=_inputs(quotas,region_counts)
    lo=np.maximum(0,r[:,:,None]-(a[:,None]-q)[None,:,:]).sum(1)
    hi=np.minimum(r[:,:,None],q[None,:,:]).sum(1)
    ref=r@np.divide(q,a[:,None],out=np.zeros_like(q,dtype=float),where=a[:,None]>0)
    return lo,hi,ref


def regional_score_bounds(quotas, region_counts, scores):
    """Sharp min/max regional mean of fixed destination-class scores in [0,1].
    Greedy fills each origin's regional slots from lowest/highest score quotas.
    NOT appropriate for spatially varying scores (e.g. soil-specific CN).
    """
    q,r,a=_inputs(quotas,region_counts); w=np.asarray(scores,float)
    if w.ndim!=1 or w.shape!=(len(q),) or not np.isfinite(w).all() or np.any((w<0)|(w>1)):raise ValueError('Invalid class score vector')
    def extremum(order):
        remaining=r.copy(); value=np.zeros(len(r))
        for j in order:
            take=np.minimum(remaining,q[:,j]);value+=take.sum(1)*w[j];remaining-=take
        if remaining.any():raise ArithmeticError('Region slots not filled')
        return value/r.sum(1)
    order=np.argsort(w,kind='stable');p=np.divide(q,a[:,None],out=np.zeros_like(q,dtype=float),where=a[:,None]>0)
    return extremum(order),extremum(order[::-1]),(r@p@w)/r.sum(1)
