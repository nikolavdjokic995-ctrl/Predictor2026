"""CTMC numerical contracts (Master v1.0 §§3.1–3.3, 8.7)."""
import numpy as np
from scipy.linalg import expm
from prediktor_core.common.exceptions import NumericalError,InvariantViolationError
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import integer,I64


def validate_history(counts,durations):
    C=np.asarray(counts); t=np.asarray(durations,dtype=float)
    if C.ndim!=3 or C.shape[0]<1 or C.shape[1]<1 or C.shape[1]!=C.shape[2] or C.dtype.kind not in 'iu' or np.any(C<0):raise InvariantViolationError('Expected nonnegative integer R×K×K counts')
    if t.shape!=(len(C),) or not np.isfinite(t).all() or np.any(t<=0):raise InvariantViolationError('Invalid durations')
    totals=[sum(map(int,c.ravel())) for c in C]
    if min(totals)<=0 or len(set(totals))!=1 or sum(totals)>I64.max:raise InvariantViolationError('History requires a common nonempty domain and Int64 counts')
    return C.astype(np.int64),t


def transition_counts(maps,mask,K):
    K=integer(K,'K');m=np.asarray(mask);maps=tuple(np.asarray(a) for a in maps)
    if K<1 or K*K>I64.max or len(maps)<2 or m.dtype!=bool or m.ndim!=2 or not m.any():raise InvariantViolationError('Invalid history mask/classes')
    for a in maps:
        if a.shape!=m.shape or a.dtype.kind not in 'iu' or np.any(a[m]<0) or np.any(a[m]>=K):raise InvariantViolationError('Invalid historical class index')
    return np.stack([np.bincount(a[m].astype(np.int64)*K+b[m].astype(np.int64),minlength=K*K).reshape(K,K) for a,b in zip(maps,maps[1:])]).astype(np.int64)


def generator_from_rates(rates,K):
    K=integer(K,'K');x=np.asarray(rates,dtype=float)
    if K<1 or x.shape!=(K*(K-1),) or not np.isfinite(x).all() or np.any(x<0):raise NumericalError('Invalid off-diagonal rates')
    Q=np.zeros((K,K));Q[~np.eye(K,dtype=bool)]=x
    with np.errstate(over="ignore",invalid="ignore"):
        np.fill_diagonal(Q,-Q.sum(axis=1))
    if not np.isfinite(Q).all():raise NumericalError('Nonfinite generator')
    return Q


def validate_generator(Q):
    Q=np.asarray(Q,dtype=float)
    if Q.ndim!=2 or Q.shape[0]<1 or Q.shape[0]!=Q.shape[1] or not np.isfinite(Q).all():raise NumericalError('Invalid generator shape/value')
    off=Q.copy();np.fill_diagonal(off,0)
    with np.errstate(over="ignore",invalid="ignore"):
        sums=off.sum(axis=1)
    if not np.isfinite(sums).all() or np.any(off<0) or np.any(Q.diagonal()>0) or not np.allclose(Q.diagonal(),-sums,rtol=1e-14,atol=0):raise NumericalError('Invalid generator rates/row sums')
    return Q


def probability_matrix(Q,t,*,correct=False,profile=REFERENCE_PROFILE):
    return _probability_matrix_validated(validate_generator(Q),t,correct=correct,profile=profile)


def _probability_matrix_validated(Q,t,*,correct=False,profile=REFERENCE_PROFILE):
    """Internal path: Q has passed validate_generator in the current call."""
    t=float(t)
    if not np.isfinite(t) or t<0:raise NumericalError('Invalid projection horizon')
    if t==0:return np.eye(len(Q),dtype=np.float64)
    with np.errstate(over="ignore",invalid="ignore",under="ignore"):
        A=Q*t
        if not np.isfinite(A).all():raise NumericalError("Nonfinite scaled generator")
        try:P=expm(A)
        except (np.linalg.LinAlgError,ValueError,OverflowError,FloatingPointError) as exc:
            raise NumericalError("Matrix exponential failed") from exc
    if not np.isfinite(P).all() or np.any(P < -profile.probability_bound_tol) or np.any(P>1+profile.probability_bound_tol) or np.any(abs(P.sum(axis=1)-1)>profile.probability_sum_tol):raise NumericalError('Invalid matrix exponential probabilities')
    if correct:
        P=np.clip(P,0,1);P/=P.sum(axis=1,keepdims=True)
    return P


def initial_rates(counts,durations):
    C,t=validate_history(counts,durations);K=C.shape[1];off=~np.eye(K,dtype=bool)
    total=C.sum(axis=0,dtype=np.int64).astype(float)
    with np.errstate(over="ignore",invalid="ignore",divide="ignore",under="ignore"):
        E=np.einsum('ri,r->i',C.sum(axis=2,dtype=np.int64),t)
        denom=(K-1)*E.sum() if K>1 else 1.
        if not np.isfinite(E).all() or not np.isfinite(denom) or denom<=0:
            raise NumericalError('Initial exposure outside finite numerical range')
        q=np.divide(total,E[:,None],out=np.zeros_like(total),where=E[:,None]>0)[off]
        change=float(total[off].sum());ref=change/denom if K>1 else 0.
        starts=(q,.5*q+.05*ref,2*q+.05*ref)
    if not all(np.isfinite(x).all() for x in starts):raise NumericalError('Initial rates outside finite numerical range')
    return starts
