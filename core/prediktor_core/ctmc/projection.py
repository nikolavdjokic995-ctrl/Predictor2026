from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.types import integer,immutable_array,I64
from prediktor_core.common.exceptions import NumericalError
from prediktor_core.rng.streams import quota_permutation
from .generator import probability_matrix,validate_generator

@dataclass(frozen=True,eq=False)
class CTMCProjection:
    horizon:float
    transition_probabilities:np.ndarray
    fractions:np.ndarray
    expected_endpoint_counts:np.ndarray


def project(Q,origin_counts,horizon,*,profile=REFERENCE_PROFILE):
    Q=validate_generator(Q);a=np.asarray(origin_counts);K=len(Q)
    if a.shape!=(K,) or a.dtype.kind not in 'iu' or np.any(a<0):raise NumericalError('Invalid origin counts')
    N=sum(map(int,a))
    if not 0<N<=I64.max:raise NumericalError('Invalid origin count total')
    P=probability_matrix(Q,horizon,correct=True,profile=profile);f=(a.astype(np.float64)/N)@P
    if not np.isfinite(f).all() or np.any(f<0) or abs(f.sum()-1)>profile.probability_sum_tol:raise NumericalError("Invalid projected fractions")
    return CTMCProjection(float(horizon),immutable_array(P),immutable_array(f),immutable_array(a[:,None]*P))


def largest_remainder(fractions,n,registry):
    n=integer(n,'N');a=np.asarray(fractions,dtype=np.float64)
    if not 0<n<=I64.max or a.shape!=(registry.size,) or not np.isfinite(a).all() or np.any(a<0) or abs(a.sum()-1)>1e-10:raise NumericalError('Invalid fractions or quota total')
    a=[Fraction.from_float(float(x)) for x in a];s=sum(a);x=[n*v/s for v in a];q=[v.numerator//v.denominator for v in x];r=n-sum(q)
    rank={int(k):i for i,k in enumerate(quota_permutation(registry))}
    order=sorted(range(len(q)),key=lambda k:(-(x[k]-q[k]),rank[k]))
    for k in order[:r]:q[k]+=1
    if sum(q)!=n or any(abs(v-w)>=1 for v,w in zip(q,x)):raise NumericalError('Quota conservation failed')
    return immutable_array(np.asarray(q,dtype=np.int64))
