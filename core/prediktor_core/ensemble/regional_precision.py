"""Research: mean of predeclared bounded map summaries in a frozen finite pool.
No predictive coverage, no missing-map replacement, no production stopping change.
Known per-member bounds must be valid for every potential map and fixed before sampling.
"""
import numpy as np
from prediktor_core.ensemble.adaptive import _prob


def _radius(n,N,alpha):
    # Serfling with fixed sample size, or the identity with the uniform complement.
    # Choose tighter deterministically based only on sizes, not observed data.
    if n==N:return 0.
    def h(m):return np.sqrt((1-(m-1)/N)*np.log(2/alpha)/(2*m))
    return min(h(n),(N-n)/n*h(N-n))


def regional_mean_precision(lower,upper,ids,values,*,alpha,looks,tolerance):
    """IDs are zero-based pool positions, uniform ordered sample without replacement.
    One family across all columns, fixed looks, and both stochastic intervals.
    The caller must freeze bounds, columns, tolerance, looks and permutation externally.
    Tolerance is absolute (fraction of regional area / normalized score).
    """
    L=np.asarray(lower,float);U=np.asarray(upper,float);x=np.asarray(values,float);ids=np.asarray(ids)
    alpha=_prob(alpha,'alpha');tol=_prob(tolerance,'tolerance')
    if L.ndim!=2 or not all(L.shape) or U.shape!=L.shape or not np.isfinite(L).all() or not np.isfinite(U).all() or np.any((L<0)|(U>1)|(L>U)):
        raise ValueError('Invalid frozen bounds')
    N,d=L.shape
    if type(looks)!=tuple or not looks or any(type(i)!=int or not 1<=i<=N for i in looks) or any(a>=b for a,b in zip(looks,looks[1:])):raise ValueError('Invalid looks')
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids) not in looks or np.any(ids<0) or np.any(ids>=N) or len(np.unique(ids))!=len(ids):raise ValueError('Invalid sample IDs')
    n=len(ids)
    if x.shape!=(n,d) or np.isinf(x).any():raise ValueError('Invalid sample values')
    if np.any(np.isfinite(x)&((x<L[ids]-1e-12)|(x>U[ids]+1e-12))):raise ValueError('Observed value violates frozen bound')
    if not np.isfinite(x).all():return dict(status='UNRESOLVED_DRAWS',passed=False,n=n,N=N)
    # Bounds and observations can differ by rounding at machine precision.
    # Expand deterministic limits by this explicit tolerance except at census.
    a=alpha/(2*d*len(looks));h=_radius(n,N,a);center=x.mean(0)
    aux=(L+U)/2;diff=x-aux[ids];adjusted=aux.mean(0)+diff.mean(0)
    raw_range=U.max(0)-L.min(0);res_range=(U-L).max(0)
    unseen=np.ones(N,bool);unseen[ids]=False
    dlo=(x.sum(0)+L[unseen].sum(0))/N;dhi=(x.sum(0)+U[unseen].sum(0))/N
    if n<N:dlo=np.maximum(0,dlo-1e-12);dhi=np.minimum(1,dhi+1e-12)
    raw_lo=np.maximum(dlo,center-h*raw_range-1e-12);raw_hi=np.minimum(dhi,center+h*raw_range+1e-12)
    adj_lo=np.maximum(dlo,adjusted-h*res_range-1e-12);adj_hi=np.minimum(dhi,adjusted+h*res_range+1e-12)
    lo=np.maximum(raw_lo,adj_lo);hi=np.minimum(raw_hi,adj_hi)
    if n==N:lo=hi=raw_lo=raw_hi=adj_lo=adj_hi=center
    # An empty intersection signals a failed confidence event or invalid assumptions.
    if np.any(lo>hi):return dict(status='UNRESOLVED_INTERVAL',passed=False,n=n,N=N)
    estimate=(lo+hi)/2;error=(hi-lo)/2
    # Midpoint estimator is NOT asserted unbiased. It minimizes worst-case error
    # within the simultaneous interval, which is the target of this diagnostic.
    passed=bool(np.max(error)<=tol)
    return dict(n=n,N=N,alpha_per_interval=a,scope='finite pool mean only',status='PRECISION_MET' if passed else 'BUDGET_EXHAUSTED' if n==looks[-1] else 'CONTINUE',passed=passed,estimate=estimate,lower=lo,upper=hi,max_error=float(error.max()),sample_mean_max_error=float(np.max(np.maximum(abs(center-lo),abs(center-hi)))),adjusted_mean_max_error=float(np.max(np.maximum(abs(adjusted-lo),abs(adjusted-hi)))),sample_mean=center,adjusted_mean=adjusted,raw_lower=raw_lo,raw_upper=raw_hi,adjusted_lower=adj_lo,adjusted_upper=adj_hi,deterministic_lower=dlo,deterministic_upper=dhi,unit_range_radius=_radius(n,N,alpha/(d*len(looks))))
