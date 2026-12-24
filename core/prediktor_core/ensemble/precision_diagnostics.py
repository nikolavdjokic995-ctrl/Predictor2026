"""VER3 research diagnostics. No change to I6 stopping rule.
Fixed finite pool, uniform ordered sample without replacement, binary events.
RMS is across predeclared coordinates, not across independent cells.
"""
import numpy as np
from prediktor_core.ensemble.adaptive import hypergeom_bounds,_prob
from prediktor_core.common.exceptions import IntegrityError

PROTOCOL='m13-precision-diagnostics-v1'

def finite_pool_rms(count,n,N,alpha):
    """Unbiased estimate of design MSE (not RMS); finite-population bounds.
    alpha is allocated externally across looks and groups. No per-cell guarantee.
    Requires complete sample, no missing/failed maps or post-hoc coordinate selection.
    """
    c=np.asarray(count);alpha=_prob(alpha,'alpha')
    if type(n)!=int or type(N)!=int or not 1<=n<=N or c.size==0 or c.dtype.kind not in 'iu' or np.any((c<0)|(c>n)):raise IntegrityError('Invalid finite-pool count')
    p=c.astype(float)/n
    if n==N:return dict(protocol=PROTOCOL,n=n,N=N,mse_estimate=0.,rms_plugin=0.,design_rmse_upper=0.,markov_upper=0.,martingale_upper=0.,rms_upper=0.,alpha=alpha)
    # Var(p_hat)= (N-n)/(n*(N-1))*p_pop*(1-p_pop).
    # E[sample variance] = finite population variance with divisor N-1.
    mse=float((N-n)/(N*(n-1))*np.mean(p*(1-p))) if n>1 else None
    design=np.sqrt((N-n)/(4*n*(N-1)))
    markov=design/np.sqrt(alpha)
    # Reveal a uniform ordered subset. Conditional expected RMS changes
    # by at most (N-n)/(n*(N-i)) at reveal i (couple completions by a swap).
    # Conditional Hoeffding gives a one-sided bound with sum of ranges^2.
    # Convexity of x^-2 gives sum_{j=a}^{N-1} j^-2 <= n/((a-.5)*(N-.5)).
    def range_sum(m):
        a=N-m
        return (a/m)*(a/(a-.5))/(N-.5)
    var_proxy=min(range_sum(n),((N-n)/n)**2*range_sum(N-n))
    martingale=design+np.sqrt(-.5*np.log(alpha)*var_proxy)
    # Both stochastic radii depend only on frozen n,N,alpha. Select their
    # smaller one deterministically, not by looking at the sample.
    # deterministic coordinatewise bound from all unobserved binary values.
    deterministic=(N-n)/N*np.sqrt(np.mean(np.maximum(p,1-p)**2))
    return dict(protocol=PROTOCOL,n=n,N=N,mse_estimate=mse,rms_plugin=None if mse is None else float(np.sqrt(mse)),design_rmse_upper=float(design),markov_upper=float(min(markov,deterministic)),martingale_upper=float(min(martingale,deterministic)),rms_upper=float(min(markov,martingale,deterministic)),alpha=alpha)

def pointwise_radius(count,n,N,alpha):
    """Per-coordinate coverage only; no joint confidence for all coordinates."""
    c=np.asarray(count);lo,hi=hypergeom_bounds(c,n,N,alpha);p=c/n;return np.maximum(p-lo,hi-p)
