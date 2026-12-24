"""VER20 research candidate, not an integrated stopping policy.
Anytime-valid bounded-mean intervals via fixed mixtures of nonnegative capital
processes; fixed-look order statistic quantiles. All support bounds must be
known independently of the sampled draws. No predictive coverage claim.
"""
import numpy as np
from scipy.special import logsumexp
from .adaptive import PrecisionPlan, quantile_bounds
from prediktor_core.common.exceptions import IntegrityError

PROTOCOL = 'm13-betting-precision-research-v20'
# Frozen grid/weights; no data-dependent selection or tuning.
BET = (1., .5, .125, .03125, .0078125)
WEIGHT = (.5, .125, .125, .125, .125)


def endpoint_upper_bounds(origin_counts, horizons):
    """Global class, row-major endpoint, changed fraction order per horizon.
    Endpoint fraction X_ij <= origin_count_i / N (not conditional probability).
    Round the upper bounds outward by a small absolute numerical allowance.
    """
    a=np.asarray(origin_counts)
    if a.ndim!=1 or not len(a) or a.dtype.kind not in 'iu' or np.any(a<0) or type(horizons)!=int or horizons<1:
        raise IntegrityError('Invalid frozen origin counts or horizon count')
    n=sum(map(int,a))
    if n<=0:raise IntegrityError('Empty frozen origin')
    k=len(a);u=np.array([min(1.,int(x)/n+1e-12) if x else 0. for x in a])
    return np.tile(np.r_[np.ones(k),np.repeat(u,k),1.],horizons)


def _log_capital(x,m):
    """Log mixture for the positive direction, m strictly inside (0,1).
    Each factor is (1-c)+c*x/m, nonnegative and decreasing in m.
    Computed with logs to avoid product under/overflow.
    """
    logs=[]
    with np.errstate(divide='ignore',invalid='raise',over='raise'):
        for c,w in zip(BET,WEIGHT):
            if c==1.:v=np.log(x)-np.log(m)
            else:v=np.log((1-c)*m+c*x)-np.log(m)
            logs.append(np.log(w)+v.sum(axis=0))
    return logsumexp(np.array(logs),axis=0)


def _lower(x,alpha):
    """Conservative bisection endpoint; retain rejected side of bracket.
    0 is always a safe lower endpoint for all-zero samples. At the sample
    mean each component product is <=1 by AM-GM, so it is not rejected.
    """
    mu=x.mean(axis=0);out=np.zeros_like(mu);active=np.flatnonzero(mu>0)
    target=-np.log(alpha)+1e-10  # numerical guard, not formal interval arithmetic
    for start in range(0,len(active),64):
        ids=active[start:start+64];v=x[:,ids];l=np.zeros(len(ids));r=mu[ids].copy()
        for _ in range(32):
            m=(l+r)/2
            reject=_log_capital(v,m)>target
            l=np.where(reject,m,l);r=np.where(reject,r,m)
        out[ids]=l
    return out


def betting_quantity_precision(values,plan,upper):
    """Same attempted IID prefix, same mean/quantile tolerances as legacy.
    Mean gets 1/3 of Q alpha split across columns and two directions, with
    Ville's inequality over all times. Two quantiles keep fixed-look budgets.
    All columns (even deterministic ones) retain their allocation of alpha.
    """
    if not isinstance(plan,PrecisionPlan):raise IntegrityError('Invalid plan')
    a=np.asarray(values,float);u=np.asarray(upper,float)
    if a.ndim!=2 or a.shape[1]<1 or len(a) not in plan.looks or u.shape!=(a.shape[1],) or not np.isfinite(u).all() or np.any((u<0)|(u>1)):
        raise IntegrityError('Invalid bounded quantity look or frozen support')
    n,d=a.shape;finite=np.isfinite(a);valid=finite.all(1)
    if np.isinf(a).any() or np.any((a<0)&finite) or np.any((a>u)&finite):raise IntegrityError('Quantity outside declared support')
    r=dict(protocol=PROTOCOL,n=n,valid=int(valid.sum()),scope='IID attempted model draws; known frozen support; numerical only',status='UNRESOLVED_DRAWS',passed=False)
    if not valid.all():return r
    z=np.divide(a,u,out=np.zeros_like(a),where=u>0)
    side=plan.alpha/(6*d);qa=plan.alpha/(3*d*len(plan.looks))
    lo=_lower(z,side)*u;hi=(1-_lower(1-z,side))*u
    mu=a.mean(0);lo=np.minimum(lo,mu);hi=np.maximum(hi,mu)
    err=np.maximum(mu-lo,hi-mu);qr=[];qmax=0.
    for q in (.025,.975):
        l,h=quantile_bounds(z,q,qa);l*=u;h*=u
        v=np.quantile(a,q,axis=0,method='inverted_cdf');e=float(np.maximum(v-l,h-v).max());qmax=max(qmax,e)
        qr.append(dict(q=q,estimate=v.tolist(),lower=l.tolist(),upper=h.tolist(),max_error=e))
    passed=bool(err.max()<=plan.area_tol and qmax<=plan.quantile_tol)
    return dict(r,status='PRECISION_MET' if passed else 'BUDGET_EXHAUSTED' if n==plan.looks[-1] else 'CONTINUE',passed=passed,mean=mu.tolist(),mean_lower=lo.tolist(),mean_upper=hi.tolist(),mean_max_error=float(err.max()),quantiles=qr,quantile_max_error=qmax,alpha_per_mean_side=side,alpha_per_quantile_look=qa,upper=u.tolist())
