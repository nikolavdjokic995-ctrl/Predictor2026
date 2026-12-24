"""I6 numerical precision only: fixed-look simultaneous bounds.
Quantity draws: IID conditional on fitted inputs. Spatial draws: a uniform
ordered sample without replacement from a frozen feasible pool of potential maps.
No claim of real-world predictive coverage.
"""
from dataclasses import dataclass
from math import log,sqrt
import numpy as np
from scipy.stats import binom,hypergeom
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.flus.contracts import require_map,require_mask

PROTOCOL='m13-adaptive-precision-v1'

def _prob(x,name):
    if isinstance(x,(bool,np.bool_)) or not np.isscalar(x) or not np.isfinite(x) or not 0<float(x)<1:raise IntegrityError('Invalid '+name)
    return float(x)

@dataclass(frozen=True)
class PrecisionPlan:
    looks:tuple
    alpha:float=.05
    area_tol:float=.01
    quantile_tol:float=.03
    map_tol:float=.05
    feature_tol:float=.03
    def __post_init__(self):
        if type(self.looks)!=tuple or not self.looks or any(type(n)!=int or n<1 for n in self.looks) or any(a>=b for a,b in zip(self.looks,self.looks[1:])):raise IntegrityError('Invalid fixed looks')
        for k in ('alpha','area_tol','quantile_tol','map_tol','feature_tol'):_prob(getattr(self,k),k)
    def to_dict(self):return dict(looks=list(self.looks),**{k:float(getattr(self,k)) for k in ('alpha','area_tol','quantile_tol','map_tol','feature_tol')})

def hoeffding(n,alpha,population=None):
    if type(n)!=int or n<1 or (population is not None and (type(population)!=int or population<n)):raise IntegrityError('Invalid sample size')
    alpha=_prob(alpha,'alpha')
    if n==population:return 0.
    rho=1. if population is None else 1-(n-1)/population
    return min(1.,sqrt(rho*log(2/alpha)/(2*n)))

def quantile_bounds(a,q,alpha):
    """Order-statistic bracket for the generalized inverse CDF on [0,1].
    With ties, tails are bounded conservatively using P(X<Q)<=q<=P(X<=Q).
    """
    a=np.sort(np.asarray(a,float),axis=0);n=len(a);q=_prob(q,'q');alpha=_prob(alpha,'alpha')
    if n<1 or not np.isfinite(a).all() or np.any((a<0)|(a>1)):raise IntegrityError('Invalid bounded observations')
    k=int(binom.ppf(alpha/2,n,q));l=int(binom.isf(alpha/2,n,q))+1
    return (np.zeros(a.shape[1:]) if k==0 else a[k-1],np.ones(a.shape[1:]) if l>n else a[l-1])

def quantity_precision(values,plan):
    """Rows are consecutive attempted draws; failed/unknown rows = NaN.
    Columns = predeclared horizon/class quantities in fractions [0,1].
    Do not silently filter failed draws, or certify conditional inference here.
    """
    a=np.asarray(values,float)
    if a.ndim!=2 or a.shape[1]<1 or len(a) not in plan.looks:raise IntegrityError('Not a planned quantity look')
    n,d=a.shape;valid=np.isfinite(a).all(1)
    if np.any(np.isinf(a)) or np.any((a[np.isfinite(a)]<0)|(a[np.isfinite(a)]>1)):raise IntegrityError('Invalid fractions')
    r={'n':n,'valid':int(valid.sum()),'scope':'IID model draws, unconditional on feasibility; no predictive coverage','status':'UNRESOLVED_DRAWS','passed':False}
    if not valid.all():return r
    # One family: mean plus two quantiles, every column and every planned look.
    alpha=plan.alpha/(len(plan.looks)*d*3)
    # Split the mean's error budget between Hoeffding and two-sided
    # empirical Bernstein (Maurer-Pontil). Taking the tighter is then valid.
    h=hoeffding(n,alpha/2)
    if n>1:
        t=log(8/alpha)
        eb=np.sqrt(2*a.var(0,ddof=1)*t/n)+7*t/(3*(n-1))
        h=np.minimum(h,eb)
    mu=a.mean(0);lo=np.maximum(0,mu-h);hi=np.minimum(1,mu+h)
    er=np.maximum(mu-lo,hi-mu);qr=[];qmax=0.
    for q in (.025,.975):
        low,high=quantile_bounds(a,q,alpha);v=np.quantile(a,q,axis=0,method='inverted_cdf');err=np.maximum(v-low,high-v);qmax=max(qmax,float(err.max()));qr.append(dict(q=q,estimate=v.tolist(),lower=low.tolist(),upper=high.tolist(),max_error=float(err.max())))
    passed=bool(er.max()<=plan.area_tol and qmax<=plan.quantile_tol)
    return dict(r,status='PRECISION_MET' if passed else 'BUDGET_EXHAUSTED' if n==plan.looks[-1] else 'CONTINUE',passed=passed,mean=mu.tolist(),mean_lower=lo.tolist(),mean_upper=hi.tolist(),mean_max_error=float(er.max()),quantiles=qr,quantile_max_error=qmax,alpha_per_statistic=alpha)

def adaptive_quantity(sample,dimensions,plan):
    """Isolated serial driver; sample(b) returns a predeclared vector of
    fractions or None for a failed draw. This does not modify I4 ledger plans.
    The full attempted prefix is returned for audit and downstream reuse.
    """
    if type(dimensions)!=int or dimensions<1:raise IntegrityError('Invalid quantity dimension')
    rows=[];reports=[]
    for n in plan.looks:
        for b in range(len(rows)+1,n+1):
            v=sample(b)
            a=np.full(dimensions,np.nan) if v is None else np.asarray(v,float)
            if a.shape!=(dimensions,):raise IntegrityError('Changed quantity dimension')
            rows.append(a.copy())
        r=quantity_precision(rows,plan);reports.append(r)
        if r['passed']:break
    return np.asarray(rows),reports


def hypergeom_bounds(count,n,N,alpha):
    """Exact conservative equal-tailed finite-population binomial-count analogue.
    Invert Hypergeom(N,M,n) tests for unknown integer M. Only unique observed
    counts are evaluated, so millions of cells do not imply millions of inversions.
    """
    c=np.asarray(count);alpha=_prob(alpha,'alpha')
    if type(n)!=int or type(N)!=int or not 1<=n<=N or not np.issubdtype(c.dtype,np.integer) or np.any((c<0)|(c>n)):raise IntegrityError('Invalid population count')
    if n==N:return c/n,c/n
    # Counts are bounded integers. For large raster counters and moderate n,
    # a dense presence/lookup table avoids sorting millions of coordinates
    # and materializing an inverse index. The inverted tails are unchanged.
    dense=n<=1_000_000 and n+1<=c.size
    if dense:
        present=np.zeros(n+1,dtype=bool);present[c]=True
        v=np.flatnonzero(present).astype(np.int64,copy=False)
    else:
        vals,inv=np.unique(c,return_inverse=True);v=vals.astype(np.int64)
    L=v.copy();U=v+N-n
    # Monotone upper tail: lowest M with P_M(X>=c)>=alpha/2.
    while np.any(L<U):
        m=(L+U)//2;tail=hypergeom.sf(v-1,N,m,n)
        if not np.isfinite(tail).all():raise IntegrityError('Hypergeometric failure')
        ok=tail>=alpha/2
        U=np.where(ok,m,U);L=np.where(ok,L,m+1)
    low=L.copy();L=v.copy();U=v+N-n
    while np.any(L<U):
        m=(L+U+1)//2;tail=hypergeom.cdf(v,N,m,n)
        if not np.isfinite(tail).all():raise IntegrityError('Hypergeometric failure')
        ok=tail>=alpha/2;L=np.where(ok,m,L);U=np.where(ok,U,m-1)
    if dense:
        lower=np.empty(n+1,float);upper=np.empty(n+1,float)
        lower[v]=low/N;upper[v]=L/N
        return lower[c],upper[c]
    return (low[inv].reshape(c.shape)/N,L[inv].reshape(c.shape)/N)

class SpatialCounter:
    """Accumulate maps for one horizon; masks and categorical codes are explicit.
    Feature means: unlike-class edge fraction and changed-changed edge fraction
    in each cardinal direction. Empty edge sets are omitted, not treated as zero.
    """
    def __init__(self,initial,mask,k):
        self.mask=require_mask(mask);self.initial=require_map(initial,self.mask,k);self.k=k;self.n=0
        self.origin=self.initial[self.mask];self.count=np.zeros((k,len(self.origin)),np.int64);self.index=np.arange(len(self.origin));self.features={}
        for name,m in [('vertical',self.mask[1:]&self.mask[:-1]),('horizontal',self.mask[:,1:]&self.mask[:,:-1])]:
            if m.any():self.features[name]=[m,np.zeros(2)]
    @property
    def dimensions(self):return (self.k+1)*len(self.origin)+2*len(self.features)
    def add(self,a):
        a=require_map(a,self.mask,self.k,preserve_storage=True);self.count[a[self.mask],self.index]+=1;self.n+=1;change=(a!=self.initial)
        for name,(m,s) in self.features.items():
            if name=='vertical':d=a[1:]!=a[:-1];c=change[1:]&change[:-1]
            else:d=a[:,1:]!=a[:,:-1];c=change[:,1:]&change[:,:-1]
            s+=np.array([d[m].mean(),c[m].mean()])
    def report(self,N,alpha,plan,feature_alpha=None):
        n=self.n
        if not 1<=n<=N or not np.all(self.count.sum(0)==n):raise IntegrityError('Incomplete counter')
        # Change count is derived from the same map draws, not independent.
        c=np.concatenate((self.count,(n-self.count[self.origin,self.index])[None,:]));p=c/n
        low,high=hypergeom_bounds(c,n,N,alpha);err=np.maximum(p-low,high-p)
        h=hoeffding(n,alpha if feature_alpha is None else feature_alpha,N);f={};fmax=0.
        for name,(_,s) in self.features.items():
            v=s/n;lo=np.maximum(v-h,s/N);hi=np.minimum(v+h,(s+N-n)/N);e=np.maximum(v-lo,hi-v);fmax=max(fmax,float(e.max()));f[name]=dict(estimate=v.tolist(),lower=lo.tolist(),upper=hi.tolist())
        maperr=float(err.max());return {'n':n,'pool':N,'class_max_error':err[:-1].max(1).tolist(),'change_max_error':float(err[-1].max()),'map_max_error':maperr,'feature_max_error':fmax,'features':f,'passed':bool(maperr<=plan.map_tol and fmax<=plan.feature_tol)}
