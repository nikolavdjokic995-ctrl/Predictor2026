"""Research-only sensitivity to unresolved bounded draws; no imputation or CI."""
import math
import operator
from fractions import Fraction
import numpy as np

def completion_bounds(values, planned, probabilities=(.025,.975)):
    """Sharp componentwise bounds over hypothetical completions in [0,1].
    First axis is valid draws. Failed estimators may be undefined; this does
    not assign values to them or establish statistical coverage.
    """
    if isinstance(planned,(bool,np.bool_)): raise ValueError('Invalid budget')
    N=operator.index(planned); x=np.asarray(values,dtype=float)
    if x.ndim<1 or N<1 or len(x)>N or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError('Expected bounded finite draws and valid budget')
    ps=tuple(Fraction(str(p)) for p in probabilities)
    if not ps or any(p<=0 or p>1 for p in ps): raise ValueError('Expected probabilities in (0,1]')
    n=len(x);m=N-n;a=np.sort(x,axis=0);zero=np.zeros(x.shape[1:]);one=np.ones(x.shape[1:]);lo=[];hi=[];qc=[]
    for p in ps:
        k=math.ceil(p*N);lo.append(zero if k<=m else a[k-m-1]);hi.append(one if k>n else a[k-1])
        if n:qc.append(a[math.ceil(p*n)-1])
    return dict(planned=N,valid=n,unresolved=m,probabilities=[float(p) for p in ps],mean_lower=x.sum(axis=0)/N,mean_upper=(x.sum(axis=0)+m)/N,quantile_lower=np.stack(lo),quantile_upper=np.stack(hi),conditional_mean=x.mean(axis=0) if n else None,conditional_quantiles=np.stack(qc) if n else None)
