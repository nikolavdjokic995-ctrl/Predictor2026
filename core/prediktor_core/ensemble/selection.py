"""Selection diagnostics and hypothetical completion bounds (Master §6.24–6.25).

All quantities are conditional on explicit sets of terminal IDs. Bounds are
mathematical envelopes, not imputation, confidence intervals or feasible maps.
"""
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.types import integer
from prediktor_core.flus import require_mask
from .quantities import fractions


def _scalar_vector(values):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=1 or not np.isfinite(x).all():
        raise IntegrityError('Expected finite scalar vector')
    return x


def cdf_distance(a,b):
    """Exact empirical sup distance at the union of support points; no KS test."""
    a=np.sort(_scalar_vector(a));b=np.sort(_scalar_vector(b))
    if not len(a) or not len(b):return None
    x=np.union1d(a,b)
    # Integer numerator avoids floating cancellation, even for tied samples.
    n=len(a);m=len(b)
    if n*m<=np.iinfo(np.int64).max:
        d=np.abs(np.searchsorted(a,x,side='right').astype(np.int64)*m-np.searchsorted(b,x,side='right').astype(np.int64)*n)
        return int(d.max())/(n*m)
    return max(abs(int(i)*m-int(j)*n) for i,j in zip(np.searchsorted(a,x,side='right'),np.searchsorted(b,x,side='right')))/(n*m)


def hypothetical_scalar_bounds(values,planned,lower=0.,upper=1.):
    """Sharp individual bounds with m arbitrary missing scalars in [lower,upper].

    Type 1 ranks computed as integers (1/40, 1/2, 39/40); no interpolation.
    Even n=0 permits a hypothetical envelope, but no conditional estimate.
    """
    B=integer(planned,'planned IDs');x=np.sort(_scalar_vector(values));n=len(x)
    lo=float(lower);hi=float(upper)
    if B<1 or n>B or not np.isfinite([lo,hi]).all() or lo>hi or np.any(x<lo) or np.any(x>hi):raise IntegrityError('Invalid hypothetical support or count')
    m=B-n
    def rank_bounds(r):
        return [lo if r<=m else float(x[r-m-1]),float(x[r-1]) if r<=n else hi]
    mean=float(x.mean()) if n else None
    return {'planned':B,'known':n,'missing':m,'support':[lo,hi],
            'conditional_mean':mean,
            'mean':[lo,hi] if not n else [float(n/B*mean+m/B*lo),float(n/B*mean+m/B*hi)],
            'quantile_lower':rank_bounds((B+39)//40),'median':rank_bounds((B+1)//2),'quantile_upper':rank_bounds((39*B+39)//40)}


def categorical_robustness(counts,mask,planned,valid):
    """Fraction of cells with unique mode guaranteed for all hypothetical completions.

    No spatial bound rasters are returned. For K=1, the sole class is robust
    when at least one valid map exists. Without maps the statistic is N/A.
    """
    m=require_mask(mask);B=integer(planned,'planned IDs');n=integer(valid,'valid maps');a=np.asarray(counts)
    if not 0<n<=B<=np.iinfo(np.int64).max or a.ndim!=3 or a.shape[1:]!=m.shape or a.shape[0]<1 or a.dtype.kind not in 'iu':raise IntegrityError('Invalid categorical counts')
    N=int(m.sum());missing=B-n;robust=0
    for r in range(0,m.shape[0],128):
        sl=slice(r,r+128);v=m[sl];z=a[:,sl]
        if np.any(z<0) or np.any(z>n) or np.any(z[:,~v]!=0):raise IntegrityError('Invalid categorical counts')
        x=z[:,v].astype(np.int64)
        if x.shape[0]*n<=np.iinfo(np.int64).max:ok=np.all(x.sum(0)==n)
        else:ok=all(sum(map(int,z))==n for z in x.T)
        if not ok:raise IntegrityError('Categorical counts fail conservation')
        if x.shape[0]==1:robust+=int(v.sum())
        else:
            top=np.partition(x,-2,axis=0)[-2:];robust+=int(np.count_nonzero(top[1]-top[0]>missing))
    # C/B <= P_full <= (C+m)/B; report aggregate extrema/width only.
    # For K=1 every hypothetical class must be that same class.
    return {'planned':B,'valid':n,'missing':missing,'domain_cells':N,'robust_cells':robust,'robust_fraction':robust/N,
            'probability_bound_width':0. if x.shape[0]==1 else missing/B}


def selection_products(per_id,validity,spatial,mask,class_codes):
    """Known Q without L, exact-only diagnostics and full-B hypothetical bounds."""
    from .products import distribution
    from .quantities import covariance
    K=len(class_codes);B=validity['planned'];sets={k:set(v) for k,v in validity['sets'].items()}
    rows={r['realization']:r for r in per_id};Q=sets['Q'];L=sets['L'];E=sets['E'];X=Q-L
    if len(rows)!=len(per_id) or len(rows)!=B or not Q<=rows.keys() or not E<=L<=Q:raise IntegrityError('Selection requires a complete ID ledger')
    N=int(require_mask(mask).sum())
    if K<1:raise IntegrityError('Empty class axis')
    def q(ids):return np.asarray([fractions(rows[i]['ctmc_fractions'],K) for i in sorted(ids)],float).reshape(-1,K)
    def actual(ids):return np.asarray([rows[i]['actual_counts'] for i in sorted(ids)],float).reshape(-1,K)/N
    a=q(Q);b=q(L);x=q(X);l=actual(L);e=actual(E)
    f=len(X)/len(Q) if Q else None
    shift=b.mean(0)-a.mean(0) if L else None
    D=float(abs(shift).sum()/2) if L else None
    if L and (D>f+1e-12 or (X and not np.allclose(shift,f*(b.mean(0)-x.mean(0)),rtol=0,atol=1e-12))):raise IntegrityError('CTMC selection identity/bound')
    cls=[];lo=1. if K==1 else 0.
    for k,code in enumerate(class_codes):
        distance=cdf_distance(a[:,k],b[:,k])
        if distance is not None and distance>f+1e-12:raise IntegrityError('CTMC selection CDF bound')
        cls.append({'code':code,'Q':distribution(a[:,k]),'Q_given_L':distribution(b[:,k]),'Q_without_L':distribution(x[:,k]),
                    'mean_shift':None if shift is None else float(shift[k]),'cdf_distance':distance,
                    'hypothetical_full_B':{'ctmc_fraction':hypothetical_scalar_bounds(a[:,k],B,lo,1.),'flus_fraction':hypothetical_scalar_bounds(l[:,k],B,lo,1.)},
                    'exact_only':{'all_valid':distribution(l[:,k]),'exact':distribution(e[:,k]),'mean_shift':None if not E else float(e[:,k].mean()-l[:,k].mean()),'cdf_distance':cdf_distance(l[:,k],e[:,k])}})
    return {'interpretation':'Descriptive conditional selection; hypothetical envelopes are not confidence intervals, imputations or feasible completions.',
            'Q_without_L_ids':sorted(X),'Q_given_L_ids':sorted(L),'Q_without_L_fraction':f,'selection_TV':D,
            'classes':cls,'modal_robustness':None if not L else categorical_robustness(spatial['counts'],mask,B,len(L)),
            'exact_only':{'ids':sorted(E),'valid_ids':sorted(L),'excluded_deviation_ids':sorted(L-E),'covariance':covariance(e,K),'mean_TV':None if not E else float(abs(e.mean(0)-l.mean(0)).sum()/2)}}
