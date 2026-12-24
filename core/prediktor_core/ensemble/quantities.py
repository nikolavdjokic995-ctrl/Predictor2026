"""Quantity products on explicit valid-ID sets; no imputation or marginal quantile sums."""
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import RealizationStatus as RS
from prediktor_core.flus import require_map
from prediktor_core.flus.contracts import require_quotas


def fractions(a,K):
    x=np.asarray(a,dtype=np.float64)
    if x.shape!=(K,) or not np.isfinite(x).all() or np.any(x<0) or np.any(x>1+1e-12) or abs(x.sum()-1)>1e-10:
        raise IntegrityError('Invalid fraction axis')
    return x


def covariance(rows,K):
    """Sample covariance of relative areas, no N scaling; zero variance -> undefined correlation."""
    a=np.asarray(rows,dtype=np.float64).reshape(-1,K);n=len(a)
    if n<2:return {'n':n,'covariance':None,'correlation':None}
    x=a-a.mean(0);x[:,np.all(a==a[0],axis=0)]=0;S=x.T@x/(n-1);d=np.diag(S);den=np.sqrt(d[:,None]*d[None,:]);corr=np.divide(S,den,out=np.zeros_like(S),where=den>0)
    if not np.allclose(S.sum(0),0,atol=1e-10,rtol=0):raise IntegrityError('Compositional covariance fails conservation')
    return {'n':n,'covariance':S.tolist(),'correlation':[[float(corr[i,j]) if den[i,j]>0 else None for j in range(K)] for i in range(K)]}


def quantity_products(rows,base,initial,mask,K,area,spatial):
    from .products import distribution
    N=int(mask.sum());origin=np.bincount(initial[mask],minlength=K);a0=origin/N
    if not np.isfinite(area) or area<=0 or not np.isfinite(N*area):raise IntegrityError('Invalid domain area')
    total_ha=N*area/10000
    Q=[];T=[];L=[];QL=[];TL=[];per=[];maps={};errors=[];signed=[]
    for r in rows:
        f=None if r.fractions is None else fractions(r.fractions,K)
        q=None if r.quotas is None else require_quotas(r.quotas,N)
        if q is not None and (q.shape!=(K,) or f is None):raise IntegrityError('Incompatible quota axis')
        actual=None;E=None
        if r.status.valid_map:
            if q is None or r.map is None:raise IntegrityError('Valid map without quotas')
            a=require_map(r.map,mask,K);actual=np.bincount(a[mask],minlength=K);E=sum(abs(int(x)-int(y)) for x,y in zip(actual,q))//2
            if (E==0)!=(r.status==RS.EXACT_CONVERGENCE):raise IntegrityError('FLUS status disagrees with map quantities')
            for name,value in [('counts',actual),('quotas',q),('final_error',E),('status',r.status)]:
                if hasattr(r.result,name) and not np.array_equal(getattr(r.result,name),value):raise IntegrityError('Recorded FLUS quantities disagree')
            maps[r.realization]=actual;L.append(actual/N);QL.append(f);TL.append(q/N);errors.append(E/N);signed.append((actual-q)/N)
        elif r.map is not None:raise IntegrityError('Invalid member contains map')
        if f is not None:Q.append(f)
        if q is not None:T.append(q/N)
        per.append({'realization':r.realization,'status':str(r.status),'ctmc_fractions':None if f is None else f.tolist(),'target_counts':None if q is None else q.tolist(),'actual_counts':None if actual is None else actual.tolist(),'hard_flow_deficit':None if getattr(r.result,'hard_flow',None) is None else N-int(r.result.hard_flow),'rf_flow_deficit':None if getattr(r.result,'rf_flow',None) is None or r.status==RS.HARD_CONSTRAINT_INFEASIBILITY else N-int(r.result.rf_flow),'reason':getattr(r.result,'reason',None),'E':E,'E_fraction':None if E is None else E/N,'signed_quota_fraction':None if E is None else ((actual-q)/N).tolist()})
    base=None if base is None else fractions(base,K)
    sets={'ctmc':Q,'target':T,'ctmc_given_L':QL,'target_given_L':TL,'flus':L}
    def mean(a):return np.mean(a,axis=0) if len(a) else None
    means={k:mean(a) for k,a in sets.items()}
    modal=None if spatial is None else np.bincount(spatial['mode'][mask],minlength=K)
    medoid=None if spatial is None else maps[spatial['medoid_id']]
    central={'base_ctmc':base,**means,'modal':None if modal is None else modal/N,'medoid':None if medoid is None else medoid/N}
    def summarize_class(a,k):
        x=np.asarray([r[k] for r in a]);d=x-a0[k]
        return {'fraction':distribution(x),'ha':distribution(x*total_ha),'delta_ha':distribution(d*total_ha),'delta_pp':distribution(d*100),'relative_change_percent':distribution(d*100/a0[k]) if a0[k]>0 else None}
    classes=[]
    for k in range(K):
        diffs=[int(c[k])-int(origin[k]) for c in maps.values()]
        classes.append({'initial_count':int(origin[k]),'initial_fraction':float(a0[k]),'initial_ha':float(origin[k]*area/10000),'central':{key:None if a is None else {'fraction':float(a[k]),'ha':float(a[k]*total_ha),'delta_ha':float((a[k]-a0[k])*total_ha),'delta_pp':float(100*(a[k]-a0[k])),'relative_change_percent':float(100*(a[k]-a0[k])/a0[k]) if a0[k]>0 else None} for key,a in central.items()},'distributions':{key:summarize_class(a,k) for key,a in sets.items()},'flus_quantity_change_frequency':None if not diffs else {'increase':sum(x>0 for x in diffs)/len(diffs),'decrease':sum(x<0 for x in diffs)/len(diffs),'unchanged':sum(x==0 for x in diffs)/len(diffs)}})
    cov={key:covariance(a,K) for key,a in sets.items()}
    for c in cov.values():c['covariance_ha2']=None if c['covariance'] is None else (np.asarray(c['covariance'])*total_ha**2).tolist()
    decomp=None
    if L and base is not None:
        aq=means['ctmc'];ql=means['ctmc_given_L'];tl=means['target_given_L'];al=means['flus']
        decomp=dict(bootstrap=aq-base,selection=ql-aq,rounding=tl-ql,allocation=al-tl)
        if not np.allclose(sum(decomp.values()),al-base,atol=1e-12,rtol=0):raise IntegrityError('Decomposition identity')
    mean_signed=mean(signed);err=distribution(errors)
    if mean_signed is not None and abs(mean_signed).sum()/2>err['mean']+1e-12:raise IntegrityError('Quota discrepancy bound')
    if spatial is not None:
        if not np.allclose(spatial['counts'].sum(axis=(1,2),dtype=np.uint64)/(N*len(L)),means['flus'],rtol=0,atol=1e-12):raise IntegrityError('Spatial/quantity means differ')
        medoid_row=next(r for r in per if r['realization']==spatial['medoid_id'])
        representative={'modal_counts':modal.tolist(),'modal_minus_mean_fraction':(modal/N-means['flus']).tolist(),'medoid':medoid_row}
    else:representative=None
    return {'domain_cells':N,'cell_area_m2':area,'domain_ha':total_ha,'classes':classes,'per_id':per,'joint':cov,'representative':representative,'quota_error_fraction':err,'mean_signed_quota_fraction':None if mean_signed is None else mean_signed.tolist(),'decomposition':decomp},sets
