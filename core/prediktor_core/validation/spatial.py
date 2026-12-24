"""M1.3-I7: categorical scores on a fixed evaluation mask.
Empirical finite-ensemble scores, not IID fair-score estimates or coverage claims.
No numerical ordering of class labels. One map at a time; no B x raster stack.
"""
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.types import integer
from .metrics import map_metrics

PROTOCOL='m13-categorical-validation-v1'

def rolling_origins(years):
    ys=tuple(integer(y,'historical year') for y in years)
    if len(ys)<3 or tuple(sorted(set(ys)))!=ys:raise IntegrityError('Need >=3 strictly increasing years')
    return [{'training_years':list(ys[:i]),'origin':ys[i-1],'target':ys[i],'horizon':ys[i]-ys[i-1]} for i in range(2,len(ys))]

def _map(a,m,k):
    a=np.asarray(a)
    if a.shape!=m.shape or a.dtype.kind not in 'iu' or np.any(a[m]<0) or np.any(a[m]>=k):raise IntegrityError('Invalid categorical map')
    return a

def _pairs(m,lag,axis):
    ids=np.full(m.shape,-1,np.int64);ids[m]=np.arange(m.sum())
    a,b=(ids[:-lag,:],ids[lag:,:]) if axis==0 else (ids[:,:-lag],ids[:,lag:])
    keep=(a>=0)&(b>=0);return a[keep],b[keep]

def _interval(a,obs):
    a=np.asarray(a,float);lo,hi=np.quantile(a,[.025,.975],axis=0,method='inverted_cdf')
    return {'mean':a.mean(0).tolist(),'q025':lo.tolist(),'q975':hi.tolist(),'observed_in_empirical_range':((lo<=obs)&(obs<=hi)).tolist()}

def _reliability(p,y):
    out=[];idx=np.minimum(9,(p*10).astype(int))
    for i in range(10):
        f=idx==i;n=int(f.sum());out.append({'bin':i,'n':n,'mean_probability':float(p[f].mean()) if n else None,'observed_frequency':float(y[f].mean()) if n else None})
    return out

def evaluate(initial,observed,mask,members,k,*,lags=(1,2,4,8),expected_ids=None):
    """members iterable of (unique integer member ID, encoded map).
    Empty ensemble is explicitly unavailable. Lags in cells; equal weighting
    across nonempty direction/lag groups, not across all individual pairs.
    A pair is valid if both endpoints are valid (not a path-connectivity test).
    """
    m=np.asarray(mask);k=integer(k,'classes');lags=tuple(integer(l,'lag') for l in lags)
    if m.ndim!=2 or m.dtype!=bool or not m.any() or k<1 or not lags or sorted(set(lags))!=list(lags) or min(lags)<1:raise IntegrityError('Invalid evaluation domain or lags')
    initial=_map(initial,m,k);observed=_map(observed,m,k);o=initial[m].astype(np.int64);y=observed[m].astype(np.int64);n=len(y);yc=y!=o
    counts=np.zeros((k,n),np.int64);idx=np.arange(n);obsq=np.bincount(o*k+y,minlength=k*k).reshape(k,k);oc=obsq.sum(0)
    pairs=[]
    for lag in lags:
        for ax in (0,1):
            a,b=_pairs(m,lag,ax)
            if len(a):pairs.append((lag,ax,a,b,np.zeros(len(a),np.int64),np.zeros(len(a),np.int64)))
    adjacency=[_pairs(m,1,ax) for ax in (0,1)] if 1 not in lags else []
    ids=[];seen=set();rows=[];areas=[];trans=[]
    for member,grid in members:
        member=integer(member,'member');
        if member in seen:raise IntegrityError('Duplicate validation member')
        seen.add(member);ids.append(member);grid=_map(grid,m,k);z=grid[m].astype(np.int64);c=z!=o;counts[z,idx]+=1
        q=np.bincount(o*k+z,minlength=k*k).reshape(k,k);ar=q.sum(0);areas.append(ar);trans.append(q)
        r,_=map_metrics(initial,grid,observed,m,k);join=0
        for lag,ax,a,b,mis,ch in pairs:
            mis+=z[a]!=z[b];j=c[a]&c[b];ch+=j
            if lag==1:join+=int(j.sum())
        join+=sum(int((c[a]&c[b]).sum()) for a,b in adjacency);rows.append({'id':member,'FoM':r['change']['FoM'],'precision':r['change']['precision'],'recall':r['change']['recall'],'OA':r['OA'],'quantity_error_cells':float(abs(ar-oc).sum()/2),'transition_error_cells':float(abs(q-obsq).sum()/2),'changed_cells':int(c.sum()),'joins_per_changed':float(join/c.sum()) if c.any() else None})
    if expected_ids is not None and ids!=list(expected_ids):raise IntegrityError('Missing, extra or reordered ensemble members')
    B=len(ids);persistence,_=map_metrics(initial,initial,observed,m,k)
    base={'protocol':PROTOCOL,'N':n,'B':B,'ids':ids,'observed_transition':obsq.tolist(),'observed_changed_cells':int(yc.sum()),'persistence':{'FoM':persistence['change']['FoM'],'OA':persistence['OA'],'Brier':float(2*yc.mean()),'Brier_change':float(yc.mean()),'quantity_error_cells':float(abs(obsq.sum(1)-oc).sum()/2),'transition_error_cells':int(yc.sum())},'score_scope':'empirical equal-weight ensemble; no IID bias correction, no predictive coverage claim'}
    if not B:return {**base,'status':'NO_SPATIAL_MEMBERS'}
    p=counts/B;pc=1-p[o,idx];truth=np.arange(k)[:,None]==y;bs=float(np.mean(np.sum((p-truth)**2,axis=0)));bc=float(np.mean((pc-yc)**2));groups=[];oj=sum(int((yc[a]&yc[b]).sum()) for a,b in adjacency)
    for lag,ax,a,b,mis,ch in pairs:
        d=y[a]!=y[b];j=yc[a]&yc[b];f=mis/B;g=ch/B
        if lag==1:oj+=int(j.sum())
        groups.append({'lag_cells':lag,'axis':'vertical' if ax==0 else 'horizontal','pairs':len(a),'categorical_vs':float(np.mean((f-d)**2)),'persistence_vs':float(np.mean(((o[a]!=o[b]).astype(float)-d)**2)),'change_joint_brier':float(np.mean((g-j)**2)),'persistence_joint_brier':float(j.mean()),'mean_mismatch_probability':float(f.mean()),'observed_mismatch':float(d.mean()),'mean_joint_change_probability':float(g.mean()),'observed_joint_change':float(j.mean())})
    def mean(key):return float(np.mean([x[key] for x in groups])) if groups else None
    def summary(key):
        a=[r[key] for r in rows if r[key] is not None];return {'mean':float(np.mean(a)) if a else None,'defined':len(a)}
    return {**base,'status':'AVAILABLE','Brier':bs,'Brier_change':bc,'delta_Brier_persistence':bs-base['persistence']['Brier'],'categorical_vs':mean('categorical_vs'),'persistence_vs':mean('persistence_vs'),'change_joint_brier':mean('change_joint_brier'),'persistence_joint_brier':mean('persistence_joint_brier'),'pair_groups':groups,'reliability_change':_reliability(pc,yc),'reliability_classes':[_reliability(p[i],truth[i]) for i in range(k)],'members':rows,'member_summary':{key:summary(key) for key in ('FoM','precision','recall','OA','quantity_error_cells','transition_error_cells','joins_per_changed')},'area_cells':_interval(areas,oc),'endpoint_counts':_interval(trans,obsq),'observed_joins_per_changed':float(oj/yc.sum()) if yc.any() else None,'interval_kind':'empirical finite-ensemble quantiles; observed inclusion is diagnostic only'}
