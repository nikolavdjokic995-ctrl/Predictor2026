"""NPI heuristic and multi-sample delete-one MCSE (Master §§6.9–6.11, 11.5–6)."""
from dataclasses import dataclass
from bisect import bisect_left
from prediktor_core.common.types import integer
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.exceptions import InvariantViolationError

@dataclass(frozen=True)
class PilotPlan:
    n_cal:int
    feasible:tuple
    roles:tuple
    horizons:tuple
    @property
    def sides(self):return tuple(sorted(set(self.roles)))


def pilot_plan(mask,years):
    m=np.asarray(mask);years=tuple(integer(y,'historical year') for y in years)
    if m.dtype!=bool or m.ndim!=2 or not m.any() or len(years)<2 or any(b<=a for a,b in zip(years,years[1:])):raise InvariantViolationError('Invalid pilot domain/history')
    r,c=np.nonzero(m);N=len(r);H=years[-1]-years[0]
    # At least two blocks iff one coordinate has differing extreme block
    # indices. This is exact even for holes and nonmonotone feasible sides.
    r0,r1,c0,c1=map(int,(r.min(),r.max(),c.min(),c.max()))
    feasible=tuple(l for l in range(1,max(r1,c1)+1) if r0//l!=r1//l or c0//l!=c1//l)
    if not feasible:return PilotPlan(N,(),(),(.5*H,H,2*H))
    nearest=lambda v,x:min(x,key=lambda l:(abs(l-v),l));v=nearest(N**.25,feasible);b1=nearest(.5*N**(1/6),feasible);b2=nearest(N**(1/6),feasible)
    if b1==b2 and len(feasible)>1:b2=nearest(N**(1/6),tuple(l for l in feasible if l!=b1))
    return PilotPlan(N,feasible,(v,b1,b2),(.5*H,H,2*H))


def _fractions(a,N):
    N=integer(N,'calibration cells');a=np.asarray(a,dtype=float)
    if N<1 or a.ndim!=2 or a.shape[1]<1 or not np.isfinite(a).all() or np.any(a<0) or np.any(a>1+1e-10) or np.any(abs(a.sum(1)-1)>1e-10):raise InvariantViolationError('Invalid pilot fractions/domain')
    return a,N


def _check_covariance(S):
    S=np.asarray(S,float)
    if S.ndim!=2 or S.shape[0]<1 or S.shape[0]!=S.shape[1] or not np.isfinite(S).all():raise InvariantViolationError('Invalid covariance matrix')
    scale=float(np.max(np.abs(S)))
    if scale:
        a=S/scale;tol=64*np.finfo(float).eps*len(S)
        if np.max(abs(a-a.T))>tol or np.linalg.eigvalsh((a+a.T)/2)[0]<-tol:raise InvariantViolationError('Covariance not symmetric PSD')
    return S


def covariance(a,N):
    a,N=_fractions(a,N)
    if len(a)<2:return None
    x=a-a[0];x-=x.mean(axis=0);S=N*(x.T@x)/(len(a)-1)
    return _check_covariance(S)


def criterion(plan,covs):
    return _criterion(plan,covs,check=True)


def _criterion(plan,covs,*,check=False):
    if not plan.feasible:return {'side':None,'reason':'NO_NBB'}
    v,b1,b2=plan.roles
    if b1==b2:return {'side':v,'reason':'FALLBACK_EQUAL_BIAS_SIDES'}
    A=[];B=[];D={};used=[]
    for j in range(len(plan.horizons)):
        S,T,U=[covs[l][j] for l in (v,b1,b2)]
        if any(x is None for x in (S,T,U)):return {'side':v,'reason':'INSUFFICIENT_VALID','defined':False}
        if check:S,T,U=map(_check_covariance,(S,T,U))
        if S.shape!=T.shape or S.shape!=U.shape:raise InvariantViolationError('Pilot covariance axes differ')
        scale=float(np.max(abs(S)))
        if scale==0:
            if not np.any(T) and not np.any(U):continue
            return {'side':v,'reason':'ZERO_REFERENCE','defined':False}
        sn=S/scale;norm=float(np.sum(sn*sn));d=(U-T)/(1/b1-1/b2)
        with np.errstate(over="ignore",invalid="ignore"):
            A.append((float(np.trace(sn))**2+norm)/norm);B.append(float(np.sum((d/scale)**2))/norm)
        D[j]=d;used.append(j)
    if not A:return {'side':v,'reason':'FALLBACK_ALL_ZERO','defined':False}
    a=float(np.mean(A));b=float(np.mean(B))
    if not np.isfinite(a+b) or a<=0 or b<=0:return {'side':v,'reason':'FALLBACK_ZERO_BIAS','defined':False}
    lopt=(plan.n_cal*b/a)**.25
    if not np.isfinite(lopt) or lopt<=0:return {'side':v,'reason':'UNDEFINED_LENGTH','defined':False}
    # J decreases before its continuous minimum and increases after it. Only
    # adjacent feasible sides can win; no monotone feasibility assumption.
    i=bisect_left(plan.feasible,lopt);near=plan.feasible[max(0,i-1):i+1]
    side=min(near,key=lambda l:(a*l*l/plan.n_cal+b/(l*l),l))
    return {'side':side,'reason':'NPI','defined':True,'A':a,'B':b,'l_opt':lopt,'D':D,'used':used}


def jackknife_covariances(a,N):
    a,N=_fractions(a,N);n=len(a)
    if n<3:return None
    x=a-a[0];x-=x.mean(0);W=x.T@x
    scatter=W[None]-n/(n-1)*np.einsum('bi,bj->bij',x,x)
    scale=float(np.max(abs(W)))
    out=N*scatter/(n-2)
    # Fast path for well-conditioned finite symmetric covariance matrices.
    # Keep the scalar reference for any suspect deletion or near the PSD
    # tolerance boundary. Batches are bounded to limit temporary memory.
    tol=64*np.finfo(float).eps*out.shape[1]
    for begin in range(0,n,256):
        end=min(n,begin+256);batch=out[begin:end]
        magnitude=np.max(np.abs(batch),axis=(1,2));finite=np.isfinite(batch).all(axis=(1,2))
        suspect=(np.max(np.abs(scatter[begin:end]),axis=(1,2))<=1e-8*scale) if scale else np.zeros(end-begin,bool)
        normal=finite&~suspect&(magnitude>0);fallback=~finite|suspect
        if normal.any():
            ids=np.flatnonzero(normal);a_norm=batch[ids]/magnitude[ids,None,None]
            asym=np.max(np.abs(a_norm-a_norm.transpose(0,2,1)),axis=(1,2))
            try:eig=np.linalg.eigvalsh((a_norm+a_norm.transpose(0,2,1))/2)[:,0]
            except np.linalg.LinAlgError:fallback[ids]=True
            else:fallback[ids]=(asym>tol/2)|(eig< -tol/2)
        for j in np.flatnonzero(fallback):
            i=begin+int(j)
            if suspect[j]:out[i]=covariance(np.delete(a,i,axis=0),N);continue
            try:out[i]=_check_covariance(out[i])
            except InvariantViolationError:out[i]=covariance(np.delete(a,i,axis=0),N)
    return out


def _mcse(samples):
    var=0.
    for x in samples:
        x=np.asarray(x);n=len(x);d=x-x[0];d=d-d.mean(0);var+=(n-1)/n*float(np.sum(d*d))
    return float(np.sqrt(var))


def stability(plan,arrays,profile=REFERENCE_PROFILE,*,memberships=None):
    # Each horizon retains all its own valid projection IDs. A delete-one
    # perturbation changes every horizon where that ID has a valid projection.
    if memberships is None:memberships={l:[tuple(range(len(a))) for a in ar] for l,ar in arrays.items()}
    if set(arrays)!=set(plan.sides) or set(memberships)!=set(plan.sides):raise InvariantViolationError('Pilot side axis mismatch')
    for l in plan.sides:
        if len(arrays[l])!=len(plan.horizons) or len(memberships[l])!=len(plan.horizons):raise InvariantViolationError('Pilot horizon axis mismatch')
        for a,ids in zip(arrays[l],memberships[l]):
            ids=tuple(integer(i,'pilot ID') for i in ids)
            if len(ids)!=len(a) or len(set(ids))!=len(ids) or any(i<0 for i in ids):raise InvariantViolationError('Invalid pilot membership')
    covs={l:[covariance(a,plan.n_cal) for a in ar] for l,ar in arrays.items()};base=criterion(plan,covs)
    if not base.get('defined'):return {**base,'stable':False,'mcse':None}
    js={l:[jackknife_covariances(a,plan.n_cal) for a in ar] for l,ar in arrays.items()};reps=[];Dreps={j:[] for j in base['used']};covdiag=[];ok=True
    for l in plan.sides:
        if any(a is None for a in js[l]):return {**base,'stable':False,'mcse':None,'reason':'JACKKNIFE_INSUFFICIENT'}
        positions=[{b:i for i,b in enumerate(ids)} for ids in memberships[l]]
        union=sorted(set().union(*[set(ids) for ids in memberships[l]]));ell=[];ds={j:[] for j in base['used']}
        for b in union:
            changed={**covs,l:[x[positions[j][b]] if b in positions[j] else covs[l][j] for j,x in enumerate(js[l])]};r=_criterion(plan,changed)
            if not r.get('defined') or r['used']!=base['used']:return {**base,'stable':False,'mcse':None,'reason':'JACKKNIFE_UNDEFINED'}
            ell.append(r['l_opt'])
            for j in ds:ds[j].append(r['D'][j])
        reps.append(ell)
        for j in ds:Dreps[j].append(ds[j])
        for j in base['used']:
            norm=float(np.linalg.norm(covs[l][j]));se=_mcse([js[l][j]]);relative=se/norm if norm else (0. if se==0 else None);covdiag.append({'side':l,'horizon':j,'mcse':se,'norm':norm,'relative_mcse':relative});ok&=relative is not None and relative<=profile.pilot_relative_mcse
    ddiag=[]
    for j,x in Dreps.items():
        norm=float(np.linalg.norm(base['D'][j]));se=_mcse(x);relative=se/norm if norm else (0. if se==0 else None);ddiag.append({'horizon':j,'mcse':se,'norm':norm,'relative_mcse':relative});ok&=relative is not None and relative<=profile.pilot_relative_mcse
    se=_mcse(reps);ok&=se<=max(profile.pilot_length_absolute_mcse,profile.pilot_relative_mcse*base['l_opt'])
    return {**base,'stable':bool(ok),'mcse':se,'covariance_mcse':covdiag,'D_mcse':ddiag}
