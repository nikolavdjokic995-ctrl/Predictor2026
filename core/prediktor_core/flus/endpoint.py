"""Experimental endpoint-quota allocation v1. Not equivalent to reference FLUS.
Reserve feasible group counts; preserve initial-to-final transition constraints.
No forced allocation, quota relaxation, adaptive inertia or partial valid maps.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.exceptions import IntegrityError, InvariantViolationError
from prediktor_core.rng.streams import StreamKey
from .contracts import require_mask, require_map, require_suitability, require_quotas
from .flow import grouped_certificate
from .simulation import _segmented_candidates

PROTOCOL='endpoint-reservation-v1'

def fixed_round(M, rows, cols):
    """Preserve exact original largest-remainder margins; return None if infeasible."""
    M=np.asarray(M,float); rows=np.asarray(rows); cols=np.asarray(cols); K=len(rows)
    if rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu' or rows.shape!=(K,) or cols.shape!=(K,) or K<1 or np.any(rows<0) or np.any(cols<0) or rows.sum()!=cols.sum() or M.shape!=(K,K) or not np.isfinite(M).all() or np.any(M<0) or not np.allclose(M.sum(1),rows,atol=1e-6,rtol=0):
        raise InvariantViolationError('Invalid endpoint matrix/margins')
    F=np.floor(M).astype(np.int64);f=M-F
    A=np.zeros((2*K,K*K))
    for i in range(K):A[i,i*K:(i+1)*K]=1;A[K+i,i::K]=1
    res=linprog((1-2*f).ravel(),A_eq=A,b_eq=np.r_[rows-F.sum(1),cols-F.sum(0)],bounds=list(zip(np.zeros(K*K),(f.ravel()>0).astype(int))),method='highs')
    if res.status==2:return None
    if not res.success or np.max(abs(res.x-np.rint(res.x)))>1e-7:raise IntegrityError('Endpoint rounding solver failure')
    Q=F+np.rint(res.x).astype(np.int64).reshape(K,K)
    if not np.array_equal(Q.sum(1),rows) or not np.array_equal(Q.sum(0),cols) or np.max(abs(Q-M))>1+1e-8:raise IntegrityError('Endpoint rounding invariant')
    return Q

def actual(origin,out,K,mask):return np.bincount(origin[mask]*K+out[mask],minlength=K*K).reshape(K,K)

def validate(origin,mask,allowed,S,Q):
    m=require_mask(mask);Q=np.asarray(Q)
    if Q.ndim!=2 or Q.shape[0]!=Q.shape[1] or not len(Q):raise InvariantViolationError('Invalid endpoint quotas')
    K=len(Q);a=require_map(origin,m,K);S=require_suitability(S,m,K);allowed=np.asarray(allowed)
    if Q.dtype.kind not in 'iu' or np.any(Q<0) or not np.array_equal(Q.sum(1),np.bincount(a[m],minlength=K)):raise InvariantViolationError('Invalid endpoint row quotas')
    if allowed.dtype!=bool or allowed.shape!=S.shape or not allowed.reshape(K,-1)[a[m],np.flatnonzero(m)].all():raise InvariantViolationError('Invalid endpoint support')
    return a,m,allowed,S,Q.astype(np.int64,copy=False)

def certificate(a,m,allowed,S,Q):
    K=len(Q);support=allowed&(S>0);support.reshape(K,-1)[a[m],np.flatnonzero(m)]=True
    hard=rf=0;groups=[]
    for i in range(K):
        sub=m&(a==i)
        if not sub.any():continue
        h,_,_=grouped_certificate(allowed,None,sub,Q[i],packed_groups=True)
        v,g,c=grouped_certificate(support,None,sub,Q[i],packed_groups=True);hard+=h;rf+=v
        for k,ids in g.items():groups.append((i,np.asarray(ids,dtype=np.int64),c[k].copy()))
    if not 0<=rf<=hard<=m.sum():raise IntegrityError('Endpoint feasibility invariant')
    return hard,rf,groups

@dataclass
class EndpointResult:
    status:str
    map:np.ndarray|None
    metadata:dict

def allocate(origin,mask,allowed,S,Q,*,phase,year,realization=1,experiment=0,profile=REFERENCE_PROFILE,resume=None,checkpoint=None,should_stop=None):
    a,m,allowed,S,Q=validate(origin,mask,allowed,S,Q);K=len(Q);N=int(m.sum());hard,rf,groups=certificate(a,m,allowed,S,Q)
    target=int(Q.sum()-np.trace(Q));left=target;history=[];l=0;out=a.copy()
    def result(status,valid=False):
        return EndpointResult(status,out.copy() if valid else None,dict(protocol=PROTOCOL,status=status,hard_flow=int(hard),rf_flow=int(rf),quotas=Q.sum(0).tolist(),transition_quotas=Q.tolist(),actual=actual(a,out,K,m).tolist(),target_changes=target,actual_changes=target-left,remaining=left,iterations=len(history),history=history.copy(),groups=len(groups)))
    if hard<N or rf<N:
        if resume is not None:raise IntegrityError('Checkpoint for infeasible endpoint')
        return result('HARD_CONSTRAINT_INFEASIBILITY' if hard<N else 'RF_SUPPORT_INFEASIBILITY')
    if resume is not None:
        if resume.get('protocol')!=PROTOCOL or resume.get('transition_quotas')!=Q.tolist():raise IntegrityError('Endpoint checkpoint identity')
        out=require_map(resume['map'],m,K).copy();history=resume['history'];l=resume['relaxation'];left=target-int((a[m]!=out[m]).sum())
        seq=[target]+history if isinstance(history,list) else []
        if not seq or len(history)>profile.flus_maxiter or any(type(x) is not int or x<0 or x>target for x in history) or any(x<y for x,y in zip(seq,seq[1:])) or seq[-1]!=left or type(l) is not int or l!=sum(x==y for x,y in zip(seq,seq[1:])):raise IntegrityError('Endpoint checkpoint history')
    flat=out.ravel();aflat=a.ravel();remaining=[]
    for i,ids,c in groups:
        moved=flat[ids]!=i;used=np.bincount(flat[ids[moved]],minlength=K);r=c-used
        if np.any(r<0) or r.sum()!=int((~moved).sum()):raise IntegrityError('Endpoint checkpoint reservation')
        remaining.append((i,ids[~moved],r))
    def verify_map():
        ix=np.flatnonzero(m);classes=flat[ix]
        if not allowed.reshape(K,-1)[classes,ix].all() or not ((classes==aflat[ix])|(S.reshape(K,-1)[classes,ix]>0)).all():raise IntegrityError('Endpoint map violates support')
        A=actual(a,out,K,m);off=A.copy();np.fill_diagonal(off,0);qoff=Q.copy();np.fill_diagonal(qoff,0)
        if np.any(off>qoff) or int(off.sum())!=target-left or (left==0 and not np.array_equal(A,Q)):raise IntegrityError('Endpoint map violates quotas')
    verify_map()
    def save():
        if checkpoint:checkpoint(dict(protocol=PROTOCOL,transition_quotas=Q.tolist(),history=history.copy(),relaxation=l,map=out.copy()))
    for it in range(len(history)+1,profile.flus_maxiter+1):
        if left==0:break
        if should_stop and should_stop():save();return result('TECHNICAL_INTERRUPTION')
        allow=np.zeros_like(allowed);af=allow.reshape(K,-1)
        for i,ids,c in remaining:
            if not len(ids):continue
            af[i,ids]=True
            for j in np.flatnonzero(c):
                if j!=i:af[j,ids]=True
        def key(mech):return StreamKey(phase,mech,realization=realization,year=year,iteration=it,experiment=experiment)
        cand=_segmented_candidates(out,m,S,allow,np.zeros(K),l,profile,key,fast_draws=True).ravel();before=left;new=[]
        for i,ids,c in remaining:
            moved=np.zeros(len(ids),bool)
            for j in np.flatnonzero(c):
                if j==i:continue
                p=np.flatnonzero(cand[ids]==j);p=p[np.lexsort((ids[p],-S.reshape(K,-1)[j,ids[p]]))[:c[j]]]
                flat[ids[p]]=j;moved[p]=True;c[j]-=len(p);left-=len(p)
            if c.sum()!=len(ids)-moved.sum():raise IntegrityError('Endpoint reservation invariant')
            new.append((i,ids[~moved],c))
        remaining=new
        if left==before:l+=1
        history.append(int(left));save()
    verify_map()
    return result('EXACT_CONVERGENCE' if left==0 else 'ITERATION_LIMIT',left==0)
