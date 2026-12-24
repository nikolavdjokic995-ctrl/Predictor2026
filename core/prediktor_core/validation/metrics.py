"""Reference validation on common observed domain. No predictions read holdout."""
import numpy as np
from prediktor_core.common.types import integer,I64
from prediktor_core.common.exceptions import InvariantViolationError


def _ratio(a,b):return float(a/b) if b else None


def confusion_metrics(M):
    M=np.asarray(M)
    if M.ndim!=2 or not len(M) or M.shape[0]!=M.shape[1] or M.dtype.kind not in 'iu' or np.any(M<0):raise InvariantViolationError('Invalid confusion matrix')
    K=len(M);R=[sum(map(int,r)) for r in M];C=[sum(map(int,r)) for r in M.T];TP=[int(M[k,k]) for k in range(K)];N=sum(R);A=sum(TP);G=sum(r*c for r,c in zip(R,C));qd=sum(abs(r-c) for r,c in zip(R,C));ad=sum(min(r-t,c-t) for r,c,t in zip(R,C,TP));f1=[_ratio(2*t,r+c) for t,r,c in zip(TP,R,C)];defined=[x for x in f1 if x is not None]
    return dict(n=N,OA=_ratio(A,N),kappa=_ratio(N*A-G,N*N-G),TD=_ratio(N-A,N),QD=_ratio(qd,2*N),AD=_ratio(ad,N),max_OA=_ratio(2*N-qd,2*N),macro_F1=float(np.mean(defined)) if defined else None,classes=[dict(observed=r,predicted=c,TP=t,FP=c-t,FN=r-t,precision=_ratio(t,c),recall=_ratio(t,r),F1=f,q=_ratio(abs(r-c),N),d=_ratio(2*min(c-t,r-t),N),signed_error=_ratio(c-r,N)) for r,c,t,f in zip(R,C,TP,f1)])


def map_metrics(initial,prediction,observed,mask,K):
    K=integer(K,'evaluation classes');m=np.asarray(mask);maps=[np.asarray(x) for x in (initial,prediction,observed)]
    if K<1 or K*K>I64.max or m.ndim!=2 or m.dtype!=bool or any(x.shape!=m.shape or x.dtype.kind not in 'iu' or np.any(x[m]<0) or np.any(x[m]>=K) for x in maps):raise InvariantViolationError('Invalid evaluation maps')
    o,p,y=[x[m].astype(np.int64) for x in maps];N=len(y);M=np.bincount(y*K+p,minlength=K*K).reshape(K,K);r=confusion_metrics(M);oc=y!=o;pc=p!=o
    conditions=[oc&~pc,oc&pc&(p==y),oc&pc&(p!=y),~oc&pc,~oc&~pc];A,B,C,D,E=[int(x.sum()) for x in conditions];agreement=np.full(m.shape,-1,np.int8);agreement[m]=np.select(conditions,[1,2,3,4,5]);r.update(confusion=M.tolist(),change=dict(A=A,B=B,C=C,D=D,E=E,FoM=_ratio(B,A+B+C+D),precision=_ratio(B+C,B+C+D),recall=_ratio(B+C,A+B+C),F1=_ratio(2*(B+C),2*(B+C)+A+D),destination_accuracy=_ratio(B,B+C),delta_OA_persistence=_ratio(B-D,N)))
    if A+B+C+D+E!=N or B+E!=int(np.trace(M)):raise InvariantViolationError('Agreement partition violated')
    return r,agreement


def probability_metrics(counts,B,initial,observed,mask):
    """Counts on evaluation-union axis (holdout-only classes padded by zero)."""
    B=integer(B,'valid ensemble size');C=np.asarray(counts);m=np.asarray(mask)
    if B<0 or B>I64.max//10 or m.dtype!=bool or m.ndim!=2 or C.ndim!=3 or C.shape[1:]!=m.shape or not C.shape[0] or C.dtype.kind not in 'iu':raise InvariantViolationError('Invalid probability evaluation axes/count')
    K=C.shape[0];N=int(m.sum())
    maps=[np.asarray(x) for x in (initial,observed)]
    if any(x.shape!=m.shape or x.dtype.kind not in 'iu' or np.any(x[m]<0) or np.any(x[m]>=K) for x in maps):raise InvariantViolationError('Invalid evaluation indices')
    if K*B>I64.max or np.any(C[:,m]<0) or np.any(C[:,m]>B) or np.any(C[:,m].sum(0,dtype=np.int64)!=B):raise InvariantViolationError('Invalid ensemble counts')
    if not B or not N:return None
    o,y=[x[m].astype(np.int64) for x in maps]
    counts=C[:,m].astype(np.int64);p=counts/B;obs=(np.arange(K)[:,None]==y);change_counts=B-counts[o,np.arange(N)];pc=change_counts/B;yc=y!=o
    def reliability(c,z):
        bins=np.minimum(9,(10*c)//B);out=[]
        for i in range(10):
            ix=bins==i;n=int(ix.sum());a=float((c[ix]/B).mean()) if n else None;b=float(z[ix].mean()) if n else None
            out.append(dict(bin=i,n=n,mean_probability=a,observed_frequency=b,gap=None if not n else a-b))
        return dict(bins=out,zero_contradictions=int(np.sum((c==0)&z)),one_contradictions=int(np.sum((c==B)&~z)))
    by_class=((p-obs)**2).mean(axis=1);bs=float(by_class.sum());bc=float(np.mean((pc-yc)**2));oa_pers=float(np.mean(~yc));mean_oa=float(p[y,np.arange(N)].mean());identity=2*(1-mean_oa)-float((1-np.sum(p*p,axis=0)).mean())
    if abs(bs-identity)>1e-12 or bc>bs+1e-12:raise InvariantViolationError('Brier identity failed')
    return dict(B=B,N=N,BS_LULC=bs,BS_change=bc,BS_class=by_class.tolist(),persistence_LULC=2*(1-oa_pers),persistence_change=1-oa_pers,delta_BS_LULC=bs-2*(1-oa_pers),delta_BS_change=bc-(1-oa_pers),mean_OA=mean_oa,reliability_class=[reliability(c,z) for c,z in zip(counts,obs)],reliability_change=reliability(change_counts,yc))
