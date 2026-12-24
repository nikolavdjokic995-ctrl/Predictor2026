"""Synchronous Modified FLUS, dense oracle and halo-segmented candidates.
Synchronous state, addressed RNG, global FGDC, exact grouped feasibility.
"""
from dataclasses import dataclass
import hashlib
from copy import deepcopy
from collections import OrderedDict
import numpy as np
from scipy.ndimage import convolve, correlate1d
from scipy.special import ndtr,ndtri
from prediktor_core.rng.streams import StreamKey,Mechanism,uniform_at,raw_at
from prediktor_core.common.constants import REFERENCE_PROFILE,MASTER_SEED
from prediktor_core.common.statuses import RealizationStatus as RS
from prediktor_core.common.exceptions import NumericalError,InvariantViolationError
from .contracts import require_mask,require_map,require_suitability,require_quotas
from prediktor_core.common.types import integer
from prediktor_core.inputs.identity import configuration_digest
from .flow import grouped_certificate,hybrid_select,error,transfer_certificate,validate_certificate

@dataclass(eq=False)
class FLUSResult:
    status:RS
    reason:str
    map:np.ndarray|None
    quotas:np.ndarray
    counts:np.ndarray|None
    final_error:int|None
    iterations:int
    history:tuple
    hard_flow:int
    rf_flow:int
    diagnostics:dict|None=None


def neighbor_counts(a,m,K,side):
    side=integer(side,'Moore side')
    if side<3 or side%2!=1:raise InvariantViolationError('Invalid Moore side')
    kernel=np.ones((side,side),np.int64);kernel[side//2,side//2]=0
    total=convolve(m.astype(np.int64),kernel,mode='constant',cval=0);n=np.stack([convolve((m&(a==k)).astype(np.int64),kernel,mode='constant',cval=0) for k in range(K)])
    if not np.array_equal(n.sum(0),total):raise NumericalError('Neighborhood counts inconsistent')
    return n,total


def fast_neighbor_counts(a,m,K,side):
    """Exact separable Moore counts; no floating point or RNG changes.

    Narrow integer intermediates bound the neighborhood working set. The
    center is subtracted only after both axes have been summed. Retain the
    reference for unusual large windows rather than risking overflow.
    """
    side=integer(side,'Moore side')
    if side<3 or side%2!=1:raise InvariantViolationError('Invalid Moore side')
    if side*side>65535:return neighbor_counts(a,m,K,side)
    dtype=np.uint8 if side*side<=255 else np.uint16
    weights=np.ones(side,dtype=np.int64)
    def count(b):
        x=correlate1d(b,weights,axis=0,output=dtype,mode='constant',cval=0)
        y=correlate1d(x,weights,axis=1,output=dtype,mode='constant',cval=0)
        y-=b
        return y
    n=np.empty((K,*m.shape),dtype=dtype)
    for k in range(K):n[k]=count(m&(a==k))
    total=count(m)
    if not np.array_equal(n.sum(0),total):raise NumericalError('Neighborhood counts inconsistent')
    return n,total


def update_inertia(logI,prev,curr):
    keep=(prev!=0)&(curr!=0)&(np.sign(prev)==np.sign(curr))&(abs(curr)>abs(prev));out=logI.copy();a=abs(prev[keep]);b=abs(curr[keep]);out[keep]+=np.sign(curr[keep])*np.log1p((b-a)/a)
    return out


def _candidate_block(a,m,S,allowed,logI,l,profile,n,total,r,u_roulette,u_threshold):
    K=len(S);G=m.size;omega=np.divide(n,total[None],out=np.zeros(n.shape,float),where=total[None]>0)*profile.flus_weight
    cars=(n==0)&(r<S);omega=np.where(cars,r*profile.cars_mu,omega)
    with np.errstate(divide='ignore',invalid='ignore'):z=np.where(allowed&(S>0)&(omega>0)&m[None],np.log(S)+np.log(omega)+logI[:,None,None],-np.inf)
    if np.isnan(z).any() or np.isposinf(z).any():raise NumericalError('Invalid FLUS log score')
    flat=z.reshape(K,-1);valid=np.flatnonzero(m.ravel()&np.isfinite(flat).any(axis=0));out=np.full(G,-1,np.int64)
    if not len(valid):return out.reshape(m.shape)
    scores=flat[:,valid];weights=np.exp(scores-scores.max(axis=0));cum=np.cumsum(weights,axis=0);u=u_roulette.ravel()[valid];v=np.minimum(u*cum[-1],np.nextafter(cum[-1],0));k=(cum<=v).sum(axis=0)
    if np.any(k>=K) or np.any(weights[k,np.arange(len(k))]<=0):raise NumericalError('Roulette selected zero score')
    u=u_threshold.ravel()[valid];u=np.where(u==0,2.**-54,u);sig=profile.threshold_sigma;lo=ndtr(-1/sig);hi=ndtr(1/sig);z=lo+u*(hi-lo)
    if not hi>lo:raise NumericalError('Truncated-normal CDF interval collapsed')
    # Avoid returning rounded endpoints of the open interval.
    xi=np.clip(1+sig*ndtri(np.minimum(z,np.nextafter(hi,lo))),np.nextafter(0.,1.),np.nextafter(2.,0.))
    accept=(k!=a.ravel()[valid])&(np.log(S.reshape(K,-1)[k,valid])>l*np.log(profile.threshold_delta)+np.log(xi));out[valid[accept]]=k[accept]
    return out.reshape(m.shape)


def _candidates(a,m,S,allowed,logI,l,profile,key):
    """Dense numerical reference; all RNG offsets include invalid cells."""
    K=len(S);G=m.size;n,total=neighbor_counts(a,m,K,profile.flus_neighborhood)
    r=uniform_at(key(Mechanism.CARS),0,G*K).reshape(G,K).T.reshape(S.shape)
    return _candidate_block(a,m,S,allowed,logI,l,profile,n,total,r,uniform_at(key(Mechanism.ROULETTE),0,G),uniform_at(key(Mechanism.THRESHOLD),0,G))


class NeighborhoodCache:
    """Bounded per-simulation LRU; only integer neighborhoods are cached."""
    def __init__(self,shape,tile,side,limit_bytes):
        self.shape=shape;self.tile=tile;self.h=side//2;self.limit=integer(limit_bytes,'cache bytes')
        if self.limit<0:raise InvariantViolationError('Negative neighborhood cache budget')
        self.data=OrderedDict();self.bytes=0;self.hits=0;self.misses=0
    def _drop(self,k):
        n,total=self.data.pop(k);self.bytes-=n.nbytes+total.nbytes
    def get(self,k,compute):
        if k in self.data:self.hits+=1;self.data.move_to_end(k);return self.data[k]
        self.misses+=1;n,total=compute();max_count=(2*self.h+1)**2-1
        dtype=np.uint8 if max_count<=255 else np.uint16 if max_count<=65535 else np.uint32 if max_count<=2**32-1 else np.uint64
        n=n.astype(dtype);total=total.astype(dtype);size=n.nbytes+total.nbytes
        if size<=self.limit:
            while self.bytes+size>self.limit:self._drop(next(iter(self.data)))
            n.setflags(write=False);total.setflags(write=False);self.data[k]=(n,total);self.bytes+=size
        return n,total
    def invalidate(self,changed):
        if not len(changed) or not self.data:return
        r,c=np.divmod(np.asarray(changed),self.shape[1]);h=self.h;side=self.tile
        for k in tuple(self.data):
            r0,c0=k;r1=min(self.shape[0],r0+side);c1=min(self.shape[1],c0+side)
            if np.any((r>=r0-h)&(r<r1+h)&(c>=c0-h)&(c<c1+h)):self._drop(k)


def _tile_uniforms(key, r0, r1, c0, c1, cols, mult):
    """Exact addressed PCG64 draws, reusing one generator per tile/mechanism.

    Skips the raw draws outside each tile row using advance; never consumes
    a state shared with another tile or realization. Output is tile-bounded.
    """
    width=c1-c0; n=width*mult; offset=(r0*cols+c0)*mult
    if (r1-1)*cols*mult+c1*mult>2**64:raise ValueError('Raw range exceeds namespace address limit')
    if width==cols:return uniform_at(key,offset,(r1-r0)*n).reshape(r1-r0,width,mult)
    bg=key.bit_generator();bg.advance(offset)
    out=np.empty((r1-r0,width,mult),dtype=np.float64);gap=(cols-width)*mult
    for j in range(r1-r0):
        out[j]=(bg.random_raw(n)>>np.uint64(11)).astype(np.float64).reshape(width,mult)*2.0**-53
        if j+1<r1-r0:bg.advance(gap)
    return out


def _segmented_candidates(a,m,S,allowed,logI,l,profile,key,cache=None,*,fast_draws=False):
    """Bound working scores/neighborhoods by tile + halo; global FGDC follows.

    No in-iteration mutation of a; each tile uses global row-major addresses.
    Dense oracle and tiled path share arithmetic, not sequential RNG state.
    """
    K=len(S);rows,cols=m.shape;h=profile.flus_neighborhood//2;side=profile.tile_size;out=np.full(m.shape,-1,np.int64)
    for r0 in range(0,rows,side):
        r1=min(rows,r0+side)
        for c0 in range(0,cols,side):
            c1=min(cols,c0+side);hr0=max(0,r0-h);hr1=min(rows,r1+h);hc0=max(0,c0-h);hc1=min(cols,c1+h)
            sl=np.s_[r0:r1,c0:c1];halo=np.s_[hr0:hr1,hc0:hc1];interior=np.s_[r0-hr0:r1-hr0,c0-hc0:c1-hc0]
            if not m[sl].any():continue
            def compute():
                n,total=(fast_neighbor_counts if fast_draws else neighbor_counts)(a[halo],m[halo],K,profile.flus_neighborhood)
                return n[:,interior[0],interior[1]],total[interior]
            n,total=compute() if cache is None else cache.get((r0,c0),compute)
            width=c1-c0;shape=(r1-r0,width)
            def draws(mech,mult):
                if fast_draws:return _tile_uniforms(key(mech),r0,r1,c0,c1,cols,mult)
                if c0==0 and c1==cols:return uniform_at(key(mech),r0*cols*mult,shape[0]*width*mult).reshape(*shape,mult)
                return np.stack([uniform_at(key(mech),(row*cols+c0)*mult,width*mult).reshape(width,mult) for row in range(r0,r1)])
            rr=draws(Mechanism.CARS,K).transpose(2,0,1)
            out[sl]=_candidate_block(a[sl],m[sl],S[:,sl[0],sl[1]],allowed[:,sl[0],sl[1]],logI,l,profile,n,total,rr,draws(Mechanism.ROULETTE,1)[...,0],draws(Mechanism.THRESHOLD,1)[...,0])
    return out


def _check_profile(profile):
    if profile.master_seed!=MASTER_SEED:raise InvariantViolationError('Unsupported master seed; RNG schema is fixed')
    for name in ('flus_maxiter','checkpoint_iterations','tile_size','flus_neighborhood'):
        if integer(getattr(profile,name),name)<1:raise InvariantViolationError('Invalid FLUS profile: '+name)
    if profile.flus_neighborhood<3 or profile.flus_neighborhood%2!=1:raise InvariantViolationError('Invalid Moore side')
    for name in ('flus_weight','cars_mu','threshold_delta','threshold_sigma'):
        x=getattr(profile,name)
        if not np.isfinite(x) or (name in ('flus_weight','cars_mu') and not 0<=x<=1) or (name=='threshold_delta' and not 0<x<=1) or (name=='threshold_sigma' and x<=0):raise InvariantViolationError('Invalid FLUS profile: '+name)


def _identity(initial,m,S,allowed,q,phase,year,realization,experiment,profile):
    def digest(x):
        x=np.ascontiguousarray(x);return {'sha256':hashlib.sha256(memoryview(x).cast('B')).hexdigest(),'shape':x.shape,'dtype':x.dtype.str}
    fields=('flus_maxiter','flus_neighborhood','flus_weight','cars_mu','threshold_delta','threshold_sigma','master_seed')
    from prediktor_core.common.constants import RNG_SCHEMA_VERSION
    return configuration_digest({'schema':2,'arrays':[digest(x) for x in (initial,m,S,allowed,q)],'profile':{k:getattr(profile,k) for k in fields},'rng':RNG_SCHEMA_VERSION,'address':StreamKey(phase,Mechanism.CARS,realization=realization,year=year,experiment=experiment).spawn_key()})


def _restore_history(history,initial_counts,quotas,profile):
    prev=initial_counts;E=error(prev,quotas);logI=np.zeros(len(quotas));l=J=0
    if len(history)>profile.flus_maxiter:raise InvariantViolationError('Resume exceeds iteration limit')
    for i,row in enumerate(history,1):
        counts=require_quotas(row['counts'],int(quotas.sum()));e=error(counts,quotas)
        if E==0 or e>E or row['iteration']!=i or row['error']!=e:raise InvariantViolationError('Resume error history invalid')
        if e<E:logI=update_inertia(logI,quotas-prev,quotas-counts);J=0
        else:
            if not np.array_equal(prev,counts):raise InvariantViolationError('Resume stalled iteration changed counts')
            l+=1;J+=1
        if row['stalled_total']!=l or row['stalled_consecutive']!=J or not np.array_equal(row['log_inertia'],logI):raise InvariantViolationError('Resume inertia/stall history invalid')
        prev=counts;E=e
    return prev,logI,l,J


def simulate(initial,mask,suitability,allowed,quotas,*,phase,year,realization,experiment=0,profile=REFERENCE_PROFILE,should_stop=None,resume=None,checkpoint=None,segmented=True,neighbor_cache_bytes=32*1024**2,packed_groups=False,fast_flus=False):
    _check_profile(profile);m=require_mask(mask);N=int(m.sum());q=require_quotas(quotas,N);K=len(q);a=require_map(initial,m,K).copy();origin=a.copy();S=require_suitability(suitability,m,K);allowed=np.asarray(allowed)
    if allowed.dtype!=bool or allowed.shape!=S.shape or not np.all(allowed.reshape(K,-1)[a[m],np.flatnonzero(m)]):raise InvariantViolationError('Invalid FLUS constraint')
    identity=_identity(origin,m,S,allowed,q,phase,year,realization,experiment,profile)
    support=allowed&(S>0);hard,_,_=grouped_certificate(allowed,None,m,q,packed_groups=packed_groups);rf,groups,cert=grouped_certificate(support,a,m,q,packed_groups=packed_groups)
    if not 0<=rf<=hard<=N:raise NumericalError('Nested feasibility failed')
    if resume is not None and resume.get('identity')!=identity:raise InvariantViolationError('Resume scientific identity mismatch')
    if hard<N:return FLUSResult(RS.HARD_CONSTRAINT_INFEASIBILITY,'hard demand infeasible',None,q,None,None,0,(),hard,rf)
    if rf<N:return FLUSResult(RS.RF_SUPPORT_INFEASIBILITY,'RF support infeasible',None,q,None,None,0,(),hard,rf)
    counts=np.bincount(a[m],minlength=K);initial_counts=counts.copy();E=error(counts,q);logI=np.zeros(K);l=J=0;history=[]
    if resume is not None:
        a=require_map(resume['map'],m,K).copy();counts=np.bincount(a[m],minlength=K);E=error(counts,q);logI=np.asarray(resume['logI'],float);l=integer(resume['l'],'stall total');J=integer(resume['J'],'consecutive stall');history=deepcopy(resume['history']);groups={};cert={}
        if not np.all(allowed.reshape(K,-1)[a[m],np.flatnonzero(m)]) or np.any((a[m]!=origin[m])&~support.reshape(K,-1)[a[m],np.flatnonzero(m)]):raise InvariantViolationError('Restored map violates static/RF support')
        from .checkpoint_codec import restore_ids
        remaining=N
        for row in resume['groups']:
            key=(tuple(integer(k,'support class') for k in row['P']),None if row['inc'] is None else integer(row['inc'],'incumbent'))
            if key in groups:raise InvariantViolationError('Duplicate restored group')
            groups[key]=restore_ids(row,cells=m.size,remaining=remaining);remaining-=len(groups[key]);cert[key]=np.asarray(row['certificate'])
        if sorted(p for ids in groups.values() for p in ids)!=np.flatnonzero(m).tolist() or logI.shape!=(K,) or not np.isfinite(logI).all():raise InvariantViolationError('Invalid resume state')
        validate_certificate(groups,cert,q)
        # The partition and certificate have already been checked. Validate
        # support and incumbency in bounded vectorized blocks, preserving IDs.
        flat_support=support.reshape(K,-1);flat_map=a.ravel()
        for (P,inc),ids in groups.items():
            expected_support=np.zeros(K,bool);expected_support[list(P)]=True
            for start in range(0,len(ids),65536):
                cells=np.asarray(ids[start:start+65536],dtype=np.int64)
                actual=flat_support[:,cells];incumbents=flat_map[cells]
                supported=flat_support[incumbents,cells]
                if not np.all(actual==expected_support[:,None]) or (not supported.all() if inc is None else not np.all((~supported)&(incumbents==inc))):
                    raise InvariantViolationError('Restored support groups differ')
        old,logs,lt,jt=_restore_history(history,initial_counts,q,profile)
        if not np.array_equal(old,counts) or not np.array_equal(logs,logI) or (l,J)!=(lt,jt) or (not history and not np.array_equal(origin,a)):raise InvariantViolationError('Resume history mismatch')
    def save():
        if checkpoint is not None:checkpoint({'identity':identity,'map':a.copy(),'logI':logI.tolist(),'l':l,'J':J,'history':deepcopy(history),'groups':[{'P':list(P),'inc':inc,'ids':list(ids),'certificate':cert[P,inc].tolist()} for (P,inc),ids in groups.items()]})
    # For fresh runs with no unsupported incumbents, static support membership
    # is invariant under every legal accepted change. The already validated
    # certificate remains feasible and its groups are sorted by construction.
    # Do not reuse an externally restored representation: use reference transfer.
    def transfer_current(chosen,trial):
        if fast_flus and resume is None and all(inc is None for _,inc in groups):
            return groups,cert
        return transfer_certificate(groups,cert,chosen,trial,q)
    tile_cache=NeighborhoodCache(m.shape,profile.tile_size,profile.flus_neighborhood,neighbor_cache_bytes) if segmented and neighbor_cache_bytes else None
    for t in range(len(history)+1,profile.flus_maxiter+1):
        if E==0:break
        if should_stop is not None and should_stop():
            save();return FLUSResult(RS.TECHNICAL_INTERRUPTION,'safe iteration boundary',None,q,None,None,t-1,tuple(history),hard,rf)
        key=lambda mech:StreamKey(phase,mech,realization=realization,year=year,iteration=t,experiment=experiment)
        c=_segmented_candidates(a,m,S,allowed,logI,l,profile,key,cache=tile_cache,fast_draws=fast_flus) if segmented else _candidates(a,m,S,allowed,logI,l,profile,key);priority=raw_at(key(Mechanism.FGDC),0,m.size);chosen=hybrid_select(a,c,q,priority);trial=a.copy();trial.ravel()[chosen]=c.ravel()[chosen]
        transfer=transfer_current(chosen,trial);corrected=False;rechecked=transfer is None;candidate_count=int(np.count_nonzero(c>=0));tentative_count=len(chosen);capped_count=0
        if transfer is None:F,newgroups,newcert=grouped_certificate(support,trial,m,q,packed_groups=packed_groups)
        else:F=N;newgroups,newcert=transfer
        if F!=N:
            corrected=True;cc=c.copy();cor=raw_at(key(Mechanism.FGDC_CORRECTIVE),0,m.size)
            for (P,inc),ids in groups.items():
                if inc is None:continue
                p=np.array(ids);p=p[cc.ravel()[p]>=0];capacity=len(ids)-int(cert[P,inc][inc]);p=p[np.lexsort((p,cor[p]))];cc.ravel()[p[capacity:]]=-1
            capped_count=candidate_count-int(np.count_nonzero(cc>=0))
            chosen=hybrid_select(a,cc,q,priority);trial=a.copy();trial.ravel()[chosen]=cc.ravel()[chosen];transfer=transfer_current(chosen,trial)
            if transfer is None:raise NumericalError('Corrective FGDC lost feasibility')
            newgroups,newcert=transfer
        if len(chosen) and not np.all(support.reshape(K,-1)[trial.ravel()[chosen],chosen]):raise NumericalError('Selected change violates RF/hard support')
        next_counts=np.bincount(trial[m],minlength=K);e=error(next_counts,q)
        if e<E:
            if tile_cache is not None:tile_cache.invalidate(chosen)
            logI=update_inertia(logI,q-counts,q-next_counts);a=trial;counts=next_counts;E=e;groups,cert=newgroups,newcert;J=0
        else:
            if len(chosen):raise NumericalError('Selected changes did not strictly improve E')
            l+=1;J+=1
        history.append({'iteration':t,'error':E,'counts':counts.tolist(),'stalled_total':l,'stalled_consecutive':J,'corrected':corrected,'log_inertia':logI.tolist(),'candidate_count':candidate_count,'tentative_count':tentative_count,'full_flow_recheck':rechecked,'capped_count':capped_count,'accepted_count':len(chosen)})
        if checkpoint is not None and t%profile.checkpoint_iterations==0:save()
    status=RS.EXACT_CONVERGENCE if E==0 else RS.COMPLETED_WITH_DEVIATION
    validate_certificate(groups,cert,q)
    transition=np.bincount(origin[m]*K+a[m],minlength=K*K).reshape(K,K)
    if not np.array_equal(transition.sum(0),counts) or not np.array_equal(transition.sum(1),initial_counts):raise NumericalError('Endpoint transition count mismatch')
    diagnostics={'identity':identity,'error_percent':100*E/N,'signed_count_deviation':(q-counts).tolist(),'endpoint_transitions':transition.tolist(),'full_flow_rechecks':sum(r['full_flow_recheck'] for r in history),'corrective_iterations':sum(r['corrected'] for r in history),'stalled_total':l,'stalled_consecutive':J}
    return FLUSResult(status,'E=0' if E==0 else 'iteration limit',a,q,counts,E,len(history),tuple(history),hard,rf,diagnostics)
