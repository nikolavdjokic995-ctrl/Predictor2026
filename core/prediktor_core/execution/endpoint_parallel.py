"""Experimental parallel endpoint route; no production controller changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
from time import monotonic
import json, os, uuid
import numpy as np
from prediktor_core.flus.endpoint import allocate,validate,actual,PROTOCOL
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import TaskStatus as T
from .endpoint_durable import endpoint_key
from .durable import array_identity,compact_flus_map
from .identity import TaskId
from .lifecycle import artifact_path,SafeInterruption
from .parallel_durable import _batch
from .shared import share_array

def _endpoint_worker(data,job,stop):
    initial,mask,suits,allowed,phase,profile,experiment=data
    b,year,q,cp,spool=job
    path=Path(spool)
    resume=None if cp is None else {**cp[0],'map':np.load(cp[1],allow_pickle=False)}
    def checkpoint(s):
        # Write fully, then publish a unique immutable name; parent never reads partial files.
        name=f"{len(s['history']):012d}-{uuid.uuid4().hex}"
        tmp=path/(name+'.tmp');final=path/(name+'.npz')
        
        with tmp.open('xb') as f:
            np.savez(f,map=compact_flus_map(s['map'],mask,len(q)),metadata=np.asarray(json.dumps({k:v for k,v in s.items() if k!='map'},allow_nan=False)))
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,final)
    r=allocate(initial,mask,allowed,suits[year],q,phase=phase,year=year,realization=b,experiment=experiment,profile=profile,should_stop=stop.is_set,resume=resume,checkpoint=checkpoint)
    result=None
    if r.map is not None:
        result=path/'result.npy';np.save(result,compact_flus_map(r.map,mask,len(q)),allow_pickle=False)
    return r.status,r.status!='TECHNICAL_INTERRUPTION',r.map is not None,r.metadata,None if result is None else str(result)

def durable_endpoint_batch(life,jobs,initial,mask,suits,allowed,*,phase,profile,budget,experiment=0,poll=None,report_sink=None,parents_for=None):
    jobs=tuple(sorted(jobs,key=lambda j:(j[0],j[1])));l=life.ledger
    if len({(b,y) for b,y,q in jobs})!=len(jobs):raise IntegrityError('Duplicate FLUS IDs')
    if not jobs:return {}
    if life.active:raise IntegrityError('Nested endpoint batch')
    started=monotonic();static={};normalized=[];Ss={}
    for b,y,Q in jobs:
        if poll:poll()
        if life.should_stop():life.settle();raise SafeInterruption('Endpoint planning interrupted')
        if y not in static:
            initial,mask,allowed,S,Q=validate(initial,mask,allowed,suits[y],Q);Ss[y]=S
            static[y]={k:array_identity(x) for k,x in [('origin',initial),('mask',mask),('support',allowed),('S',S)]}
            rows=np.bincount(initial[mask],minlength=len(Q))
        else:
            Q=np.asarray(Q)
            if Q.shape!=(len(rows),len(rows)) or Q.dtype.kind not in 'iu' or np.any(Q<0) or not np.array_equal(Q.sum(1),rows):raise IntegrityError('Invalid endpoint row quotas')
            Q=Q.astype(np.int64,copy=False)
        normalized.append((b,y,Q.copy()))
    jobs=normalized;suits=Ss
    tasks={};pending=[];registration_transactions=0
    batch_size=getattr(budget,'registration_batch_size',1) if l.reuse_source is None else 1
    for b,y,q in jobs:
        t=TaskId(l.run,phase.name.lower(),'flus',b,y,scenario=PROTOCOL)
        spec=(t,endpoint_key(t,static[y],q,phase=phase,profile=profile,experiment=experiment),() if parents_for is None else parents_for(b,y))
        tasks[b,y]=spec[0];pending.append(spec)
        if len(pending)>=batch_size:
            l.register_many(pending);registration_transactions+=1;pending.clear()
    if pending:l.register_many(pending);registration_transactions+=1
    registration_seconds=monotonic()-started
    missing=[j for j in jobs if l.task(tasks[j[:2]])['state']!=T.TERMINAL]
    if missing:
        with TemporaryDirectory(dir=l.root,prefix='flus-pool-') as d:
            data=(share_array(initial,d),share_array(mask,d),{y:share_array(suits[y],d) for y in sorted({j[1] for j in missing})},share_array(allowed,d),phase,profile,experiment)
            spools={};last={};checkpoint_count=0;checkpoint_bytes=0;checkpoint_seconds=0.;terminal_seconds=0.
            def prepare(job):
                b,y,q=job;t=tasks[b,y];cp=l.confirmed(t,checkpoint=True);state=None if cp is None else (cp.metadata,str(artifact_path(l,cp,'map.npy')))
                spool=Path(d)/t.key;spool.mkdir();spools[t]=spool;last[t]=-1 if cp is None else len(cp.metadata['history'])
                return t,(b,y,q,state,str(spool))
            def harvest_one(t):
                nonlocal checkpoint_count,checkpoint_bytes,checkpoint_seconds
                spool=spools[t];paths=sorted(spool.glob('*.npz'))
                if not paths:return
                clock=monotonic()
                with np.load(paths[-1],allow_pickle=False) as z:
                    md=json.loads(str(z['metadata']));iteration=len(md['history'])
                    if iteration>last[t]:
                        dest=spool/'publish.npy';np.save(dest,z['map'],allow_pickle=False)
                        l.checkpoint(t,md,{'map.npy':dest});last[t]=iteration;checkpoint_count+=1;checkpoint_bytes+=dest.stat().st_size;dest.unlink()
                for p in paths:p.unlink()
                checkpoint_seconds+=monotonic()-clock
            def harvest():
                for t in tuple(spools):
                    if l.task(t)['state']==T.RUNNING:harvest_one(t)
            def commit(job,res):
                nonlocal terminal_seconds
                t=tasks[job[:2]];status,terminal,valid,md,path=res;harvest_one(t);clock=monotonic()
                if not terminal:
                    if status!='TECHNICAL_INTERRUPTION' or not life.should_stop() or l.confirmed(t,checkpoint=True) is None:raise IntegrityError('Unexpected FLUS interruption')
                    l.interrupt(t)
                else:
                    if status!=md['status'] or md['protocol']!=PROTOCOL or not np.array_equal(md['transition_quotas'],job[2]):raise IntegrityError('Worker FLUS result mismatch')
                    if status not in ('EXACT_CONVERGENCE','HARD_CONSTRAINT_INFEASIBILITY','RF_SUPPORT_INFEASIBILITY','ITERATION_LIMIT') or valid!=(status=='EXACT_CONVERGENCE') or valid!=(path is not None):raise IntegrityError('Unexpected endpoint status')
                    if valid:
                        out=np.load(path,allow_pickle=False);ix=np.flatnonzero(mask);classes=out[mask].astype(np.int64);K=len(job[2])
                        if out.shape!=initial.shape or np.any(out[~mask]!=-1) or np.any(classes<0) or np.any(classes>=K) or not np.array_equal(actual(initial,out,K,mask),job[2]) or not allowed.reshape(K,-1)[classes,ix].all() or not ((classes==initial[mask])|(suits[job[1]].reshape(K,-1)[classes,ix]>0)).all():raise IntegrityError('Worker endpoint map invariant')
                    l.complete(t,status,valid=valid,metadata=md,sources={} if path is None else {'map.npy':Path(path)})
                del spools[t];terminal_seconds+=monotonic()-clock;return t
            report=_batch(life,missing,_endpoint_worker,data,budget,prepare=prepare,commit=commit,poll=poll,harvest=harvest)
            if report_sink is not None:report_sink(replace(report,controller_timings={'kind':'endpoint_batch','members':len(jobs),'fresh_members':len(missing),'registration_seconds':registration_seconds,'registration_transactions':registration_transactions,'checkpoint_count':checkpoint_count,'checkpoint_map_bytes':checkpoint_bytes,'checkpoint_harvest_seconds':checkpoint_seconds,'terminal_commit_seconds':terminal_seconds,'total_seconds':monotonic()-started}))
    return {(b,y):l.confirmed(tasks[b,y]) for b,y,q in jobs}
