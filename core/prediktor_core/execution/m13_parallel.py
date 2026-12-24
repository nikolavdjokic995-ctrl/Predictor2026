"""I8B2: stage-scoped reusable spawn pools with parent-only publication.
A batch never crosses an adaptive look. Resource estimates are admission
heuristics, not OS memory/disk quotas. Workers never open a ledger.
"""
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from contextlib import ExitStack
from threadpoolctl import threadpool_limits
import json,os,shutil,time
import numpy as np
from prediktor_core.bootstrap.blocks import BlockTable
from prediktor_core.bootstrap.weighted import WeightedRunner
from prediktor_core.common.exceptions import IntegrityError,ResourceError
from prediktor_core.flus.endpoint_lp import allocate as lp_allocate,support_mask
from prediktor_core.flus.gaussian_endpoint import allocate as gaussian_allocate
from prediktor_core.flus.contracts import require_map
from prediktor_core.flus.endpoint import actual
from prediktor_core.common.statuses import TaskStatus,RunStatus
from .durable import compact_flus_map,map_storage_dtype
from .lifecycle import Outcome,SafeInterruption
from .parallel import _spawn_pool,_drain_pool,PoolReport
from .resources import peak_rss
from .resources import WorkerBudget,available_resources,plan_workers
from .shared import share_array
from .spool_guard import SpoolGuard,reap_stale_spools

PROTOCOL='m13-stage-pool-v2'
MiB=1024**2

def _quantity_worker(data,b,stop):
    if stop.is_set():return None
    side,ids,cells,counts,durations,k,digest,orig,phase,profile,solver,years,base,exp,bootstrap_method=data
    table=BlockTable(side,ids,cells,counts,durations,k,digest)
    runner=WeightedRunner(table,orig,phase,profile=profile,solver=solver,bootstrap_method=bootstrap_method)
    return runner.realization(b,[y-base for y in years],experiment=exp)

def _spatial_worker(data,job,stop):
    domains,field,max_bytes,phase,exp=data
    b,y,q,path=job
    a,m,H,S,reg=domains[y]
    if stop.is_set():return None
    if field is None:r=lp_allocate(a,m,H,S,q,should_stop=stop.is_set)
    else:r=gaussian_allocate(a,m,H,S,q,reg,field,phase=phase,realization=b,year=y,experiment=exp,should_stop=stop.is_set,max_bytes=max_bytes)
    if r.status=='TECHNICAL_INTERRUPTION':return None
    if r.map is not None:np.save(path,compact_flus_map(r.map,m,len(q)),allow_pickle=False)
    return {'b':b,'year':y,'status':r.status,'metadata':r.metadata,'path':path if r.map is not None else None}

def checked_spatial_outcome(prepared,t,a,m,H,S,q,*,field=None,experiment=0):
    """Parent validates scientific identity, support and quota before publication."""
    if prepared['b']!=t.realization or prepared['year']!=t.year:raise IntegrityError('Worker spatial ID mismatch')
    status=prepared['status'];md=prepared['metadata'];path=prepared['path']
    if status!=md.get('status') or not np.array_equal(md.get('transition_quotas'),q):raise IntegrityError('Worker spatial metadata mismatch')
    if field is not None and (md.get('field')!=field.to_dict() or md.get('phase')!=t.phase or md.get('realization')!=t.realization or md.get('year')!=t.year or md.get('experiment')!=experiment):raise IntegrityError('Worker field identity mismatch')
    if status=='EXACT_CONVERGENCE':
        if path is None:raise IntegrityError('Worker did not produce exact map')
        z=require_map(np.load(path,allow_pickle=False),m,len(q),preserve_storage=True)
        if not np.array_equal(actual(a,z,len(q),m),q) or not support_mask(a,m,H,S).reshape(len(q),-1)[z[m],np.flatnonzero(m)].all():raise IntegrityError('Worker map violates support or quotas')
        return Outcome(status,True,md,{'map.npy':Path(path)})
    if path is not None:raise IntegrityError('Unexpected map for failed worker')
    # For an already certified feasible member a failed allocation must stay
    # failed; the existing finish/evaluation gates reject it, not replace it.
    return Outcome(status,False,md,{})

class BatchExecutor:
    def __init__(self,split,workers,memory_reserve,disk_reserve,*,auto=False):
        self.split=split;self.life=split.life;self.l=self.life.ledger
        self.workers=workers;self.memory_reserve=memory_reserve;self.disk_reserve=disk_reserve
        if any(type(x)!=int or x<1 for x in (workers,memory_reserve,disk_reserve)):raise ResourceError('Invalid batch resource policy')
        if type(auto)!=bool:raise ResourceError('Invalid automatic execution policy')
        self.auto=auto;self.owner=ExitStack();self.stage=None;self.pool=None;self.data=None;self.spool=None;self.spool_guard=None;self.capacity=0;self.mode=None;self.probe_seconds=None
        stale=reap_stale_spools(self.l.root)
        if stale:
            with (self.l.root/'m13_spool_recovery.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'time':time.time(),'results':stale},sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
    def close(self):
        # Join workers before deleting their memory-mapped files (also on Windows).
        try:self.owner.close()
        finally:
            self.stage=None;self.pool=None;self.data=None;self.spool=None;self.spool_guard=None;self.capacity=0;self.mode=None;self.probe_seconds=None
    def _stage(self,name):
        if self.stage!=name:
            self.close();self.stage=name
    def _scratch(self):
        if self.spool is None:
            self.spool=mkdtemp(dir=self.l.root,prefix=f'm13-{self.stage}-spool-')
            # No unconditional TemporaryDirectory cleanup: if a lease proof
            # fails, ExitStack must retain the data, not delete it anyway.
            self.spool_guard=SpoolGuard(self.spool);self.owner.callback(self.spool_guard.close)
        return self.spool
    def _pending(self,t):
        return not self.split._exists(t) or self.l.task(t)['state']!=TaskStatus.TERMINAL
    def _disk(self,extra=0):
        if shutil.disk_usage(self.l.root).free<self.disk_reserve+extra:raise ResourceError('M1.3 batch disk reserve/estimate not met')
    def _budget(self,n,worker_bytes):
        b=WorkerBudget(worker_bytes,max_workers=self.workers,headroom_bytes=self.memory_reserve)
        # First admission before scratch; existing workers remain charged to the OS.
        # Do not charge a second complete pool when retaining the admitted one.
        if self.pool is None:plan_workers(b,n)
        elif available_resources().memory_bytes<self.memory_reserve:raise ResourceError('M1.3 retained pool memory reserve not met')
        return b
    def _run(self,jobs,worker,make_data,budget,commit,stage,*,inline):
        last_check=0.
        def poll():
            nonlocal last_check
            if self.life.should_stop():return True
            now=time.monotonic()
            if now-last_check>=.5:
                self._disk()
                if available_resources().memory_bytes<self.memory_reserve:raise ResourceError('M1.3 runtime memory reserve not met; resume when resources permit')
                last_check=now
            return False
        def publish(job,value):
            if self.life.should_stop():raise SafeInterruption('M1.3 stopped before parent commit')
            if value is None:raise IntegrityError('Unexpected empty worker result')
            self._disk();commit(job,value)
        # Technical evidence only: not part of scientific report/cache key.
        def log(row):
            with (self.l.root/'m13_parallel.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'protocol':PROTOCOL,'stage':stage,**row},sort_keys=True)+'\n')
                f.flush();os.fsync(f.fileno())
        class InlineStop:
            def is_set(self):return poll()
        try:
            start=time.monotonic();done=sent=0;peaks={};reused=self.pool is not None;probe=0
            if self.mode is None:
                w=plan_workers(budget,len(jobs));self.mode='spawn'
                if self.auto:
                    # The probe is the first real job, not an extra draw.
                    if poll():raise SafeInterruption('Stopped before execution probe')
                    t=time.monotonic()
                    with threadpool_limits(limits=1):value=worker(inline,jobs[0],InlineStop())
                    self.probe_seconds=time.monotonic()-t;publish(jobs[0],value);done=sent=1;probe=1;peaks[os.getpid()]=peak_rss()
                    # Conservative startup heuristic, not an optimized threshold.
                    # Decide once per stage; resume may remeasure pending work.
                    self.mode='spawn' if w>1 and self.probe_seconds>=.25 and self.probe_seconds*(len(jobs)-1)>=2.0 else 'inline'
            if done<len(jobs) and self.mode=='inline':
                event=InlineStop()
                for job in jobs[done:]:
                    if poll():break
                    sent+=1
                    with threadpool_limits(limits=1):value=worker(inline,job,event)
                    publish(job,value);done+=1;peaks[os.getpid()]=peak_rss()
                report=PoolReport(len(jobs),1,sent,done,done!=len(jobs),time.monotonic()-start,peaks)
            elif done<len(jobs):
                if self.pool is None:
                    self.capacity=plan_workers(budget,len(jobs)-done)
                    self.data=make_data()
                    self.pool,self.event=self.owner.enter_context(_spawn_pool(worker,self.data,self.capacity,parent_watchdog=True,spool_lease=self.spool_guard.configure(self.capacity)))
                # _drain_pool does not send work beyond the given adaptive group.
                r=_drain_pool(jobs[done:],self.pool,self.event,self.capacity,prepare=lambda x:x,commit=publish,poll=poll)
                for pid,rss in r.peaks.items():peaks[pid]=max(peaks.get(pid,0),rss)
                report=PoolReport(len(jobs),self.capacity,sent+r.dispatched,done+r.completed,r.stopped,time.monotonic()-start,peaks)
            else:report=PoolReport(len(jobs),1,sent,done,False,time.monotonic()-start,peaks)
        except BaseException as exc:
            self.close() # join before leaving the parent ledger scope
            if self.life.state==RunStatus.RUNNING:
                with self.l._transaction():self.life._set(RunStatus.ACTION_REQUIRED if isinstance(exc,IntegrityError) else RunStatus.INTERRUPTED,str(exc))
            # Do not mask the original error if the evidence disk is full.
            try:log({'status':'ABORTED','planned':len(jobs),'error_type':type(exc).__name__,'reason':str(exc)})
            except OSError:pass
            raise
        log(dict(asdict(report),mode=self.mode,pool_reused=reused,probe_jobs=probe,probe_seconds=self.probe_seconds))
        if report.stopped or report.completed!=len(jobs) or self.life.should_stop():raise SafeInterruption('M1.3 batch stopped')
    def quantities(self,ids):
        s=self.split;ids=tuple(ids)
        if len(set(ids))!=len(ids) or any(b not in s.ids for b in ids):raise IntegrityError('Invalid quantity batch IDs')
        ids=tuple(b for b in ids if self._pending(s.task('split_quantity',b)))
        if not ids:return
        if self.life.should_stop():raise SafeInterruption('M1.3 quantity dispatch stopped')
        self._stage('quantity')
        t=s.runner.table;k=t.K;arrays=(t.ids,t.cell_counts,t.counts)
        # Estimate includes full mapped history, Newton workspace and numerical
        # library/process overhead; no optimistic shared-RSS credit.
        estimate=512*MiB+sum(a.nbytes for a in arrays)+128*k**4+32*t.M+32*min(t.M,256)*len(t.durations)*k*k
        budget=self._budget(len(ids),estimate)
        self._disk(len(ids)*(65536+256*k*k*len(s.years)))
        def make_data():
            self._disk(sum(a.nbytes for a in arrays)+len(ids)*(65536+256*k*k*len(s.years)))
            tmp=self._scratch()
            return (t.side,*(share_array(a,tmp) for a in arrays),t.durations,k,t.digest,s.runner.origin_counts,s.runner.phase,s.runner.profile,s.runner.solver,s.years,s.base,s.exp,s.runner.bootstrap_method)
        # Materialize only for inline/real probe. Read-only parent arrays already verified.
        inline=(t.side,*arrays,t.durations,k,t.digest,s.runner.origin_counts,s.runner.phase,s.runner.profile,s.runner.solver,s.years,s.base,s.exp,s.runner.bootstrap_method)
        self._run(ids,_quantity_worker,make_data,budget,lambda b,r:s.quantity(b,prepared=r),'quantity',inline=inline)
    def spatial(self,jobs):
        s=self.split;jobs=tuple(jobs)
        if len(set(jobs))!=len(jobs):raise IntegrityError('Duplicate spatial batch ID')
        jobs=tuple((b,y) for b,y in jobs if self._pending(s.spatial_task(b,y)))
        if not jobs:return
        if self.life.should_stop():raise SafeInterruption('M1.3 spatial dispatch stopped')
        self._stage('spatial')
        sel=self.l.confirmed(s.task('split_selection'))
        if sel is None or any(b not in sel.metadata['selected'] or y not in s.years for b,y in jobs):raise IntegrityError('Unselected parallel map')
        ref=s.domains[s.years[0]];k=ref.registry.size;cells=ref.mask.size
        ys=s.years;field=getattr(s,'field',None);max_bytes=getattr(s,'max_bytes',0)
        shared=ref.initial.nbytes+ref.mask.nbytes+sum(s.domains[y].allowed.nbytes+s.domains[y].suitability.nbytes for y in ys)
        # LP may materialize dense edges plus HiGHS sparse structures and
        # solver workspaces. This is deliberately a conservative heuristic.
        estimate=512*MiB+shared+160*k*cells+(max_bytes if field is not None else 0)
        budget=self._budget(len(jobs),estimate)
        result_bytes=(len(jobs)+self.workers+1)*(cells*map_storage_dtype(k).itemsize+65536+128*k*k)
        self._disk(result_bytes)
        tmp=self._scratch()
        def make_data():
            self._disk(shared+result_bytes)
            a=share_array(ref.initial,tmp);m=share_array(ref.mask,tmp)
            domains={y:(a,m,share_array(s.domains[y].allowed,tmp),share_array(s.domains[y].suitability,tmp),s.domains[y].registry) for y in ys}
            return (domains,field,max_bytes,s.runner.phase.name.lower(),s.exp)
        inline=({y:(ref.initial,ref.mask,s.domains[y].allowed,s.domains[y].suitability,s.domains[y].registry) for y in ys},field,max_bytes,s.runner.phase.name.lower(),s.exp)
        payload=[]
        for b,y in jobs:
            v=self.l.confirmed(s.task('split_quantity',b));q=np.asarray(v.metadata['horizons'][str(y)]['quotas'],np.int64)
            payload.append((b,y,q,str(Path(tmp)/f'map_{b}_{y}.npy')))
        def commit(job,r):
            b,y,_,path=job
            if r['path'] is not None and r['path']!=path:raise IntegrityError('Unexpected worker spool path')
            v=s.spatial(b,y,prepared=r)
            if r['path'] is not None:Path(path).unlink()
            if v.metadata['status']!='EXACT_CONVERGENCE':raise IntegrityError('Selected feasible map failed; no replacement')
        self._run(payload,_spatial_worker,make_data,budget,commit,'spatial',inline=inline)
