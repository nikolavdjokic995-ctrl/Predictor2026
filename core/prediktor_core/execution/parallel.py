"""Bounded, ordered spawn pool. Parent alone may commit results."""
from dataclasses import dataclass
from contextlib import contextmanager, ExitStack
from concurrent.futures import ProcessPoolExecutor,wait
import multiprocessing as mp
import os,time
from threadpoolctl import threadpool_limits
from .resources import plan_workers,peak_rss,AutoBudget,WorkerBudget,available_resources
from prediktor_core.common.exceptions import ResourceError

_ENV=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS')
_data=_worker=_stop=_lease_guard=None

def _parent_watchdog():
    """Spawn worker exits itself if its own parent dies; no PID-based kill.
    The parent sentinel is an OS handle, not a reusable numeric process ID.
    Workers never own a ledger. An uncommitted computation may be discarded.
    """
    import threading
    from multiprocessing.connection import wait as wait_handles
    parent=mp.parent_process()
    if parent is None:raise ResourceError('Expected a spawn parent for M1.3 worker')
    def watch():
        wait_handles([parent.sentinel])
        os._exit(71)
    threading.Thread(target=watch,name='m13-parent-watchdog',daemon=True).start()

def _initialize(worker,data,stop,parent_watchdog=False,spool_lease=None):
    global _data,_worker,_stop,_lease_guard
    if parent_watchdog:_parent_watchdog()
    if spool_lease is not None:
        from .spool_guard import acquire_worker_slot
        _lease_guard=acquire_worker_slot(*spool_lease)
    from .shared import materialize
    _data,_worker,_stop=materialize(data),worker,stop

def _execute(job):
    with threadpool_limits(limits=1):value=_worker(_data,job,_stop)
    return value,os.getpid(),peak_rss()

def _execute_fit_group(payloads):
    # CTMC fits are independent; only the controller publishes each result.
    # A bounded group is a transport optimization, not a new scientific task.
    with threadpool_limits(limits=1):
        values=[_worker(_data,job,_stop) for job in payloads]
    return values,os.getpid(),peak_rss()

@dataclass(frozen=True)
class PoolReport:
    planned:int
    workers:int
    dispatched:int
    completed:int
    stopped:bool
    seconds:float
    peaks:dict
    waves:tuple=()
    controller_timings:dict|None=None


@contextmanager
def _spawn_pool(worker,data,w,*,parent_watchdog=False,spool_lease=None):
    """Own one executor and its cancellation event; always join before returning."""
    ctx=mp.get_context('spawn');event=ctx.Event();saved={k:os.environ.get(k) for k in _ENV}
    try:
        for k in _ENV:os.environ[k]='1'
        with ProcessPoolExecutor(max_workers=w,mp_context=ctx,initializer=_initialize,initargs=(worker,data,event,parent_watchdog,spool_lease)) as pool:
            yield pool,event
    finally:
        for k,v in saved.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v


def _drain_pool(jobs,pool,event,w,*,prepare,commit,poll,fit_group=1,prepare_many=None):
    """Bounded wave, committing in original order; no pending futures survive a wave."""
    start=time.monotonic();peaks={};sent=done=0;stopped=False;pending={}
    try:
        while done<sent or sent<len(jobs):
            if poll():stopped=True;event.set()
            while not stopped and len(pending)<w and sent<len(jobs):
                if poll():stopped=True;event.set();break
                if fit_group==1:
                    pending[sent]=(pool.submit(_execute,prepare(jobs[sent])),1);sent+=1
                else:
                    first=sent;group=[];payloads=[]
                    while sent<len(jobs) and len(group)<fit_group:
                        if poll():stopped=True;event.set();break
                        group.append(jobs[sent])
                        if prepare_many is None:payloads.append(prepare(jobs[sent]))
                        sent+=1
                    if stopped and prepare_many is not None:
                        # No task in the collected group has started yet.
                        # Do not dispatch it after a control request.
                        sent=first;break
                    if group:
                        if prepare_many is not None:payloads=prepare_many(group)
                        if len(payloads)!=len(group):raise ResourceError("Worker group preparation count mismatch")
                        pending[first]=(pool.submit(_execute_fit_group,payloads),len(group))
            if not pending:break
            f,n=pending[done]
            if not f.done():wait((f,),timeout=.05);continue
            value,pid,rss=f.result();peaks[pid]=max(peaks.get(pid,0),rss)
            values=[value] if fit_group==1 else value
            if len(values)!=n:raise ResourceError('Worker group result count mismatch')
            del pending[done]
            for item in values:
                commit(jobs[done],item);done+=1
    except BaseException:
        event.set()
        for f,_ in pending.values():f.cancel()
        raise
    return PoolReport(len(jobs),w,sent,done,stopped,time.monotonic()-start,peaks)


def _fixed_pool(jobs,worker,data,budget,*,prepare=lambda x:x,commit=lambda x,y:None,poll=lambda:False,available=None,fit_group=1,prepare_many=None):
    if mp.current_process().name!='MainProcess':raise ResourceError('Nested spawn pools forbidden')
    jobs=tuple(jobs);w=plan_workers(budget,len(jobs),available);start=time.monotonic()
    if not jobs:return PoolReport(0,0,0,0,False,0.,{})
    with _spawn_pool(worker,data,w) as (pool,event):
        report=_drain_pool(jobs,pool,event,w,prepare=prepare,commit=commit,poll=poll,fit_group=fit_group,prepare_many=prepare_many)
    return PoolReport(report.planned,w,report.dispatched,report.completed,report.stopped,time.monotonic()-start,report.peaks)


def _reuse_auto_pool(jobs,worker,data,budget,*,prepare,commit,poll,available,fit_group=1,prepare_many=None):
    """Retain an admitted pool across waves; capacity is not tail length.

    After the initial probe, capacity can only decrease within this call.
    Admission still charges all resident RSS (no optimistic memory credit).
    Re-admission after closing a pool cannot undo a requested reduction.
    """
    import math
    jobs=tuple(jobs);start=time.monotonic();done=sent=largest=0;peaks={};waves=[];stopped=False
    current=0;pool=event=None
    def measure():return available if available is not None else available_resources()
    with ExitStack() as owner:
        while done<len(jobs):
            if poll():stopped=True;break
            wave_start=time.monotonic();avail=measure()
            estimate=max(budget.initial_worker_bytes,math.ceil(max(peaks.values(),default=0)*budget.safety_factor))
            grouped_probe=(fit_group>1 and budget.inline_batch_target_seconds is not None)
            # Ordinary FLUS probes with one worker; only the first expansion
            # after that probe is permitted. Grouped fits start at admitted
            # capacity, then never expand again in this science context.
            expansion=bool(len(waves)==1 and not grouped_probe)
            limit=budget.max_workers if not waves and grouped_probe or expansion else (current or 1)
            fixed=WorkerBudget(estimate,max_workers=limit,headroom_bytes=budget.headroom_bytes)
            remaining_groups=math.ceil((len(jobs)-done)/fit_group)
            try:w=plan_workers(fixed,remaining_groups,avail)
            except ResourceError:
                if not current or current==1:raise
                w=0
            # A smaller final wave needs fewer active workers but not a new
            # executor. Compare admission against active demand, not capacity.
            need=min(current,remaining_groups)
            reason='reuse'
            if current and (w<need or (expansion and w>current)):
                # Preserve the requested shrink even if exiting workers free
                # enough RAM for a larger pool. This eliminates oscillation.
                cap=max(1,w)
                reason='probe_expand' if w>current else 'pressure_shrink'
                owner.close();current=0;pool=event=None
                avail=measure();w=plan_workers(WorkerBudget(estimate,max_workers=cap,headroom_bytes=budget.headroom_bytes),remaining_groups,avail)
            reused=bool(current)
            if not current:
                pool,event=owner.enter_context(_spawn_pool(worker,data,w));current=w
                if reason=='reuse':reason='initial'
            size=1 if not waves else min(len(jobs)-done,w*max(budget.wave_tasks_per_worker,fit_group))
            r=_drain_pool(jobs[done:done+size],pool,event,w,prepare=prepare,commit=commit,poll=poll,fit_group=fit_group,prepare_many=prepare_many)
            sent+=r.dispatched;done+=r.completed;largest=max(largest,r.workers)
            for pid,rss in r.peaks.items():peaks[pid]=max(peaks.get(pid,0),rss)
            waves.append({'workers':w,'pool_capacity':current,'pool_decision':reason,'planned':size,'completed':r.completed,'worker_estimate_bytes':estimate,'available_bytes':avail.memory_bytes,'available_cpus':avail.cpus,'peak_rss_bytes':max(r.peaks.values(),default=0),'seconds':time.monotonic()-wave_start,'pool_reused':reused,'fit_group':fit_group})
            if r.stopped or r.completed!=size:stopped=True;break
    return PoolReport(len(jobs),largest,sent,done,stopped,time.monotonic()-start,peaks,tuple(waves))


def run_pool(jobs,worker,data,budget,*,prepare=lambda x:x,commit=lambda x,y:None,poll=lambda:False,available=None,fit_group=1,prepare_many=None):
    if type(fit_group) is not int or not 1<=fit_group<=16:raise ResourceError('Invalid fit group size')
    if not isinstance(budget,AutoBudget):
        return _fixed_pool(jobs,worker,data,budget,prepare=prepare,commit=commit,poll=poll,available=available,fit_group=fit_group,prepare_many=prepare_many)
    if mp.current_process().name!='MainProcess':raise ResourceError('Nested spawn pools forbidden')
    if budget.reuse_workers:
        return _reuse_auto_pool(jobs,worker,data,budget,prepare=prepare,commit=commit,poll=poll,available=available,fit_group=fit_group,prepare_many=prepare_many)
    import math
    jobs=tuple(jobs);start=time.monotonic();done=sent=largest=0;peaks={};waves=[];stopped=False
    while done<len(jobs):
        if poll():stopped=True;break
        # A new measurement after the previous pool has fully exited. The
        # first real job is committed normally, never repeated as a benchmark.
        avail=available if available is not None else available_resources()
        estimate=max(budget.initial_worker_bytes,math.ceil(max(peaks.values(),default=0)*budget.safety_factor))
        fixed=WorkerBudget(estimate,max_workers=1 if not waves else budget.max_workers,headroom_bytes=budget.headroom_bytes)
        w=plan_workers(fixed,len(jobs)-done,avail)
        size=1 if not waves else min(len(jobs)-done,w*max(budget.wave_tasks_per_worker,fit_group))
        r=_fixed_pool(jobs[done:done+size],worker,data,fixed,prepare=prepare,commit=commit,poll=poll,available=avail,fit_group=fit_group,prepare_many=prepare_many)
        sent+=r.dispatched;done+=r.completed;largest=max(largest,r.workers)
        for pid,rss in r.peaks.items():peaks[pid]=max(peaks.get(pid,0),rss)
        waves.append({'workers':r.workers,'planned':size,'completed':r.completed,'worker_estimate_bytes':estimate,'available_bytes':avail.memory_bytes,'available_cpus':avail.cpus,'peak_rss_bytes':max(r.peaks.values(),default=0),'seconds':r.seconds,'fit_group':fit_group})
        if r.stopped or r.completed!=size:stopped=True;break
    return PoolReport(len(jobs),largest,sent,done,stopped,time.monotonic()-start,peaks,tuple(waves))
