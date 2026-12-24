"""Spawn science batches with parent-only ledger commits and safe-boundary recovery.
Worker checkpoint spool files are not authoritative until parent publication.
"""
from dataclasses import fields, replace
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, uuid
from time import monotonic
import numpy as np
from prediktor_core.bootstrap import BootstrapRunner
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import RunStatus as R, TaskStatus as T
from prediktor_core.ctmc.report import plain
from prediktor_core.flus import simulate
from .durable import register_bootstrap, restore_bootstrap, register_flus, compact_flus_map, array_identity, _flus_registration
from .identity import TaskId
from .lifecycle import SafeInterruption, artifact_path
from .parallel import run_pool, PoolReport
from .shared import share_array


def _bootstrap_worker(data,counts,stop):
    # Each distinct likelihood problem is dispatched at most once per batch.
    from dataclasses import asdict
    from prediktor_core.ctmc import fit_ctmc
    durations,profile,solver=data
    f=fit_ctmc(counts,durations,profile,solver=solver)
    return f.status,f.valid,plain(asdict(f))


def _flus_worker(data,job,stop):
    initial,mask,suits,allowed,phase,profile,experiment,packed_groups,fast_flus=data
    b,year,q,cp,spool=job
    path=Path(spool)
    resume=None if cp is None else {**cp[0],'map':np.load(cp[1],allow_pickle=False)}
    def checkpoint(s):
        # Write fully, then publish a unique immutable name; parent never reads partial files.
        name=f"{len(s['history']):012d}-{uuid.uuid4().hex}"
        tmp=path/(name+'.tmp');final=path/(name+'.npz')
        from prediktor_core.flus.checkpoint_codec import compact_metadata
        with tmp.open('xb') as f:
            np.savez(f,map=compact_flus_map(s['map'],mask,len(q)),metadata=np.asarray(json.dumps(compact_metadata(s),allow_nan=False)))
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,final)
    r=simulate(initial,mask,suits[year],allowed,q,phase=phase,year=year,realization=b,experiment=experiment,profile=profile,should_stop=stop.is_set,resume=resume,checkpoint=checkpoint,packed_groups=packed_groups,fast_flus=fast_flus)
    # Large maps travel by local file, not multiprocessing result pickle.
    result=None
    if r.status.valid_map:
        result=path/'result.npy';np.save(result,compact_flus_map(r.map,mask,len(q)),allow_pickle=False)
    return str(r.status),r.status.terminal,r.status.valid_map,plain({f.name:getattr(r,f.name) for f in fields(r) if f.name!='map'}),None if result is None else str(result)


def _batch(life,jobs,worker,data,budget,*,prepare,commit,poll=None,harvest=lambda:None,scheduler=run_pool,commit_many=None,commit_size=1,group_start=False,dispatch_stats=None):
    """All start/checkpoint/complete/interrupt calls run in the controller process."""
    if life.active:raise IntegrityError('Nested durable batch forbidden')
    l=life.ledger;active=set();life.active=True
    def stopped():
        harvest()
        if poll is not None:poll()
        stopping=life.should_stop()
        if pending_results and (stopping or monotonic()-pending_since>=1.):flush()
        return stopping
    def dispatch(job):
        t,payload=prepare(job);l.start(t);active.add(t)
        if dispatch_stats is not None:dispatch_stats['transactions']+=1;dispatch_stats['tasks']+=1
        return payload
    def dispatch_group(jobs):
        rows=[prepare(job) for job in jobs]
        l.start_fit_group([t for t,_ in rows]);active.update(t for t,_ in rows)
        if dispatch_stats is not None:dispatch_stats['transactions']+=1;dispatch_stats['tasks']+=len(rows)
        return [payload for _,payload in rows]
    pending_results=[];pending_since=0.
    def flush():
        if pending_results:
            for t in commit_many(pending_results):active.remove(t)
            pending_results.clear()
    def publish(job,result):
        nonlocal pending_since
        if commit_many is None:
            t=commit(job,result);active.remove(t)
        else:
            if not pending_results:pending_since=monotonic()
            pending_results.append((job,result))
            if len(pending_results)>=commit_size:flush()
    try:
        report=scheduler(jobs,worker,data,budget,prepare=dispatch,commit=publish,poll=stopped,**({"prepare_many":dispatch_group} if group_start else {}))
        flush();harvest()
        if report.stopped or life.should_stop() or report.completed!=len(jobs):
            raise SafeInterruption('Parallel batch interrupted')
    except BaseException as exc:
        # run_pool has drained/joined children at this point. Keep only confirmed state.
        try:harvest()
        finally:
            for t in active:
                if l.task(t)['state']==T.RUNNING:l.interrupt(t)
            if isinstance(exc,SafeInterruption) and life.state in (R.PAUSING,R.STOPPING):life.settle()
            else:
                with l._transaction():life._set(R.ACTION_REQUIRED if isinstance(exc,IntegrityError) else R.INTERRUPTED,str(exc))
        raise
    finally:life.active=False
    return report


def durable_bootstrap_batch(life,runner,ids,horizons,*,budget,pilot=False,experiment=0,poll=None,report_sink=None,compact_pilot=False,defer_main=False):
    if defer_main and pilot:raise IntegrityError("Deferred weights are limited to main realizations")
    if compact_pilot and not pilot:raise IntegrityError("Compact records are limited to NPI pilots")
    if compact_pilot:
        from prediktor_core.bootstrap.pilot import compact_pilot_record
    ids=tuple(sorted(ids));times=tuple(float(x) for x in horizons);l=life.ledger
    if len(ids)!=len(set(ids)):raise IntegrityError('Duplicate bootstrap IDs')
    from .reuse import register_fit,decode_fit,fit_identity
    from .durable import bootstrap_registration
    from .lifecycle import Outcome
    from .ctmc_policy import solver_from_manifest
    solver=solver_from_manifest(l.manifest())
    table=runner.table
    started=monotonic();fit_seconds=0.;publication_seconds=0.;report=None
    fresh_records={}
    commit_size=getattr(budget,"metadata_commit_batch_size",1) if l.reuse_source is None else 1
    fit_commit_transactions=0;pilot_commit_transactions=0;dispatch_stats={"transactions":0,"tasks":0};sample_draws=0;sample_cache_hits=0;registration_rows=0
    # Keep only small immutable count matrices, not weight vectors. Fixed byte
    # and entry cap protects large domains; exact regeneration on a cache miss.
    counts_cache={};counts_bytes=0;max_counts_bytes=8*1024**2
    def remember(t,counts):
        nonlocal counts_bytes
        if t not in counts_cache and len(counts_cache)<16384 and counts_bytes+counts.nbytes<=max_counts_bytes:
            counts_cache[t]=counts;counts_bytes+=counts.nbytes
    def sample(b):
        nonlocal sample_draws
        sample_draws+=1
        return runner.sample(b,pilot=pilot,experiment=experiment)
    fits={};tasks={};pending=[];registered_fits=set();sample_cache={};sample_bytes=0
    batch_size=getattr(budget,'registration_batch_size',1) if l.reuse_source is None else 1
    for b in ids:
        if poll is not None:poll()
        if life.should_stop():life.settle();raise SafeInterruption('Bootstrap planning interrupted')
        sampled=sample(b);counts=sampled.counts
        if pilot and batch_size>1:
            nbytes=sampled.weights.nbytes+counts.nbytes
            if len(sample_cache)<16384 and sample_bytes+nbytes<=8*1024**2:
                sample_cache[b]=sampled;sample_bytes+=nbytes
        if batch_size==1:
            registration_rows+=2
            ft=register_fit(life,counts,table.durations,runner.profile)
            tasks[b]=register_bootstrap(life,runner,b,times,pilot=pilot,experiment=experiment,fit_task=ft)
        else:
            ft,fk=fit_identity(l.run,counts,table.durations,runner.profile,solver)
            spec=bootstrap_registration(life,runner,b,times,pilot=pilot,experiment=experiment,fit_task=ft)
            tasks[b]=spec[0]
            if ft not in registered_fits:pending.append((ft,fk,()));registered_fits.add(ft);registration_rows+=1
            pending.append(spec);registration_rows+=1
            if len(pending)>=2*batch_size:l.register_many(pending);pending.clear()
        fits[b]=ft;remember(ft,counts)
    if pending:l.register_many(pending)
    registered_fits.clear()
    planning_seconds=monotonic()-started
    missing=[b for b in ids if l.task(tasks[b])['state']!=T.TERMINAL]
    if missing:
        representatives={};already=set()
        # Only store keys and representative IDs, not all sampled arrays/weights.
        for b in missing:
            if poll is not None:poll()
            if life.should_stop():life.settle();raise SafeInterruption('Bootstrap planning interrupted')
            t=fits[b]
            if t not in representatives:
                representatives[t]=b
                if l.confirmed(t) is not None:already.add(t)
        jobs=[t for t in representatives if t not in already]
        def checked_fit(t,res):
            status,valid,md=res
            f=decode_fit(md)
            if status!=f.status or valid!=f.valid:raise IntegrityError('Worker fit identity mismatch')
            return t,status,valid,md
        def commit(t,res):
            nonlocal fit_commit_transactions
            _,status,valid,md=checked_fit(t,res)
            l.complete(t,status,valid=valid,metadata=md);fit_commit_transactions+=1;return t
        def commit_fits(rows):
            nonlocal fit_commit_transactions
            data=[checked_fit(t,res) for t,res in rows]
            l.complete_science_metadata_batch(data);fit_commit_transactions+=1
            return [t for t,_,_,_ in data]
        if jobs:
            scheduler=run_pool
            from .resources import AutoBudget
            if isinstance(budget,AutoBudget):
                from functools import partial
                scheduler=partial(run_pool,fit_group=budget.fit_dispatch_batch_size)
            if isinstance(budget,AutoBudget) and budget.inline_fit_max_seconds is not None:
                from .adaptive_fit import run_adaptive_fits
                scheduler=run_adaptive_fits
            def prepare_fit(t):
                counts=counts_cache.get(t)
                return t,counts if counts is not None else sample(representatives[t]).counts
            fit_started=monotonic()
            report=_batch(life,jobs,_bootstrap_worker,(table.durations,runner.profile,solver),budget,prepare=prepare_fit,commit=commit,poll=poll,scheduler=scheduler,commit_many=commit_fits if commit_size>1 else None,commit_size=commit_size,group_start=isinstance(budget,AutoBudget) and budget.fit_dispatch_batch_size>1 and l.reuse_source is None,dispatch_stats=dispatch_stats)
            fit_seconds=monotonic()-fit_started
        counts_cache.clear()
        publish_started=monotonic()
        # Only reuse exact, confirmed fit versions within this one context
        # (origin, horizons, profile, phase). Each ID still draws its own
        # weights, retains its own diagnostics, and commits independently.
        from prediktor_core.bootstrap.refit import BootstrapResult
        capacity=getattr(budget,'projection_cache_entries',0)
        projections=OrderedDict()
        queued=[];queued_bytes=0;queued_since=0.
        def retain(b,s,record,expected):
            if compact_pilot:
                # Read back and verify the same canonical payload before using
                # the already computed compact projection. Resume still uses
                # full reconstruction and regenerated weights.
                from prediktor_core.bootstrap.weight_storage import verify_weights
                version=l.confirmed(tasks[b])
                if version.metadata!=expected:raise IntegrityError('Fresh pilot metadata mismatch')
                verify_weights(version.metadata['weights'],s.weights)
                fresh_records[b]=record
        def flush_pilots():
            nonlocal pilot_commit_transactions,queued_bytes
            if not queued:return
            l.complete_science_metadata_batch([row for _,_,_,row in queued],start=True)
            pilot_commit_transactions+=1
            for b,s,record,row in queued:retain(b,s,record,row[3])
            queued.clear();queued_bytes=0
        for b in missing:
            if poll is not None:poll()
            if life.should_stop():
                flush_pilots();life.settle();raise SafeInterruption('Bootstrap publication interrupted')
            t=fits[b];v=l.confirmed(t);s=sample_cache.pop(b,None)
            if s is None:s=sample(b)
            else:sample_cache_hits+=1
            hit=t in already or representatives[t]!=b
            key=(t,v.id)
            if key in projections:
                f,hs=projections[key];projections.move_to_end(key)
                r=BootstrapResult(b,runner.phase,table.side,pilot,experiment,s,f,hs,hit)
            else:
                f=decode_fit(v.metadata)
                r=runner.from_fit(b,times,s,f,hit,pilot=pilot,experiment=experiment)
                if capacity:
                    projections[key]=(r.fit,r.horizons)
                    if len(projections)>capacity:projections.popitem(last=False)
            if pilot and commit_size>1:
                if not queued:queued_since=monotonic()
                queued.append((b,s,compact_pilot_record(r) if compact_pilot else None,(tasks[b],r.fit.status,r.fit.valid,r.diagnostics(compact_weights=True))))
                queued_bytes+=s.weights.nbytes+s.counts.nbytes
                if len(queued)>=commit_size or queued_bytes>=8*1024**2 or monotonic()-queued_since>=1.:flush_pilots()
            else:
                md=r.diagnostics(compact_weights=pilot or defer_main)
                life.run_task(tasks[b],lambda *_:Outcome(r.fit.status,r.fit.valid,md,{}))
                if pilot:pilot_commit_transactions+=1
                retain(b,s,compact_pilot_record(r) if compact_pilot else None,md)
        flush_pilots()
        publication_seconds=monotonic()-publish_started
    counts_cache.clear();sample_cache.clear()
    records=[]
    replay_started=monotonic()
    for b in ids:
        if poll is not None:poll()
        if life.should_stop():
            life.settle();raise SafeInterruption('Bootstrap replay interrupted')
        if b in fresh_records:
            records.append(fresh_records.pop(b));continue
        version=l.confirmed(tasks[b])
        record=restore_bootstrap(runner,b,version.metadata,pilot=pilot,experiment=experiment)
        if defer_main:
            from .durable import defer_main_weights
            record=defer_main_weights(record,l,version)
        records.append(compact_pilot_record(record) if compact_pilot else record)
    if report_sink is not None:
        # Timings overlap neither planning nor result publication/replay; fit
        # scheduling includes controller prepare/commit overhead. The residual
        # is identifying previously confirmed fits and other controller work.
        timing={"kind":"bootstrap_batch","phase":runner.phase.name.lower(),"side":table.side,"pilot":pilot,"experiment":experiment,"members":len(ids),"fresh_members":len(missing),"registration_seconds":planning_seconds,"fit_dispatch_commit_seconds":fit_seconds,"publication_seconds":publication_seconds,"replay_seconds":monotonic()-replay_started,"total_seconds":monotonic()-started,"count_cache_bytes":counts_bytes,"metadata_commit_batch_size":commit_size,"fit_commit_transactions":fit_commit_transactions,"pilot_commit_transactions":pilot_commit_transactions,"fit_start_transactions":dispatch_stats["transactions"],"fit_started_tasks":dispatch_stats["tasks"],"registration_rows":registration_rows,"sample_draws_before_replay":sample_draws,"pilot_sample_cache_hits":sample_cache_hits,"pilot_sample_cache_bytes":sample_bytes}
        if report is None:report=PoolReport(0,0,0,0,False,0.,{})
        report_sink(replace(report,controller_timings=timing))
    return tuple(records)


def durable_flus_batch(life,jobs,initial,mask,suits,allowed,*,phase,profile,budget,experiment=0,poll=None,report_sink=None,parents_for=None,fast_flus=False,scenario="reference"):
    jobs=tuple(sorted(jobs,key=lambda j:(j[0],j[1])));l=life.ledger
    if len({(b,y) for b,y,q in jobs})!=len(jobs):raise IntegrityError('Duplicate FLUS IDs')
    # All jobs in a batch share these inputs. The shared-array snapshot below
    # already relies on them staying unchanged throughout the batch. Hash once
    # per array/year rather than once per realization; quotas remain per job.
    started=monotonic()
    common={k:array_identity(x) for k,x in [('initial',initial),('mask',mask),('allowed',allowed)]} if jobs else {}
    static={y:{**common,'S':array_identity(suits[y])} for y in sorted({j[1] for j in jobs})}
    tasks={};pending=[];registration_transactions=0
    batch_size=getattr(budget,'registration_batch_size',1) if l.reuse_source is None else 1
    for b,y,q in jobs:
        spec=_flus_registration(life,TaskId(l.run,phase.name.lower(),'flus',b,y,scenario=scenario),static[y],q,phase=phase,profile=profile,experiment=experiment,parents=() if parents_for is None else parents_for(b,y))
        tasks[b,y]=spec[0];pending.append(spec)
        if len(pending)>=batch_size:
            l.register_many(pending);registration_transactions+=1;pending.clear()
    if pending:l.register_many(pending);registration_transactions+=1
    registration_seconds=monotonic()-started
    missing=[j for j in jobs if l.task(tasks[j[:2]])['state']!=T.TERMINAL]
    if missing:
        with TemporaryDirectory(dir=l.root,prefix='flus-pool-') as d:
            data=(share_array(initial,d),share_array(mask,d),{y:share_array(suits[y],d) for y in sorted({j[1] for j in missing})},share_array(allowed,d),phase,profile,experiment,getattr(budget,'packed_flus_groups',False),fast_flus)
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
                    if status!=md['status'] or not np.array_equal(md['quotas'],job[2]):raise IntegrityError('Worker FLUS result mismatch')
                    l.complete(t,status,valid=valid,metadata=md,sources={} if path is None else {'map.npy':Path(path)})
                del spools[t];terminal_seconds+=monotonic()-clock;return t
            report=_batch(life,missing,_flus_worker,data,budget,prepare=prepare,commit=commit,poll=poll,harvest=harvest)
            if report_sink is not None:report_sink(replace(report,controller_timings={'kind':'flus_batch','members':len(jobs),'fresh_members':len(missing),'registration_seconds':registration_seconds,'registration_transactions':registration_transactions,'checkpoint_count':checkpoint_count,'checkpoint_map_bytes':checkpoint_bytes,'checkpoint_harvest_seconds':checkpoint_seconds,'terminal_commit_seconds':terminal_seconds,'total_seconds':monotonic()-started}))
    return {(b,y):l.confirmed(tasks[b,y]) for b,y,q in jobs}
