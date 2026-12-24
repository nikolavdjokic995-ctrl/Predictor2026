"""Durable reference FLUS adapter; separate immutable task input identity."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib, numpy as np,scipy
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import RealizationStatus as RS
from prediktor_core.flus import simulate
from prediktor_core.ctmc.report import plain
from .identity import cache_key
from .lifecycle import Outcome,SafeInterruption,artifact_path


def array_identity(a):
    a=np.ascontiguousarray(a);return {'dtype':a.dtype.str,'shape':a.shape,'sha256':hashlib.sha256(memoryview(a).cast('B') if a.size else b'').hexdigest()}


def map_storage_dtype(K):
    """Smallest signed integer storing -1 and every internal class index."""
    from prediktor_core.common.types import integer
    K=integer(K,'class count')
    if K<1 or K-1>np.iinfo(np.int64).max:raise IntegrityError('Invalid compact map class axis')
    return next(np.dtype(d) for d in (np.int8,np.int16,np.int32,np.int64) if K-1<=np.iinfo(d).max)


def compact_flus_map(a,mask,K):
    """Lossless terminal-map encoding. Never narrow original LULC codes."""
    from prediktor_core.flus import require_map
    a=require_map(a,mask,K,preserve_storage=True)
    return a.astype(map_storage_dtype(K),copy=False)


def map_identity(a):
    """Canonical numerical map identity, independent of signed storage width.

    Original FLUS returned native Int64. Preserve all existing downstream
    cache keys, including mixed legacy/compact resume and sensitivity plans.
    Physical file checksums still include the actual encoded dtype.
    """
    if a is None:return None
    a=np.asarray(a)
    if a.ndim!=2 or a.dtype.kind not in "iu" or (a.dtype.kind=="u" and a.size and int(a.max())>np.iinfo(np.int64).max):
        raise IntegrityError("Invalid numerical map identity input")
    return array_identity(a.astype(np.int64,copy=False))


def _flus_registration(life,t,static,quotas,*,phase,profile,experiment=0,parents=()):
    if t.stage!='flus' or t.phase!=phase.name.lower():raise IntegrityError('FLUS task mismatch')
    p={k:x for k,x in profile.to_dict().items() if k.startswith(('flus_','cars_','threshold_')) or k=='master_seed'};l=life.ledger;ck=cache_key('flus',inputs={**static,'quotas':array_identity(quotas)},parameters={'profile':p,'phase':int(phase),'year':t.year,'realization':t.realization,'experiment':experiment},versions={'core':NUMERICAL_VERSION,'numpy':np.__version__,'scipy':scipy.__version__});return t,ck,tuple(parents)


def _register_flus_identity(life,t,static,quotas,**options):
    t,ck,parents=_flus_registration(life,t,static,quotas,**options)
    life.ledger.register(t,ck,parents=parents)
    return t


def register_flus(life,t,initial,mask,S,allowed,quotas,*,phase,profile,experiment=0,parents=()):
    static={k:array_identity(x) for k,x in [('initial',initial),('mask',mask),('S',S),('allowed',allowed)]}
    return _register_flus_identity(life,t,static,quotas,phase=phase,profile=profile,experiment=experiment,parents=parents)


def durable_flus(life,t,initial,mask,S,allowed,quotas,*,phase,profile,experiment=0,parents=(),poll=None,fast_flus=False):
    register_flus(life,t,initial,mask,S,allowed,quotas,phase=phase,profile=profile,experiment=experiment,parents=parents)
    l=life.ledger
    with TemporaryDirectory(dir=l.root,prefix='flus-stage-') as d:
        root=Path(d)
        def work(cp,publish,stop):
            state=None if cp is None else {**cp.metadata,'map':np.load(artifact_path(l,cp,'map.npy'),allow_pickle=False)}
            def checkpoint(s):
                from prediktor_core.flus.checkpoint_codec import compact_metadata
                path=root/'checkpoint.npy';np.save(path,compact_flus_map(s['map'],mask,len(quotas)),allow_pickle=False);publish(compact_metadata(s),{'map.npy':path})
            def stopped():
                if poll and not stop():poll()
                return stop()
            r=simulate(initial,mask,S,allowed,quotas,phase=phase,year=t.year,realization=t.realization,experiment=experiment,profile=profile,should_stop=stopped,resume=state,checkpoint=checkpoint,fast_flus=fast_flus)
            if not r.status.terminal:raise SafeInterruption(r.reason)
            sources={}
            if r.status.valid_map:path=root/'result.npy';np.save(path,compact_flus_map(r.map,mask,len(quotas)),allow_pickle=False);sources={'map.npy':path}
            return Outcome(r.status,r.status.valid_map,{k:plain(v) for k,v in asdict(r).items() if k!='map'},sources)
        return life.run_task(t,work)


def bootstrap_identity(run,runner,b,horizons,*,pilot=False,experiment=0,solver="reference"):
    from .ctmc_policy import solver_parameters
    from .identity import TaskId
    times=tuple(float(x) for x in horizons);t=TaskId(run,runner.phase.name.lower(),'pilot' if pilot else 'bootstrap',int(b),variant=f'side{runner.table.side}-exp{experiment}')
    ck=cache_key(t.stage,inputs={'table':runner.table.digest,'origin':runner.origin_counts.tolist()},parameters={'profile':{k:x for k,x in runner.profile.to_dict().items() if k.startswith(('ctmc_','probability_')) or k=='master_seed'},'horizons':times,'b':b,'pilot':pilot,'experiment':experiment,**solver_parameters(solver)},versions={'core':NUMERICAL_VERSION,'numpy':np.__version__,'scipy':scipy.__version__});
    return t,ck


def bootstrap_registration(life,runner,b,horizons,*,pilot=False,experiment=0,fit_task):
    from .identity import TaskId
    from .ctmc_policy import solver_from_manifest
    l=life.ledger;t,ck=bootstrap_identity(l.run,runner,b,horizons,pilot=pilot,experiment=experiment,solver=solver_from_manifest(l.manifest()))
    from .dependencies import existing
    parents=(fit_task,)+existing(l,TaskId(l.run,t.phase,'verify'),*( () if pilot else (TaskId(l.run,t.phase,'base_ctmc'),TaskId(l.run,t.phase,'npi',variant=f'exp{experiment}'))))
    return t,ck,parents


def register_bootstrap(life,runner,b,horizons,*,pilot=False,experiment=0,fit_task):
    t,ck,parents=bootstrap_registration(life,runner,b,horizons,pilot=pilot,experiment=experiment,fit_task=fit_task)
    life.ledger.register(t,ck,parents=parents)
    return t


@dataclass(frozen=True, eq=False)
class DeferredMainSample:
    """Controller-scoped view of confirmed main weights; no retained weight array.

    The ledger must remain open. Each access verifies the pinned version and
    returns a fresh immutable array; counts and small statistics remain resident.
    """
    ledger: object
    version_id: str
    version_digest: str
    block_count: int
    counts: np.ndarray
    n_b: int
    distinct: int

    @property
    def weights(self):
        from prediktor_core.bootstrap.weight_storage import decode_weights
        from prediktor_core.common.types import immutable_array
        if self.ledger.db is None:
            raise IntegrityError('Deferred main weights require an open ledger')
        v = self.ledger.version_metadata(self.version_id)
        if v.digest != self.version_digest or v.kind != 'result' or v.metadata.get('pilot') is not False:
            raise IntegrityError('Deferred main weight version changed')
        return immutable_array(decode_weights(v.metadata['weights'], self.block_count))


def defer_main_weights(record, ledger, version):
    if record.pilot or version.kind != 'result' or version.metadata.get('pilot') is not False:
        raise IntegrityError('Only confirmed main bootstrap weights may be deferred')
    sample = record.sample
    return replace(record, sample=DeferredMainSample(ledger, version.id, version.digest,
                   len(sample.weights), sample.counts, sample.n_b, sample.distinct))


def durable_bootstrap(life,runner,b,horizons,*,pilot=False,experiment=0,defer_weights=False):
    times=tuple(float(x) for x in horizons)
    from .reuse import fit_cached,register_fit
    sample=runner.sample(b,pilot=pilot,experiment=experiment)
    ft=register_fit(life,sample.counts,runner.table.durations,runner.profile)
    t=register_bootstrap(life,runner,b,times,pilot=pilot,experiment=experiment,fit_task=ft)
    if life.ledger.task(t)['state']!='TERMINAL':
        fit,hit=fit_cached(life,sample.counts,runner.table.durations,runner.profile)
        r=runner.from_fit(b,times,sample,fit,hit,pilot=pilot,experiment=experiment)
    def work(*_):return Outcome(r.fit.status,r.fit.valid,r.diagnostics(compact_weights=pilot or defer_weights),{})
    version=life.run_task(t,work)
    record=restore_bootstrap(runner,b,version.metadata,pilot=pilot,experiment=experiment)
    return defer_main_weights(record,life.ledger,version) if defer_weights else record


def restore_bootstrap(runner,b,md,*,pilot=False,experiment=0,_fresh_sample=None):
    from prediktor_core.bootstrap.refit import BootstrapResult,HorizonResult
    from prediktor_core.ctmc.optimization import CTMCFitResult,StartResult
    from prediktor_core.ctmc.projection import CTMCProjection
    from prediktor_core.common.types import immutable_array
    # Internal fresh-sample path only: caller just generated this exact ID.
    # On restart or replay, regenerate and verify as before.
    sample=runner.sample(b,pilot=pilot,experiment=experiment) if _fresh_sample is None else _fresh_sample
    from prediktor_core.bootstrap.weight_storage import verify_weights
    verify_weights(md['weights'],sample.weights)
    def arr(a):return None if a is None else immutable_array(np.asarray(a,float))
    f=md['fit'];starts=tuple(StartResult(**{**s,'initial_rates':arr(s['initial_rates']),'generator':arr(s['generator'])}) for s in f['starts']);fit=CTMCFitResult(arr(f['generator']),f['log_likelihood'],f['selected_start'],starts,f['status'],tuple(f['warnings']));hs=[]
    for h in md['horizons']:
        p=h['projection'];pr=None if p is None else CTMCProjection(p['horizon'],arr(p['transition_probabilities']),arr(p['fractions']),arr(p['expected_endpoint_counts']));hs.append(HorizonResult(h['horizon'],pr,h['status'],h['message']))
    return BootstrapResult(b,runner.phase,runner.table.side,pilot,experiment,sample,fit,tuple(hs),md['cache_hit'])


def durable_base(life,v,profile):
    from .identity import TaskId
    from prediktor_core.ctmc.report import phase_ctmc_report,phase_ctmc_inputs
    from .reuse import register_fit,fit_cached
    from .ctmc_policy import solver_parameters,solver_from_manifest
    l=life.ledger;t=TaskId(l.run,v.phase,'base_ctmc');ck=cache_key('base_ctmc',inputs={'phase':v.metadata['phase_input_digest']},parameters={**profile.to_dict(),**solver_parameters(solver_from_manifest(l.manifest()))},versions={'core':NUMERICAL_VERSION,'numpy':np.__version__,'scipy':scipy.__version__});
    from .dependencies import existing
    C,dt,_,_=phase_ctmc_inputs(v);ft=register_fit(life,C,dt,profile);fit,_=fit_cached(life,C,dt,profile)
    l.register(t,ck,parents=existing(l,TaskId(l.run,v.phase,'verify'))+(ft,))
    def work(*_):
        r=phase_ctmc_report(v,profile,fit=fit);return Outcome(r['status'],r['generator'] is not None,r,{})
    return life.run_task(t,work).metadata


def _npi_key(v,profile,experiment,solver="reference"):
    from .ctmc_policy import solver_parameters
    m=v.domains.calibration_mask
    history=[(y,array_identity(v.classes.encode(r.values,m))) for y,r in v.historical]
    origin=np.bincount(v.initial_lulc[v.domains.simulation_mask],minlength=v.classes.size)
    params={k:x for k,x in profile.to_dict().items() if k.startswith(('ctmc_','probability_','pilot_')) or k=='master_seed'}
    return cache_key('npi',inputs={'phase':v.phase,'history':history,'mask':array_identity(m),'origin':origin.tolist(),'classes':v.classes.codes},parameters={'profile':params,'experiment':experiment,**solver_parameters(solver)},versions={'core':NUMERICAL_VERSION,'numpy':np.__version__,'scipy':scipy.__version__})


def _reuse_npi(life,v,t,ck,profile,experiment,poll,aggregation_backend="numpy"):
    """Preflight all source pilot identities before importing any task.
    No source NPI is accepted without its matching current pilot dependencies.
    Unsuccessful fits fall back to the normal procedure.
    """
    from prediktor_core.bootstrap import from_verified,BootstrapRunner
    from prediktor_core.bootstrap.npi import pilot_plan
    from prediktor_core.rng.streams import Phase
    from .reuse import fit_identity
    from .identity import TaskId
    from .dependencies import existing
    l=life.ledger;reuse=l.reuse_source
    if reuse is None:return None
    source=reuse.candidate(t,ck)
    if source is None:return None
    plan=pilot_plan(v.domains.calibration_mask,[y for y,_ in v.historical])
    md=source.metadata;levels=md['levels'];n=levels[-1]['planned'] if levels else 0
    if not plan.feasible or (n and n not in profile.pilot_sizes):raise IntegrityError('Incompatible NPI reuse plan')
    origin=np.bincount(v.initial_lulc[v.domains.simulation_mask],minlength=v.classes.size)
    specs=[];phase=Phase[v.phase.upper()]
    for side in plan.sides if n else ():
        runner=BootstrapRunner(from_verified(v,side),origin,phase,profile=profile,aggregation_backend=aggregation_backend)
        for b in range(1,n+1):
            if poll and poll():raise SafeInterruption('NPI reuse preflight interrupted')
            sample=runner.sample(b,pilot=True,experiment=experiment)
            ft,fk=fit_identity(l.run,sample.counts,runner.table.durations,profile)
            pt,pk=bootstrap_identity(l.run,runner,b,plan.horizons,pilot=True,experiment=experiment)
            if reuse.candidate(ft,fk) is None or reuse.candidate(pt,pk) is None:return None
            specs.append((ft,fk,pt,pk))
    verify=existing(l,TaskId(l.run,v.phase,'verify'));parents=list(verify)
    for ft,fk,pt,pk in specs:
        if poll and poll():raise SafeInterruption('NPI reuse interrupted')
        l.register(ft,fk);l.register(pt,pk,parents=(ft,)+verify)
        if l.confirmed(pt) is None:raise IntegrityError('Pilot reuse did not confirm')
        parents.append(pt)
    l.register(t,ck,parents=tuple(parents))
    reuse.try_import(l,t,ck,allow_npi=True)
    result=l.confirmed(t)
    if result is None:raise IntegrityError('NPI reuse did not confirm')
    return result.metadata


def durable_pilots(life,v,*,profile,experiment=0,budget=None,poll=None,report_sink=None,aggregation_backend="numpy"):
    from functools import partial
    from .identity import TaskId
    from prediktor_core.bootstrap import from_verified_pilots
    from .ctmc_policy import solver_from_manifest
    l=life.ledger;t=TaskId(l.run,v.phase,'npi',variant=f'exp{experiment}');ck=_npi_key(v,profile,experiment,solver_from_manifest(l.manifest()))
    from .dependencies import existing,phase_tasks
    if existing(l,t):
        if l.task(t)['cache_key']!=ck:raise IntegrityError('Changed NPI identity')
        if l.task(t)['state']=='TERMINAL':return l.confirmed(t).metadata
    else:
        reused=_reuse_npi(life,v,t,ck,profile,experiment,poll,aggregation_backend)
        if reused is not None:return reused
    from .progress import expand_pilot
    on_level=lambda n:expand_pilot(l,v.phase,n)
    def boundary():
        if poll is not None:poll()
        if life.should_stop():
            life.settle()
            raise SafeInterruption('Pilot interrupted at realization boundary')
    def serial_record(*args,**kwargs):
        # Poll even for previously confirmed IDs; run_task's fast path
        # deliberately returns cached results before checking lifecycle state.
        boundary()
        record=durable_bootstrap(life,*args,**kwargs)
        boundary()
        return record
    if budget is None:
        r=from_verified_pilots(v,profile=profile,experiment=experiment,record_provider=serial_record,on_level_plan=on_level,aggregation_backend=aggregation_backend)
    else:
        from .parallel_durable import durable_bootstrap_batch
        r=from_verified_pilots(v,profile=profile,experiment=experiment,batch_provider=partial(durable_bootstrap_batch,life,budget=budget,poll=poll,report_sink=report_sink,compact_pilot=True),on_level_plan=on_level,aggregation_backend=aggregation_backend)
    boundary()
    parents=existing(l,TaskId(l.run,v.phase,'verify'))+tuple(p for p in phase_tasks(l,v.phase,('pilot',)) if p.variant.endswith(f'-exp{experiment}'))
    l.register(t,ck,parents=parents)
    return life.run_task(t,lambda *_:Outcome(r['status'],r['side'] is not None,r,{})).metadata
