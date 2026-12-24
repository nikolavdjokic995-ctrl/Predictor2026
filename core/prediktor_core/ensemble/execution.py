"""Reference sequential CTMC–FLUS execution with separate terminal statuses.
In-memory development interface; durable publishing and restart are later work.
"""
from dataclasses import dataclass
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.common.statuses import RealizationStatus as RS
from prediktor_core.common.exceptions import NumericalError,IntegrityError
from prediktor_core.rng.streams import Phase
from prediktor_core.bootstrap import from_verified,BootstrapRunner
from prediktor_core.ctmc import phase_ctmc_report,largest_remainder
from prediktor_core.flus import hard_allowed,simulate

@dataclass(eq=False)
class Member:
    realization:int
    year:int
    status:RS
    fractions:np.ndarray|None=None
    quotas:np.ndarray|None=None
    result:object=None
    @property
    def map(self):return None if self.result is None else self.result.map

@dataclass(eq=False)
class EnsembleResult:
    phase:str
    phase_digest:str
    class_codes:tuple
    years:tuple
    planned_ids:tuple
    base:dict
    bootstraps:tuple
    members:tuple
    complete:bool
    profile:object
    experiment:int
    rf_digest:str
    allocation_strategy:str="reference"
    def validity(self,year):
        if year not in self.years or len(set(self.planned_ids))!=len(self.planned_ids):raise IntegrityError('Invalid ensemble horizon or planned IDs')
        all_rows=[m for m in self.members if m.year==year];seen=[m.realization for m in all_rows]
        if len(set(seen))!=len(seen) or not set(seen)<=set(self.planned_ids):raise IntegrityError('Duplicate or unplanned member')
        if self.complete and (set(seen)!=set(self.planned_ids) or any(not m.status.terminal for m in all_rows)):raise IntegrityError('Incomplete terminal horizon')
        rows=[m for m in all_rows if m.status.terminal];G={r.realization for r in self.bootstraps if r.fit.valid};Q={m.realization for m in rows if m.fractions is not None};T={m.realization for m in rows if m.quotas is not None};F={m.realization for m in rows if m.result is not None and m.result.hard_flow==m.result.rf_flow==sum(m.quotas)};L={m.realization for m in rows if m.status.valid_map};E={m.realization for m in rows if m.status==RS.EXACT_CONVERGENCE};D=L-E
        sets={'G':G,'Q':Q,'T':T,'F':F,'L':L,'E':E,'D':D}
        if not E<=L<=F<=T<=Q<=G<=set(self.planned_ids):raise IntegrityError('Invalid nested ensemble sets')
        return {'complete':self.complete and len(rows)==len(self.planned_ids),'sets':{k:sorted(x) for k,x in sets.items()},'counts':{k:len(x) for k,x in sets.items()},'planned':len(self.planned_ids)}


def rf_identity(rf):
    import hashlib
    from prediktor_core.inputs.identity import configuration_digest
    return configuration_digest({'phase':rf.report['phase_input_digest'],'parameters':rf.report['parameters'],'suitability':{str(y):hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for y,x in rf.suitability.items()}})

def run_ensemble(v,rf,side,*,profile=REFERENCE_PROFILE,experiment=0,should_stop=None,lifecycle=None,budget=None,report_sink=None,aggregation_backend="numpy",fast_flus=False,defer_main_weights=False,allocation_strategy="reference"):
    from prediktor_core.flus.endpoint import PROTOCOL,fixed_round
    if allocation_strategy not in ("reference",PROTOCOL):raise IntegrityError("Unknown allocation strategy")
    endpoint=allocation_strategy==PROTOCOL
    if endpoint and (lifecycle is None or budget is None or fast_flus):raise IntegrityError("Experimental endpoint requires durable parallel execution without fast_flus")
    if endpoint and lifecycle.ledger.manifest().get("allocation_methodology") != endpoint_methodology():raise IntegrityError("Experimental endpoint requires frozen methodology manifest")
    if not endpoint and lifecycle is not None and "allocation_methodology" in lifecycle.ledger.manifest():raise IntegrityError("Reference route not admitted in endpoint run")
    if defer_main_weights and lifecycle is None:raise IntegrityError('Deferred main weights require a durable lifecycle')
    if rf.report['phase_input_digest']!=v.metadata['phase_input_digest'] or tuple(rf.report['class_codes'])!=v.classes.codes:raise IntegrityError('RF phase mismatch')
    from prediktor_core.execution.durable import durable_base,durable_bootstrap,durable_flus
    from prediktor_core.execution import TaskId,cache_key,Outcome,artifact_path,SafeInterruption
    from prediktor_core.flus.simulation import FLUSResult
    from prediktor_core.execution.dependencies import existing
    m=v.domains.simulation_mask;K=v.classes.size;phase=Phase[v.phase.upper()];base=phase_ctmc_report(v,profile) if lifecycle is None else durable_base(lifecycle,v,profile)
    if base['generator'] is None:raise NumericalError('Base CTMC calibration failed')
    runner=BootstrapRunner(from_verified(v,side),base['origin_counts'],phase,profile=profile,aggregation_backend=aggregation_backend);years=tuple(v.targets);ids=tuple(range(1,profile.ensemble_size+1));records=[];members=[];A=hard_allowed(v.initial_lulc,m,K,v.no_change,v.destination_masks,v.transition_allowed)
    if lifecycle is not None:
        l=lifecycle.ledger;t=TaskId(l.run,v.phase,'ensemble_plan');plan={'phase':v.metadata['phase_input_digest'],'rf':rf_identity(rf),'side':side,'years':years,'B':len(ids),'profile':profile.to_dict(),'experiment':experiment};
        if endpoint:plan['allocation_methodology']=endpoint_methodology()
        ck=cache_key('ensemble_plan',inputs=plan,parameters={},versions={'schema':1});l.register(t,ck,parents=existing(l,TaskId(l.run,v.phase,'verify'),TaskId(l.run,v.phase,'rf'),TaskId(l.run,v.phase,'base_ctmc'),TaskId(l.run,v.phase,'npi',variant=f'exp{experiment}')));lifecycle.run_task(t,lambda *_:Outcome('PLAN',True,plan,{}))
    def parents_for(b,year):
        return existing(l,TaskId(l.run,v.phase,'ensemble_plan'),TaskId(l.run,v.phase,'bootstrap',b,variant=f'side{side}-exp{experiment}'))
    def failure(b,year,status,fractions=None):
        if lifecycle is not None:
            t=TaskId(l.run,v.phase,'flus',b,year,scenario=allocation_strategy);md={'status':str(status),'fractions':None if fractions is None else fractions.tolist()};ck=cache_key('upstream_failure',inputs={'plan':plan,'id':b,'year':year},parameters=md,versions={'schema':1});l.register(t,ck,parents=parents_for(b,year));lifecycle.run_task(t,lambda *_:Outcome(status,False,md,{}))
        return Member(b,year,status,fractions)
    def finish(complete):return EnsembleResult(v.phase,v.metadata['phase_input_digest'],v.classes.codes,years,ids,base,tuple(records),tuple(members),complete,profile,experiment,rf_identity(rf),allocation_strategy)
    def read_result(version,q):
        md=version.metadata;status=RS(md['status']);return FLUSResult(status,md['reason'],np.load(artifact_path(lifecycle.ledger,version,'map.npy'),allow_pickle=False,mmap_mode='r') if status.valid_map else None,q,None if md['counts'] is None else np.asarray(md['counts'],dtype=np.int64),md['final_error'],md['iterations'],tuple(md['history']),md['hard_flow'],md['rf_flow'],md.get('diagnostics'))
    if budget is not None:
        if lifecycle is None:raise IntegrityError('Parallel ensemble requires durable lifecycle')
        from prediktor_core.execution.parallel_durable import durable_bootstrap_batch,durable_flus_batch
        records.extend(durable_bootstrap_batch(lifecycle,runner,ids,[y-v.origin for y in years],budget=budget,experiment=experiment,poll=should_stop,report_sink=report_sink,defer_main=defer_main_weights))
        jobs=[];fractions={};marginals={}
        for record in records:
            b=record.realization
            for year,h in zip(years,record.horizons):
                if should_stop and should_stop():raise SafeInterruption('Ensemble planning interrupted')
                if not record.fit.valid:members.append(failure(b,year,RS.CTMC_CALIBRATION_FAILURE));continue
                if h.projection is None:members.append(failure(b,year,RS.CTMC_PROJECTION_FAILURE));continue
                f=h.projection.fractions
                try:q=largest_remainder(f,v.domains.n_sim,v.classes)
                except NumericalError:members.append(failure(b,year,RS.QUOTA_CONSTRUCTION_FAILURE,f));continue
                if endpoint:
                    rows=np.bincount(v.initial_lulc[m],minlength=K)
                    Q=fixed_round(h.projection.expected_endpoint_counts,rows,q)
                    if Q is None:members.append(failure(b,year,RS.QUOTA_CONSTRUCTION_FAILURE,f));continue
                    marginals[b,year]=q; jobs.append((b,year,Q))
                else:jobs.append((b,year,q))
                fractions[b,year]=f
        if endpoint:
            from prediktor_core.execution.endpoint_parallel import durable_endpoint_batch
            versions=durable_endpoint_batch(lifecycle,jobs,v.initial_lulc,m,rf.suitability,A,phase=phase,profile=profile,budget=budget,experiment=experiment,poll=should_stop,report_sink=report_sink,parents_for=parents_for)
            for b,year,Q in jobs:
                md=versions[b,year].metadata;status=RS(md['status']);q=marginals[b,year]
                if md['protocol']!=PROTOCOL or not np.array_equal(md['transition_quotas'],Q) or not np.array_equal(md['quotas'],q):raise IntegrityError('Endpoint result identity mismatch')
                a=np.load(artifact_path(l,versions[b,year],'map.npy'),allow_pickle=False,mmap_mode='r') if status.valid_map else None
                r=FLUSResult(status,'endpoint-reservation: '+str(status),a,q,q.copy() if status.valid_map else None,0 if status.valid_map else None,md['iterations'],tuple(md['history']),md['hard_flow'],md['rf_flow'],md)
                members.append(Member(b,year,status,fractions[b,year],q,r))
            members.sort(key=lambda row:(row.realization,row.year))
            return finish(True)
        versions=durable_flus_batch(lifecycle,jobs,v.initial_lulc,m,rf.suitability,A,phase=phase,profile=profile,budget=budget,experiment=experiment,poll=should_stop,report_sink=report_sink,parents_for=parents_for,fast_flus=fast_flus)
        for b,year,q in jobs:
            r=read_result(versions[b,year],q);members.append(Member(b,year,r.status,fractions[b,year],q,r))
        members.sort(key=lambda row:(row.realization,row.year))
        return finish(True)
    for b in ids:
        if should_stop and should_stop():return finish(False)
        record=runner.realization(b,[y-v.origin for y in years],experiment=experiment) if lifecycle is None else durable_bootstrap(lifecycle,runner,b,[y-v.origin for y in years],experiment=experiment,defer_weights=defer_main_weights);records.append(record)
        for year,h in zip(years,record.horizons):
            if not record.fit.valid:members.append(failure(b,year,RS.CTMC_CALIBRATION_FAILURE));continue
            if h.projection is None:members.append(failure(b,year,RS.CTMC_PROJECTION_FAILURE));continue
            f=h.projection.fractions
            try:q=largest_remainder(f,v.domains.n_sim,v.classes)
            except NumericalError:members.append(failure(b,year,RS.QUOTA_CONSTRUCTION_FAILURE,f));continue
            if lifecycle is None:r=simulate(v.initial_lulc,m,rf.suitability[year],A,q,phase=phase,year=year,realization=b,experiment=experiment,profile=profile,should_stop=should_stop,fast_flus=fast_flus)
            else:
                t=TaskId(lifecycle.ledger.run,v.phase,'flus',b,year);version=durable_flus(lifecycle,t,v.initial_lulc,m,rf.suitability[year],A,q,phase=phase,profile=profile,experiment=experiment,poll=should_stop,parents=parents_for(b,year),fast_flus=fast_flus);r=read_result(version,q)
            members.append(Member(b,year,r.status,f,q,r))
            if not r.status.terminal:return finish(False)
    return finish(True)


def endpoint_methodology():
    from prediktor_core.flus.endpoint import PROTOCOL
    return {'protocol':PROTOCOL,'rounding':'fixed-largest-remainder-floor-ceil-v1','rounding_infeasible':'terminal-quota-construction-failure-no-fallback','iteration_limit':'invalid-no-map','horizon_origin':'direct','status':'experimental-not-reference'}
