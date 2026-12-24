"""Paired alternatives: scenario task identity is separate from the CRN key."""
from dataclasses import replace
import numpy as np
from prediktor_core.ensemble.execution import rf_identity
from prediktor_core.ensemble.stability import matching_horizon
from prediktor_core.flus import hard_allowed,simulate
from prediktor_core.rng.streams import Phase
from prediktor_core.common.exceptions import IntegrityError


def check_pair(v,ref_rf,alt_rf,reference):
    if (not reference.complete or reference.rf_digest!=rf_identity(ref_rf)
        or alt_rf.report.get('sensitivity',{}).get('reference_identity')!=reference.rf_digest
        or alt_rf.parameters!=ref_rf.parameters or tuple(reference.years)!=tuple(v.targets)
        or alt_rf.report.get('phase_input_digest')!=reference.phase_digest):
        raise IntegrityError('Incompatible paired reference or perturbation')
    for year in reference.years:matching_horizon(reference,v,year)
    a,b=ref_rf.samples,alt_rf.samples
    if (a.phase!=b.phase or a.class_codes!=b.class_codes or a.shape!=b.shape or a.cell_size!=b.cell_size
        or any(not np.array_equal(getattr(a,k),getattr(b,k)) for k in ('y','cell','years'))
        or len(ref_rf.folds)!=len(alt_rf.folds)
        or any(not np.array_equal(x,y) or not np.array_equal(z,w) for (x,z),(y,w) in zip(ref_rf.folds,alt_rf.folds))):
        raise IntegrityError('Paired RF training rows/folds differ')
    if not b.ids or len(set(b.ids))!=len(b.ids) or not set(b.ids)<=set(a.ids):raise IntegrityError('Invalid alternative predictors')
    for j,k in enumerate(b.ids):
        i=a.ids.index(k)
        if (a.kinds[i]!=b.kinds[j] or a.temporal[i]!=b.temporal[j] or not np.array_equal(a.columns[i],b.columns[j])):raise IntegrityError('Alternative historical predictors changed')
    if set(alt_rf.suitability)!=set(reference.years):raise IntegrityError('Alternative horizon mismatch')


def run_paired_ensemble(v,ref_rf,alt_rf,reference,*,should_stop=None,lifecycle=None,scenario=None,plan_parents=(),budget=None,report_sink=None):
    """No CTMC refits or quota rounding. Optional durable FLUS per scenario.

    Caller owns lifecycle, must reconstruct compatible RF/reference on resume.
    """
    check_pair(v,ref_rf,alt_rf,reference)
    return _allocate_paired(v,alt_rf,reference,profile=reference.profile,
        descriptor=alt_rf.report['sensitivity'],should_stop=should_stop,lifecycle=lifecycle,
        scenario=scenario,plan_parents=plan_parents,budget=budget,report_sink=report_sink)


def _allocate_paired(v,alt_rf,reference,*,profile,descriptor,should_stop=None,lifecycle=None,scenario=None,plan_parents=(),budget=None,report_sink=None):
    """Shared allocation engine; callers validate the specific perturbation contract."""
    if lifecycle is not None and (not isinstance(scenario,str) or not scenario.strip() or scenario=='reference'):raise IntegrityError('Distinct alternative scenario required')
    phase=Phase[v.phase.upper()];m=v.domains.simulation_mask;K=v.classes.size;A=hard_allowed(v.initial_lulc,m,K,v.no_change,v.destination_masks,v.transition_allowed);members=[]
    if lifecycle is not None:
        from prediktor_core.execution import TaskId,cache_key,Outcome
        from prediktor_core.execution.durable import array_identity
        from prediktor_core import NUMERICAL_VERSION
        l=lifecycle.ledger;t=TaskId(l.run,v.phase,"sensitivity_plan",scenario=scenario)
        plan={"phase":reference.phase_digest,"reference_rf":reference.rf_digest,"alternative_rf":rf_identity(alt_rf),"alternative":descriptor,"profile":profile.to_dict(),"reference_profile":reference.profile.to_dict(),"experiment":reference.experiment,"ids":reference.planned_ids,"years":reference.years,"upstream":[{"id":r.realization,"year":r.year,"fractions":None if r.fractions is None else array_identity(r.fractions),"quotas":None if r.quotas is None else array_identity(r.quotas),"status":str(r.status)} for r in sorted(reference.members,key=lambda r:(r.year,r.realization))]}
        l.register(t,cache_key("sensitivity_plan",inputs=plan,parameters={},versions={"core":NUMERICAL_VERSION}),parents=plan_parents);lifecycle.run_task(t,lambda *_:Outcome("PLAN",True,plan,{}));plan_task=t
    def finish(complete):return replace(reference,members=tuple(members),complete=complete,rf_digest=rf_identity(alt_rf),profile=profile)
    if budget is not None:
        if lifecycle is None:raise IntegrityError('Parallel sensitivity requires a durable lifecycle')
        from prediktor_core.execution.parallel_durable import durable_flus_batch
        from prediktor_core.execution import artifact_path
        from prediktor_core.flus.simulation import FLUSResult
        from prediktor_core.common.statuses import RealizationStatus as RS
        jobs=[]
        for r in reference.members:
            if should_stop and should_stop():return finish(False)
            if r.quotas is not None:
                jobs.append((r.realization,r.year,r.quotas));continue
            t=TaskId(l.run,v.phase,'flus',r.realization,r.year,scenario=scenario)
            md={'status':str(r.status),'fractions':None if r.fractions is None else r.fractions.tolist()}
            l.register(t,cache_key('sensitivity_upstream_failure',inputs={'id':r.realization,'year':r.year,'phase':reference.phase_digest},parameters=md,versions={'core':NUMERICAL_VERSION}),parents=(plan_task,))
            lifecycle.run_task(t,lambda *_:Outcome(r.status,False,md,{}))
        versions=durable_flus_batch(lifecycle,jobs,v.initial_lulc,m,alt_rf.suitability,A,
            phase=phase,profile=profile,budget=budget,experiment=reference.experiment,
            poll=should_stop,report_sink=report_sink,parents_for=lambda b,y:(plan_task,),scenario=scenario)
        for r in reference.members:
            if r.quotas is None:members.append(r);continue
            version=versions[r.realization,r.year];md=version.metadata;status=RS(md['status'])
            f=FLUSResult(status,md['reason'],np.load(artifact_path(l,version,'map.npy'),allow_pickle=False,mmap_mode='r') if status.valid_map else None,r.quotas,None if md['counts'] is None else np.asarray(md['counts'],dtype=np.int64),md['final_error'],md['iterations'],tuple(md['history']),md['hard_flow'],md['rf_flow'],md.get('diagnostics'))
            members.append(replace(r,status=f.status,result=f))
        return finish(True)
    for r in reference.members:
        if should_stop and should_stop():return finish(False)
        if r.quotas is None:
            if lifecycle is not None:
                t=TaskId(l.run,v.phase,"flus",r.realization,r.year,scenario=scenario);md={"status":str(r.status),"fractions":None if r.fractions is None else r.fractions.tolist()};l.register(t,cache_key("sensitivity_upstream_failure",inputs={"id":r.realization,"year":r.year,"phase":reference.phase_digest},parameters=md,versions={"core":NUMERICAL_VERSION}),parents=(plan_task,));lifecycle.run_task(t,lambda *_:Outcome(r.status,False,md,{}))
            members.append(r);continue
        if lifecycle is None:
            f=simulate(v.initial_lulc,m,alt_rf.suitability[r.year],A,r.quotas,phase=phase,year=r.year,realization=r.realization,profile=profile,experiment=reference.experiment,should_stop=should_stop)
        else:
            from prediktor_core.execution import TaskId,artifact_path
            from prediktor_core.execution.durable import durable_flus
            from prediktor_core.flus.simulation import FLUSResult
            from prediktor_core.common.statuses import RealizationStatus as RS
            t=TaskId(lifecycle.ledger.run,v.phase,'flus',r.realization,r.year,scenario=scenario)
            version=durable_flus(lifecycle,t,v.initial_lulc,m,alt_rf.suitability[r.year],A,r.quotas,phase=phase,profile=profile,experiment=reference.experiment,poll=should_stop,parents=(plan_task,))
            md=version.metadata;status=RS(md['status']);f=FLUSResult(status,md['reason'],np.load(artifact_path(lifecycle.ledger,version,'map.npy'),allow_pickle=False,mmap_mode='r') if status.valid_map else None,r.quotas,None if md['counts'] is None else np.asarray(md['counts'],dtype=np.int64),md['final_error'],md['iterations'],tuple(md['history']),md['hard_flow'],md['rf_flow'],md.get('diagnostics'))
        members.append(replace(r,status=f.status,result=f))
        if not f.status.terminal:return finish(False)
    return finish(True)
