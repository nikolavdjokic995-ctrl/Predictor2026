"""M1.1 ablation batch downstream of a trusted, confirmed reference.
Controller dispatch and project-level CSV assembly remain R4D work.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution import TaskId, cache_key, Outcome, SafeInterruption
from prediktor_core.execution.cross_run import environment_identity
from prediktor_core.execution.durable import array_identity, map_identity
from prediktor_core.execution.dependencies import phase_tasks
from prediktor_core.ensemble.execution import rf_identity
from prediktor_core.ensemble.stability import matching_horizon
from prediktor_core.random_forest.storage import RFStorage
from prediktor_core.inputs.identity import configuration_digest
from .predictors import ablate_predictor, ablate_predictor_grouped
from .paired import run_paired_ensemble
from .export import export_sensitivity


def predictor_alternatives(ids):
    ids=tuple(ids)
    if any(not isinstance(k,str) or not k.strip() for k in ids) or len(set(ids))!=len(ids):
        raise IntegrityError('Invalid predictor axis')
    return [{'id':f'Predictor_{i:04d}','exclude':k} for i,k in enumerate(ids,1)] if len(ids)>=2 else []


def run_predictor_batch(config,v,rf,reference,*,lifecycle,should_stop=None,parents=(),budget=None,report_sink=None,rf_tree_batch_size=None,rf_workers=1,rf_admission=None):
    """One independent ablation per source predictor; no manual scenarios.

    Caller must reconstruct the trusted reference and own the active ledger.
    The immutable plan includes the RF sample/fold and reference map identities.
    A paused call is replayable without retraining confirmed RF alternatives.
    """
    l=lifecycle.ledger
    def poll():return lifecycle.should_stop() or (should_stop is not None and should_stop())
    def boundary():
        if poll():raise SafeInterruption('Predictor batch boundary')
    def identify(a):return None if a is None else array_identity(a)
    if (not reference.complete or reference.rf_digest!=rf_identity(rf) or
        rf.report.get('sensitivity') is not None or tuple(reference.years)!=tuple(v.targets) or
        tuple(rf.samples.ids)!=tuple(p['id'] for p in config.to_dict()['predictors'])):
        raise IntegrityError('Predictor batch requires the matching nominal reference')
    members=[r for y in reference.years for r in matching_horizon(reference,v,y)]
    alternatives=predictor_alternatives(rf.samples.ids);s=rf.samples
    plan={'profile':'predictor_ablation_v1','config':config.digest,'phase':reference.phase_digest,
          'rf':reference.rf_digest,'rf_samples':{'ids':s.ids,'kinds':s.kinds,'temporal':s.temporal,
          'columns':[identify(a) for a in s.columns],'labels':identify(s.y),'cells':identify(s.cell),'years':identify(s.years),
          'folds':[[identify(a),identify(b)] for a,b in rf.folds]},
          'reference_metrics':rf.report['metrics'],'reference_profile':reference.profile.to_dict(),
          'experiment':reference.experiment,'years':reference.years,'ids':reference.planned_ids,
          'members':[{'id':r.realization,'year':r.year,'status':str(r.status),'map':map_identity(r.map),
                      'fractions':identify(r.fractions),'quotas':identify(r.quotas)} for r in members],
          'alternatives':alternatives}
    if v.phase=='validation' and alternatives:
        from prediktor_core.inputs.verification import evaluation_inputs
        plan['holdout_identity']=evaluation_inputs(config,v)[0].metadata()
    if rf_tree_batch_size is not None:
        # Explicit experimental policy; never silently mix old and new resume paths.
        from prediktor_core.common.types import integer
        if integer(rf_tree_batch_size,'ablation tree group size')<1 or integer(rf_workers,'ablation RF workers')<1:
            raise IntegrityError('Invalid grouped ablation policy')
        plan['rf_execution']={'mode':'grouped-ablation-v1','tree_batch_size':rf_tree_batch_size,'workers':rf_workers}
    env=environment_identity();digest=configuration_digest(plan)
    pt=TaskId(l.run,v.phase,'predictor_batch_plan',scenario='predictor_ablation_v1')
    l.register(pt,cache_key('predictor_batch_plan',inputs=plan,parameters={},versions=env),parents=parents)
    boundary();lifecycle.run_task(pt,lambda *_:Outcome('PLAN',True,plan,{}))
    if not alternatives:
        return {'analysis':'predictor','phase':v.phase,'status':'NOT_APPLICABLE','reason':'At least two predictors are required','rows':[],'plan_digest':digest}
    rows=[]
    for alt in alternatives:
        boundary();name=alt['id']
        if rf_admission is not None:rf_admission(name)
        store=RFStorage(lifecycle,v.phase,poll=poll,scenario=name)
        if rf_tree_batch_size is None:
            alternative_rf,at=store.get('sensitivity_rf',{'plan':digest,'alternative':alt},{},
                lambda:ablate_predictor(v,rf,alt['exclude'],profile=reference.profile),parents=(pt,))
        else:
            store=RFStorage(lifecycle,v.phase,poll=poll,scenario=name,compact_storage=True,tree_batch_size=rf_tree_batch_size)
            alternative_rf=ablate_predictor_grouped(v,rf,alt['exclude'],profile=reference.profile,store=store,parents=(pt,),workers=rf_workers)
            deps=phase_tasks(l,v.phase,('rf_samples','rf_folds','rf_encoder_fold','rf_fold_model','rf_final_model','rf_permutation','rf_suitability_segment'),scenario=name)
            at,key=store.task('sensitivity_rf',{'plan':digest,'alternative':alt,'rf':rf_identity(alternative_rf)},{},(pt,)+deps)
            l.register(at,key,parents=(pt,)+deps)
            confirmed=lifecycle.run_task(at,lambda *_:Outcome('RF_UNIT_CONFIRMED',True,alternative_rf.report,{}))
            if configuration_digest(confirmed.metadata)!=configuration_digest(alternative_rf.report):
                raise IntegrityError('Reconstructed grouped ablation report differs from confirmed report')
        result=run_paired_ensemble(v,rf,alternative_rf,reference,should_stop=poll,lifecycle=lifecycle,scenario=name,plan_parents=(at,),budget=budget,report_sink=report_sink)
        if not result.complete:raise SafeInterruption('Predictor ensemble interrupted')
        for year in reference.years:
            boundary();t=TaskId(l.run,v.phase,'predictor_batch_export',year=year,scenario=name)
            deps=(at,)+phase_tasks(l,v.phase,('sensitivity_plan','flus'),scenario=name)
            l.register(t,cache_key('predictor_batch_export',inputs={'plan':digest,'scenario':alt,'year':year},parameters={},versions=env),parents=deps)
            with TemporaryDirectory(dir=l.root,prefix='predictor-batch-') as tmp:
                def work(*_):
                    from prediktor_core.execution.controller import _write_json
                    out=export_sensitivity(v,rf,alternative_rf,reference,result,year,Path(tmp)/'out',include_mcse=True,
                                           validation_config=config if v.phase=='validation' else None)
                    report=json.loads((out/'sensitivity.json').read_text(encoding='utf-8'))
                    if v.phase=='validation' and configuration_digest(report['paired_validation']['observed_identity'])!=configuration_digest(plan['holdout_identity']):
                        raise IntegrityError('Holdout changed during sensitivity evaluation')
                    _write_json(out/'rf_report.json',alternative_rf.report)
                    n=report['B_pair'];B=len(reference.planned_ids)
                    warnings=n!=B or any(r.status.value!='EXACT_CONVERGENCE' for r in members+list(result.members) if r.year==year)
                    row={'phase':v.phase,'origin':v.origin,'year':year,'scenario':name,'excluded_predictor':alt['exclude'],
                         'status':'FAILED' if not n else ('COMPLETED_WITH_WARNINGS' if warnings else 'COMPLETED'),'reason':'NO_VALID_PAIRS' if not n else ('Incomplete or non-exact pairs' if warnings else None),
                         'planned':B,'B_pair':n,'reference_rf':reference.rf_digest,'plan_digest':digest,
                         'rf_cv_delta':alternative_rf.report['sensitivity']['metric_delta'],
                         'RF_TV_summary':report['RF_TV_summary'],'modal_disagreement_global':report.get('modal_disagreement_global'),
                         'mean_delta_entropy':report.get('mean_delta_entropy'),'metric_summary':report.get('metric_summary'),
                         'paired_validation':report.get('paired_validation')}
                    return Outcome(row['status'],bool(n),row,{p.name:p for p in out.iterdir()})
                e=lifecycle.run_task(t,work)
            rows.append(e.metadata)
        del alternative_rf,result
    status='FAILED' if not any(r['B_pair'] for r in rows) else ('COMPLETED_WITH_WARNINGS' if any(r['status']!='COMPLETED' for r in rows) else 'COMPLETED')
    return {'analysis':'predictor','phase':v.phase,'status':status,'rows':rows,'plan_digest':digest}
