"""R4D controller-owned sensitivity dispatch and recoverable public products.

Numerical unavailability is a reportable outcome; unexpected technical failures
are deliberately propagated to the existing interruption/recovery controller.
"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution import TaskId, cache_key, Outcome, SafeInterruption
from prediktor_core.execution.dependencies import phase_tasks
from prediktor_core.execution.export_recovery import materialize
from prediktor_core.inputs.identity import configuration_digest
from .predictor_batch import run_predictor_batch
from .temporal_batch import run_temporal_batch
from .flus_batch import run_flus_batch

NAMES={'predictor':'Predictor_sensitivity','temporal':'Temporal_calibration_sensitivity','spatial':'FLUS_parameter_sensitivity'}
EXPORTS={'predictor_batch_export':'predictor','flus_oat_export':'spatial'}


def export_target(root,t):
    """Known internal task types only, never use user predictor names as paths."""
    if t.phase not in ('validation','final'):return None
    base=Path(root)/'07_Sensitivity'/t.phase
    if t.stage=='sensitivity_batch_summary' and t.scenario in NAMES:
        return base/NAMES[t.scenario]
    if t.stage in EXPORTS:
        import re
        kind=EXPORTS[t.stage]
        allowed=(re.fullmatch(r'Predictor_[0-9]{4,}',t.scenario) if kind=='predictor' else t.scenario in ('Neighborhood_5','Neighborhood_7','CARS_005','CARS_020'))
        if not allowed or t.year<=0:raise IntegrityError('Invalid sensitivity export identity')
        return base/NAMES[kind]/t.scenario/str(t.year)
    return None


def _csv_rows(report, spec, targets, classes):
    """One row per planned scenario/horizon, temporal additionally by class.
    Missing quantities remain empty, not zero; full nested diagnostics in JSON.
    """
    rows=report['rows'];kind=spec['analysis']
    if not spec['alternatives']:
        yield dict(status=report['status'],reason=report.get('reason'))
    for alt in spec['alternatives']:
        for year in targets:
            base=dict(scenario=alt['id'],year=year,excluded_predictor=alt.get('exclude'),
                      omitted_interval=alt.get('omit_interval'),neighborhood=alt.get('neighborhood'),cars_mu=alt.get('cars_mu'))
            if kind=='temporal':
                r=next((r for r in rows if r['id']==alt['id']),None)
                p=None if r is None else next((p for p in r['projections'] if p['year']==year),None)
                if p is None:
                    yield dict(base,status=report['status'] if r is None else r['status'],reason=report.get('reason') if r is None else r.get('reason'));continue
                for i,code in enumerate(classes):
                    def at(k):return None if p.get(k) is None else p[k][i]
                    yield dict(base,status=p['comparison_status'],reason=p.get('reason') or r.get('reason'),class_code=code,
                               fit_status=r['status'],quota_status=p['quota_status'],reference_area_ha=at('reference_area_ha'),alternative_area_ha=at('alternative_area_ha'),delta_area_ha=at('delta_area_ha'),relative_delta_percent=at('relative_delta_percent'),half_l1_fraction=p['half_l1_fraction'],validation=p['validation'])
            else:
                r=next((r for r in rows if r['scenario']==alt['id'] and r['year']==year),None)
                if r is None:yield dict(base,status=report['status'],reason=report.get('reason'));continue
                row=dict(base,**{k:r.get(k) for k in ('status','reason','planned','B_pair','modal_disagreement_global','mean_delta_entropy')})
                for k,val in (r.get('rf_cv_delta') or {}).items():
                    row['rf_cv_delta_'+k]=val
                for k,val in (r.get('metric_summary') or {}).items():
                    row['paired_mean_'+k]=val.get('mean')
                for k,val in ((r.get('paired_validation') or {}).get('delta_summary') or {}).items():
                    row['validation_mean_delta_'+k]=val.get('mean')
                yield row


def dispatch_phase(config,v,profile,phase_plan,*,lifecycle,root,clock,poll,rf=None,reference=None,unavailable=None,budget=None,report_sink=None,rf_tree_batch_size=None,rf_workers=1,rf_admission=None,spatial_admission=None):
    l=lifecycle.ledger
    if phase_plan['phase']!=v.phase or tuple(phase_plan['targets'])!=tuple(v.targets):raise IntegrityError('Sensitivity phase plan mismatch')
    for spec in phase_plan['analyses']:
        kind=spec['analysis']
        if spec['status']=='NOT_REQUESTED':continue
        if poll():raise SafeInterruption('Sensitivity dispatch boundary')
        group='sensitivity_'+kind;clock.switch(v.phase,group)
        parents=phase_tasks(l,v.phase,('base_ctmc','rf','ensemble_plan','source_reference'))
        if spec['status']=='NOT_APPLICABLE':
            report=dict(status='NOT_APPLICABLE',reason=spec['reason'],rows=[])
        elif kind=='temporal':
            report=run_temporal_batch(config,v,lifecycle=lifecycle,profile=profile,should_stop=poll)
        elif reference is None or rf is None:
            report=dict(status='REFERENCE_UNAVAILABLE',reason=unavailable or 'No confirmed spatial reference',rows=[])
        else:
            runner=run_predictor_batch if kind=='predictor' else run_flus_batch
            # Explicitly link paired experiments to the confirmed nominal maps.
            paired_parents=parents+phase_tasks(l,v.phase,('flus',))
            opts=dict(rf_tree_batch_size=rf_tree_batch_size,rf_workers=rf_workers,rf_admission=rf_admission) if kind=="predictor" and rf_tree_batch_size is not None else {}
            if kind=='spatial' and spatial_admission is not None:opts['scenario_admission']=spatial_admission
            report=runner(config,v,rf,reference,lifecycle=lifecycle,should_stop=poll,parents=paired_parents,budget=budget,report_sink=report_sink,**opts)
            if report['status']=='FAILED' and not report.get('reason'):
                report=dict(report,reason='NO_VALID_PAIRS')
        if poll():raise SafeInterruption('Sensitivity report boundary')
        report=dict(report,analysis=kind,phase=v.phase,origin=v.origin,targets=list(v.targets),class_codes=list(v.classes.codes),requested_plan=spec)
        tasks=[]
        for row in l.db.execute("SELECT identity FROM tasks WHERE state='TERMINAL'"):
            t=TaskId(**json.loads(row[0]));target=export_target(root,t)
            if t.phase!=v.phase:continue
            if t.stage in EXPORTS and EXPORTS[t.stage]==kind:
                materialize(l,l.confirmed(t),target);tasks.append(t)
            if kind=='temporal' and t.stage=='temporal_batch_summary':tasks.append(t)
        t=TaskId(l.run,v.phase,'sensitivity_batch_summary',scenario=kind)
        deps=tuple(sorted(set(parents+tuple(tasks)),key=lambda t:t.key))
        l.register(t,cache_key(t.stage,inputs={'report':configuration_digest(report)},parameters={},versions={'core':NUMERICAL_VERSION}),parents=deps)
        with TemporaryDirectory(dir=l.root,prefix='sensitivity-report-') as tmp:
            def work(*_):
                out=Path(tmp); name=NAMES[kind];j=out/(name+'.json');c=out/(name+'.csv')
                j.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
                rows=list(_csv_rows(report,spec,v.targets,v.classes.codes));fields=['phase','analysis','scenario','year','status','reason']+sorted(set().union(*(r.keys() for r in rows))-{'phase','analysis','scenario','year','status','reason'})
                with c.open('w',encoding='utf-8',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                    for row in rows:
                        w.writerow({'phase':v.phase,'analysis':kind,**{k:json.dumps(x,ensure_ascii=False,allow_nan=False) if isinstance(x,(dict,list,tuple)) else x for k,x in row.items()}})
                status=report['status'];valid=status not in ('FAILED','REFERENCE_UNAVAILABLE')
                return Outcome('COMPLETED_WITH_WARNINGS' if status=='REFERENCE_UNAVAILABLE' else status,valid,report,{j.name:j,c.name:c})
            e=lifecycle.run_task(t,work)
        materialize(l,e,export_target(root,t));clock.close(v.phase,group,skipped=report['status']=='NOT_APPLICABLE')
