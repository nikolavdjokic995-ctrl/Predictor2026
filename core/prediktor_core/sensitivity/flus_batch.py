"""M1.1 fixed FLUS one-at-a-time alternatives; no RF or CTMC recalibration."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.ndimage import label
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution import TaskId, cache_key, Outcome, SafeInterruption
from prediktor_core.execution.cross_run import environment_identity
from prediktor_core.execution.durable import array_identity, map_identity
from prediktor_core.execution.dependencies import phase_tasks
from prediktor_core.ensemble.execution import rf_identity
from prediktor_core.ensemble.stability import matching_horizon
from prediktor_core.inputs.identity import configuration_digest
from .paired import _allocate_paired
from .products import _summarize_paired
from .paired_validation import paired_validation


def flus_alternatives(profile):
    if (profile.flus_neighborhood,profile.cars_mu,profile.flus_weight,profile.threshold_delta,profile.threshold_sigma)!=(3,.1,1.,.9,.5):
        raise IntegrityError('FLUS OAT requires nominal allocation parameters')
    return ({'id':'Neighborhood_5','flus_neighborhood':5,'cars_mu':.1},
            {'id':'Neighborhood_7','flus_neighborhood':7,'cars_mu':.1},
            {'id':'CARS_005','flus_neighborhood':3,'cars_mu':.05},
            {'id':'CARS_020','flus_neighborhood':3,'cars_mu':.2})


def _profile(reference,alternative):
    if alternative not in flus_alternatives(reference.profile):
        raise IntegrityError('Unknown FLUS OAT alternative')
    return replace(reference.profile,flus_neighborhood=alternative['flus_neighborhood'],cars_mu=alternative['cars_mu'])


def _check_reference(v,rf,reference):
    if (not reference.complete or reference.rf_digest!=rf_identity(rf) or
        rf.report.get('sensitivity') is not None or tuple(reference.years)!=tuple(v.targets) or
        set(rf.suitability)!=set(reference.years) or tuple(reference.planned_ids)!=tuple(range(1,reference.profile.ensemble_size+1))):
        raise IntegrityError('FLUS OAT requires matching nominal reference')
    flus_alternatives(reference.profile)
    for y in reference.years:matching_horizon(reference,v,y)


def run_flus_alternative(v,rf,reference,alternative,*,lifecycle=None,should_stop=None,parents=(),budget=None,report_sink=None):
    _check_reference(v,rf,reference)
    return _allocate_paired(v,rf,reference,profile=_profile(reference,alternative),
        descriptor={'profile':'flus_oat_v1',**alternative},scenario=alternative['id'],
        lifecycle=lifecycle,should_stop=should_stop,plan_parents=parents,budget=budget,report_sink=report_sink)


def new_components(a,initial,mask,K):
    """Endpoint 8-connected components without any overlap with initial class."""
    out=[]
    for k in range(K):
        labels,n=label(mask&(a==k),structure=np.ones((3,3),dtype=bool))
        old=np.unique(labels[mask&(initial==k)]);counts=np.bincount(labels.ravel(),minlength=n+1)
        fresh=np.ones(n+1,dtype=bool);fresh[0]=False;fresh[old]=False
        out.append({'components':int(fresh.sum()),'cells':int(counts[fresh].sum())})
    return out


def summarize_flus(v,rf,reference,result,alternative,year):
    _check_reference(v,rf,reference)
    if (not result.complete or result.profile!=_profile(reference,alternative) or result.rf_digest!=reference.rf_digest or
        result.bootstraps is not reference.bootstraps or result.experiment!=reference.experiment or
        result.planned_ids!=reference.planned_ids or result.years!=reference.years):
        raise IntegrityError('Incompatible FLUS OAT results')
    p=_summarize_paired(v,rf,rf,reference,result,year,{'unchanged':True})
    rr=matching_horizon(reference,v,year);aa=matching_horizon(result,v,year)
    a={r.realization:r for r in rr};b={r.realization:r for r in aa};m=v.domains.simulation_mask;K=v.classes.size
    area=v.domains.grid.cell_area_m2/10000
    def counts(rows):
        return {s:sum(r.status.value==s for r in rows) for s in sorted({r.status.value for r in rows})}
    diagnostics=[];class_disagreement=[]
    for i in p.get('ids',[]):
        class_disagreement.append({'realization':i,'classes':[{'code':code,'disagreement_fraction':float(np.mean((a[i].map[m]==k)!=(b[i].map[m]==k)))} for k,code in enumerate(v.classes.codes)]})
        x=new_components(a[i].map,v.initial_lulc,m,K);y=new_components(b[i].map,v.initial_lulc,m,K)
        diagnostics.append({'realization':i,'classes':[{'code':code,'reference':u|{'ha':u['cells']*area},
            'alternative':w|{'ha':w['cells']*area},'delta_components':w['components']-u['components'],
            'delta_ha':(w['cells']-u['cells'])*area} for code,u,w in zip(v.classes.codes,x,y)]})
    radius=(alternative['flus_neighborhood']-1)//2*v.domains.grid.cell_size_m
    p.update(scenario=alternative,profile='flus_oat_v1',reference_profile=reference.profile.to_dict(),
        alternative_profile=result.profile.to_dict(),cell_size_m=v.domains.grid.cell_size_m,radius_m=radius,
        reference_status_counts=counts(rr),alternative_status_counts=counts(aa),
        allocation={'reference':reference.validity(year)['counts'],'alternative':result.validity(year)['counts']},
        new_components=diagnostics,class_disagreement=class_disagreement,simulation_cells=int(m.sum()),
        quota_errors=[{'realization':i,'reference':None if a[i].result is None else a[i].result.final_error,
                       'alternative':None if b[i].result is None else b[i].result.final_error} for i in reference.planned_ids])
    return p


def export_flus(config,v,rf,reference,result,alternative,year,out,holdout):
    from prediktor_core.execution.controller import _tiff,_write_json
    p=summarize_flus(v,rf,reference,result,alternative,year)
    if v.phase=='validation':
        p['paired_validation']=paired_validation(config,v,reference,result,p)
        if configuration_digest(p['paired_validation']['observed_identity'])!=configuration_digest(holdout):
            raise IntegrityError('Holdout changed during FLUS OAT evaluation')
    out.mkdir()
    if p['B_pair']:
        for name,key in [('Delta_Probability','delta_probability'),('Probability_TV','TV'),('Paired_Disagreement','paired_disagreement'),('Delta_Change','delta_change'),('Delta_Entropy','delta_entropy'),('Modal_Disagreement','modal_disagreement'),('Class_MCSE','class_mcse')]:
            if p[key] is not None:_tiff(out/(name+'.tif'),v,p[key])
        for name,key in [('Reference_Mode','reference'),('Alternative_Mode','alternative')]:_tiff(out/(name+'.tif'),v,p[key]['mode'],categorical=True)
    def compact(x):
        if isinstance(x,dict):return {k:compact(y) for k,y in x.items() if not isinstance(y,np.ndarray) or k=='mean_shift'}
        return x
    report=compact(p);_write_json(out/'sensitivity.json',report)
    return report


def run_flus_batch(config,v,rf,reference,*,lifecycle,should_stop=None,parents=(),budget=None,report_sink=None,scenario_admission=None):
    """Replayable fixed OAT batch; caller supplies trusted nominal reference."""
    _check_reference(v,rf,reference);l=lifecycle.ledger
    def poll():return lifecycle.should_stop() or (should_stop is not None and should_stop())
    def boundary():
        if poll():raise SafeInterruption('FLUS OAT batch boundary')
    def ident(a):return None if a is None else array_identity(a)
    alts=flus_alternatives(reference.profile)
    plan={'profile':'flus_oat_v1','config':config.digest,'phase':reference.phase_digest,'rf':reference.rf_digest,
        'reference_profile':reference.profile.to_dict(),'experiment':reference.experiment,'years':reference.years,'ids':reference.planned_ids,
        'members':[{'id':r.realization,'year':r.year,'status':str(r.status),'map':map_identity(r.map),'fractions':ident(r.fractions),'quotas':ident(r.quotas)} for y in reference.years for r in matching_horizon(reference,v,y)],'alternatives':alts}
    if v.phase=='validation':
        from prediktor_core.inputs.verification import evaluation_inputs
        plan['holdout_identity']=evaluation_inputs(config,v)[0].metadata()
    env=environment_identity();digest=configuration_digest(plan);pt=TaskId(l.run,v.phase,'flus_oat_plan',scenario='flus_oat_v1')
    l.register(pt,cache_key('flus_oat_plan',inputs=plan,parameters={},versions=env),parents=parents)
    boundary();lifecycle.run_task(pt,lambda *_:Outcome('PLAN',True,plan,{}));rows=[]
    for alt in alts:
        boundary();name=alt['id']
        if scenario_admission is not None:scenario_admission(name)
        result=run_flus_alternative(v,rf,reference,alt,lifecycle=lifecycle,should_stop=poll,parents=(pt,),budget=budget,report_sink=report_sink)
        if not result.complete:raise SafeInterruption('FLUS OAT interrupted')
        for year in reference.years:
            boundary();t=TaskId(l.run,v.phase,'flus_oat_export',year=year,scenario=name)
            deps=(pt,)+phase_tasks(l,v.phase,('sensitivity_plan','flus'),scenario=name)
            l.register(t,cache_key('flus_oat_export',inputs={'plan':digest,'scenario':alt,'year':year},parameters={},versions=env),parents=deps)
            with TemporaryDirectory(dir=l.root,prefix='flus-oat-') as tmp:
                def work(*_):
                    out=Path(tmp)/'out';report=export_flus(config,v,rf,reference,result,alt,year,out,plan.get('holdout_identity'))
                    n=report['B_pair'];B=len(reference.planned_ids);a=report['allocation']
                    warn=n!=B or any(a[k]['E']!=B for k in ('reference','alternative'))
                    row={'phase':v.phase,'origin':v.origin,'year':year,'scenario':name,'parameters':alt,
                        'status':'FAILED' if not n else ('COMPLETED_WITH_WARNINGS' if warn else 'COMPLETED'),'reason':'NO_VALID_PAIRS' if not n else ('Incomplete or non-exact pairs' if warn else None),
                        'planned':B,'B_pair':n,'reference_rf':reference.rf_digest,'plan_digest':digest,'allocation':a,
                        'modal_disagreement_global':report.get('modal_disagreement_global'),'mean_delta_entropy':report.get('mean_delta_entropy'),
                        'metric_summary':report.get('metric_summary'),'paired_validation':report.get('paired_validation')}
                    return Outcome(row['status'],bool(n),row,{p.name:p for p in out.iterdir()})
                e=lifecycle.run_task(t,work)
            rows.append(e.metadata)
        del result
    status=('FAILED' if not any(r['B_pair'] for r in rows) else
            ('COMPLETED_WITH_WARNINGS' if any(r['status']!='COMPLETED' for r in rows) else 'COMPLETED'))
    return {'analysis':'flus','phase':v.phase,'status':status,'rows':rows,'plan_digest':digest}
