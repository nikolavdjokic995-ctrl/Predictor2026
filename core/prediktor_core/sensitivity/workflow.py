"""Independent, durable sensitivity run over a frozen trusted reference.
No reference training or CTMC calibration. A separate ledger owns alternatives.
"""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json, uuid
import numpy as np
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.execution.compatibility import producer_manifest
from prediktor_core.common.exceptions import IntegrityError, ConfigurationError
from prediktor_core.common.statuses import RunStatus as R
from prediktor_core.config.project import load_project, _unique_object, _bad_constant
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.inputs.raster_io import read_raster
from prediktor_core.storage import Ledger
from prediktor_core.execution.identity import TaskId, cache_key
from prediktor_core.execution.lifecycle import Lifecycle, Outcome, SafeInterruption
from prediktor_core.execution.dependencies import phase_tasks
from prediktor_core.execution.cross_run import environment_identity
from prediktor_core.execution.export_recovery import materialize
from prediktor_core.postprocessing.workflow import restore_reference, _confirmed
from prediktor_core.random_forest.storage import RFStorage
from prediktor_core.random_forest.training import RFParameters, _bytes_digest
from prediktor_core.random_forest.report import RFResult, predict_suitability
from prediktor_core.ensemble.execution import rf_identity
from .predictors import FutureReplacement, ablate_predictor, future_predictors
from .paired import run_paired_ensemble
from .export import export_sensitivity


def restore_rf(l, v, reference, *, used=None):
    """Read confirmed RF units; no fitting or registration in source ledger."""
    t=TaskId(l.run,v.phase,'rf');rv=_confirmed(l,t);report=rv.metadata
    if used is not None:used.append({'task':asdict(t),'version':rv.id,'digest':rv.digest})
    parents=l.parents(t);store=RFStorage(SimpleNamespace(ledger=l),v.phase)
    def unique(stage):
        ts=[p for p in parents if p.stage==stage and p.scenario=='reference']
        if len(ts)!=1:raise IntegrityError('Expected unique reference '+stage)
        return ts[0]
    def read(t):
        if t not in parents:raise IntegrityError('RF unit not linked to confirmed report')
        rv=_confirmed(l,t)
        if used is not None:used.append({'task':asdict(t),'version':rv.id,'digest':rv.digest})
        return store.load(t,rv)
    st=unique('rf_samples');s=read(st);ft=unique('rf_folds');folds,_=read(ft)
    mt=unique('rf_final_model');enc,model=read(mt);p=RFParameters(**report['parameters'])
    K=len(s.class_codes);m=v.domains.simulation_mask;oof=np.full((len(s.y),K),np.nan)
    for i,(a,b) in enumerate(folds):
        et,_=store.task('rf_encoder_fold',{'fold':i},{},(st,ft))
        dt,_=store.task('rf_fold_model',{'fold':i},{'rf':asdict(p),'workers':1},(et,))
        _,pr=read(dt);oof[b]=pr
    if not np.isfinite(oof).all():raise IntegrityError('Missing reference OOF probabilities')
    data={(y,k):r.values for y,k,r in v.future_predictors};suits={}
    for y in v.targets:
        def segment(start,ix,columns,compute):
            dt,_=store.task('rf_suitability_segment',{'year':y,'start':start,'indices':_bytes_digest(ix),'columns':[_bytes_digest(x) for x in columns],'shape':m.shape,'K':K},{},(mt,))
            return read(dt)
        suits[y]=predict_suitability(model,enc,[data[y,k] for k in s.ids],m,K,segment_callback=segment)
    rf=RFResult(s,p,folds,oof,model,enc,suits,report)
    if rf_identity(rf)!=reference.rf_digest:raise IntegrityError('Restored RF identity differs')
    return rf


def load_scenario(path):
    try:d=json.loads(Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=_unique_object,parse_constant=_bad_constant)
    except (OSError,ValueError) as e:raise ConfigurationError('Cannot read scenario JSON') from e
    if not isinstance(d,dict):raise ConfigurationError('Scenario must be an object')
    kind=d.get('kind');name=d.get('name');phase=d.get('phase','final')
    if not isinstance(name,str) or not name.strip() or name=='reference' or '\0' in name or phase not in ('validation','final') or kind not in ('ablation','future'):
        raise ConfigurationError('Invalid scenario name, phase or kind')
    allowed={'name','phase','kind','zone','include_mcse'}|({'predictor'} if kind=='ablation' else {'replacements'})
    if set(d)-allowed or type(d.get('include_mcse',False)) is not bool:raise ConfigurationError('Unknown scenario fields or invalid MCSE option')
    if kind=='ablation':
        if not isinstance(d.get('predictor'),str) or not d['predictor'].strip():raise ConfigurationError('Missing ablation predictor')
    else:
        rows=d.get('replacements')
        if not isinstance(rows,list) or not rows:raise ConfigurationError('Expected nonempty replacements')
        for row in rows:
            if not isinstance(row,dict) or not {'predictor','year','path','available_year'}<=set(row) or set(row)-{'predictor','year','path','available_year','band'} or any(not isinstance(row[k],str) or not row[k].strip() for k in ('predictor','path')) or any(type(row[k]) is not int for k in ('year','available_year')) or type(row.get('band',1)) is not int or row.get('band',1)<1:
                raise ConfigurationError('Invalid replacement descriptor')
    z=d.get('zone')
    if z is not None and (not isinstance(z,dict) or set(z)-{'path','band'} or not isinstance(z.get('path'),str) or not z['path'].strip() or type(z.get('band',1)) is not int or z.get('band',1)<1):raise ConfigurationError('Invalid zone descriptor')
    return d


def _scenario_inputs(config,v,rf,d):
    """Bind GDAL data and sidecar identity before a new/resumed scenario."""
    rows=[];seen=set();available={(y,k) for y,k,_ in v.future_predictors}
    for raw in d.get('replacements',[]):
        x=FutureReplacement(**raw);key=(x.year,x.predictor)
        if key in seen or key not in available or x.available_year>v.origin:raise ConfigurationError('Invalid replacement identity/availability')
        seen.add(key);j=rf.samples.ids.index(x.predictor)
        r=read_raster(config.resolve_path(x.path),x.band,reference=v.domains.grid,categorical=rf.samples.kinds[j]=='categorical')
        if not r.valid[v.domains.simulation_mask].all():raise ConfigurationError('Replacement lacks domain coverage')
        from prediktor_core.inputs.portable import portable_root,bind_raster
        owner=portable_root(config)
        if owner is not None and Path(r.path).is_relative_to(owner/'Input_data'/'Scenario_predictors'):r=bind_raster(r,owner)
        rows.append(r.metadata())
    if d['kind']=='ablation' and (d['predictor'] not in rf.samples.ids or len(rf.samples.ids)<2):raise ConfigurationError('Ablation requires at least one retained predictor')
    z=d.get('zone');zone=None if z is None else read_raster(config.resolve_path(z['path']),z.get('band',1),reference=v.domains.grid,categorical=True).metadata()
    return {'replacements':rows,'zone':zone}


def run_sensitivity(project,workdir,scenario,output,*,resume=False):
    from prediktor_core.execution.project_snapshot import managed_writer
    with managed_writer(workdir):
        return _run_sensitivity(project,workdir,scenario,output,resume=resume)


def _run_sensitivity(project,workdir,scenario,output,*,resume=False):
    from prediktor_core.execution.project_snapshot import reject_archived, managed_root
    from prediktor_core.execution.admission import load_execution_project, is_v2
    reject_archived(workdir);reject_archived(output)
    config=load_execution_project(project);d=load_scenario(scenario);phase=d.get('phase','final');name=d['name'];root=Path(workdir).resolve();target=Path(output).absolute()
    if target.resolve()!=target or target==root or target in root.parents or (root in target.parents and root/'07_Sensitivity' not in target.parents):raise IntegrityError('Unsafe sensitivity output directory')
    if managed_root(target) is not None and managed_root(target)!=managed_root(root):raise IntegrityError('Output belongs to another managed project')
    if is_v2(config) and d['kind']=='future' and phase!='final':raise ConfigurationError('Future predictor scenario requires final phase')
    if not (root/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Missing source ledger')
    if resume and not (target/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Missing scenario ledger')
    if not resume and target.exists():raise IntegrityError('Sensitivity run already exists')
    with Ledger(root/'Internal/Database') as source:
        source.db.execute('PRAGMA query_only=ON')
        if 'rf_methodology' in source.manifest() or 'allocation_methodology' in source.manifest():raise IntegrityError('M1.2 candidate sensitivity is not admitted')
        v,reference,used=restore_reference(source,config,phase)
        if is_v2(config):
            from prediktor_core.execution.plan_v2 import read_frozen_plan
            from prediktor_core.execution.controller import _check_completed_inputs
            if read_frozen_plan(source)['methodology_version']!='1.1':raise IntegrityError('M1.1 source required')
            _check_completed_inputs(source,config,(phase,))
        if not any(m.status.valid_map for m in reference.members):raise IntegrityError('No valid confirmed FLUS map')
        rf=restore_rf(source,v,reference,used=used)
        # Managed GUI and CLI scenarios keep independently copied, checksummed inputs.
        # Preserve original descriptor and use frozen project-relative paths on resume.
        from prediktor_core.inputs.portable import portable_root
        from prediktor_core.inputs.project_import import _bundle
        from prediktor_core.execution.ipc import atomic_json
        import os
        owner=portable_root(config)
        archived=None
        if owner is not None and d['kind']=='future':
            if resume and (target/'scenario_inputs.json').is_file():
                archived=json.loads((target/'scenario_inputs.json').read_text(encoding='utf-8'))
                if archived['request']!=d:raise IntegrityError('Scenario request changed')
                d=archived['effective']
            elif not resume:
                # Check the external inputs before importing them, without modifying the reference.
                _scenario_inputs(config,v,rf,d)
                effective=json.loads(json.dumps(d))
                for row in effective['replacements']:
                    path,_,_=_bundle(owner,'Scenario_predictors',config.resolve_path(row['path']).resolve())
                    row['path']=Path(os.path.relpath(path,config.path.parent)).as_posix()
                archived={'request':d,'effective':effective};d=effective
        identity=_scenario_inputs(config,v,rf,d)
        manifest={'core_version':NUMERICAL_VERSION,'environment':environment_identity(),'source_run':source.run,'source_manifest':source.manifest_digest,'source_versions':used,'reference_rf':reference.rf_digest,'scenario':d,'inputs':identity}
        db=target/'Internal/Database'
        if resume:ledger=Ledger(db)
        else:
            target.mkdir(parents=True)
            if archived is not None:atomic_json(target/'scenario_inputs.json',archived)
            manifest=producer_manifest(manifest);ledger=Ledger(db,run=uuid.uuid4().hex,manifest=manifest)
        with ledger as l:
            if resume:manifest=producer_manifest(manifest,l.manifest())
            if l.manifest_digest!=configuration_digest(manifest):raise IntegrityError('Sensitivity source or configuration changed')
            life=Lifecycle(l)
            if not resume:life.ready()
            else:life.recover()
            def publish():
                from prediktor_core.execution.ipc import atomic_json
                products={};horizons=[]
                for y in reference.years:
                    e=_confirmed(l,TaskId(l.run,phase,'sensitivity_export',year=y,scenario=name));dest=target/'Results'/str(y);materialize(l,e,dest)
                    horizons.append(e.metadata)
                    for f in e.files:products[(dest/f['name']).relative_to(target).as_posix()]={k:f[k] for k in ('sha256','size_bytes')}
                atomic_json(target/'manifest.json',{'protocol':'scenario_v1','state':str(life.state),'source_run':source.run,'source_manifest':source.manifest_digest,'request_digest':l.manifest_digest,'horizons':horizons,'products':products})
            if life.state in (R.COMPLETED,R.COMPLETED_WITH_WARNINGS):
                publish()
                return {'state':str(life.state),'directory':str(target),'source_run':source.run}
            life.resume()
            def poll():
                path=target/'control.json'
                if path.exists() and life.state==R.RUNNING:
                    action=json.loads(path.read_text())['action'];path.unlink()
                    if action=='pause':life.request_pause()
                    elif action=='stop':life.request_stop()
                    else:raise IntegrityError('Invalid control action')
                return life.should_stop()
            try:
                store=RFStorage(life,phase,poll=poll,scenario=name)
                def compute():
                    if d['kind']=='ablation':return ablate_predictor(v,rf,d['predictor'],profile=reference.profile)
                    return future_predictors(v,config,rf,[FutureReplacement(**x) for x in d['replacements']])
                alt,at=store.get('sensitivity_rf',manifest,{},compute)
                if _scenario_inputs(config,v,rf,d)!=identity:raise IntegrityError('Scenario inputs changed during RF calculation')
                result=run_paired_ensemble(v,rf,alt,reference,lifecycle=life,scenario=name,should_stop=poll,plan_parents=(at,))
                if not result.complete:raise SafeInterruption('Sensitivity interrupted')
                for year in reference.years:
                    if poll():raise SafeInterruption('Sensitivity export boundary')
                    t=TaskId(l.run,phase,'sensitivity_export',year=year,scenario=name)
                    parents=(at,)+phase_tasks(l,phase,('sensitivity_plan','flus'),scenario=name)
                    key=cache_key('sensitivity_export',inputs=manifest,parameters={'year':year,'alternative_rf':rf_identity(alt)},versions={'core':NUMERICAL_VERSION});l.register(t,key,parents=parents)
                    with TemporaryDirectory(dir=l.root,prefix='sensitivity-export-') as tmp:
                        def work(*_):
                            z=d.get('zone');out=export_sensitivity(v,rf,alt,reference,result,year,Path(tmp)/'out',zone_path=None if z is None else config.resolve_path(z['path']),zone_band=1 if z is None else z.get('band',1),include_mcse=d.get('include_mcse',False),validation_config=config if phase=='validation' else None)
                            from prediktor_core.execution.controller import _write_json
                            _write_json(out/'rf_report.json',alt.report)
                            if _scenario_inputs(config,v,rf,d)!=identity:raise IntegrityError('Scenario inputs changed during export')
                            stats=json.loads((out/'sensitivity.json').read_text(encoding='utf-8'));n=stats['B_pair']
                            return Outcome('EXPORT_CONFIRMED' if n else 'COMPLETED_WITH_WARNINGS',bool(n),{'year':year,'scenario':name,'B_pair':n,'status':'AVAILABLE' if n else 'NO_VALID_PAIRS'}, {p.name:p for p in out.iterdir()})
                        e=life.run_task(t,work)
                    materialize(l,e,target/'Results'/str(year))
                if life.state==R.RUNNING:
                    if is_v2(config):_check_completed_inputs(source,config,(phase,))
                    life.finish();publish()
            except SafeInterruption:life.settle()
            except BaseException as exc:
                with l._transaction():
                    if life.state==R.RUNNING:life._set(R.ACTION_REQUIRED if isinstance(exc,IntegrityError) else R.INTERRUPTED,str(exc))
                raise
            return {'state':str(life.state),'directory':str(target),'source_run':source.run}
