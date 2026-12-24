"""Development controller for reference validation and prediction.
Not the final production DAG/IPC implementation. RF units and TPE journal
are durable. Only the controller opens a writable SQLite DB.
"""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json,os,shutil,sqlite3,uuid
import numpy as np
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.execution.compatibility import producer_manifest
from .admission import load_execution_project, admit_run
from .status_reader import read_status
from prediktor_core.inputs.verification import verify_phase
from prediktor_core.inputs.identity import configuration_digest,file_identity
from prediktor_core.common.exceptions import IntegrityError,InputVerificationError
from prediktor_core.common.statuses import RunStatus as R
from prediktor_core.ctmc.report import plain
from prediktor_core.random_forest import fit_phase_rf
from prediktor_core.ensemble import run_ensemble,summarize,prefix_stability
from prediktor_core.validation import evaluate_ensemble
from prediktor_core.storage import Ledger
from .identity import TaskId,cache_key
from .lifecycle import Lifecycle,Outcome,SafeInterruption,artifact_path
from .durable import durable_pilots,durable_base,array_identity,map_identity
from .ctmc_only import export_ctmc_only
from .dependencies import existing,phase_tasks


def _write_json(path,value):
    path.write_text(json.dumps(plain(value),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')


def _write_json_array(path, rows, *, poll=None):
    """Write one row at a time with exactly the reference JSON formatting.

    The caller owns a temporary export stage; interrupted writes are never
    published as confirmed artifacts. Only a single row is materialized.
    """
    with path.open('w',encoding='utf-8') as f:
        f.write('[')
        first=True
        for row in rows:
            if poll is not None and poll():raise SafeInterruption('Bootstrap diagnostics export interrupted')
            text=json.dumps(plain(row),ensure_ascii=False,allow_nan=False,indent=2)
            f.write('\n  ' if first else ',\n  ')
            f.write(text.replace('\n','\n  '))
            first=False
        f.write(']' if first else '\n]')


def _tiff(path,v,a,*,categorical=False):
    import rasterio
    g=v.domains.grid;m=v.domains.simulation_mask;arr=np.asarray(a)
    if categorical and arr.shape!=m.shape:raise IntegrityError('Invalid categorical map')
    if arr.ndim not in (2,3) or arr.shape[-2:]!=m.shape:raise IntegrityError('Invalid output grid')
    count=1 if arr.ndim==2 else arr.shape[0];codes=np.asarray(v.classes.codes,dtype=np.int64)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),rasterio.open(path,'w',driver='GTiff',height=g.rows,width=g.cols,count=count,dtype='int64' if categorical else 'float32',crs=g.crs_wkt,transform=rasterio.Affine.from_gdal(*g.geotransform),compress='deflate',nodata=None if categorical else np.nan) as ds:
        for _,window in ds.block_windows(1):
            r,c=window.toslices();valid=m[r,c]
            if categorical:
                x=np.zeros(valid.shape,dtype=np.int64);x[valid]=codes[arr[r,c][valid]];x=x[None]
            else:x=(arr[r,c][None] if arr.ndim==2 else arr[:,r,c]).astype(np.float32)
            ds.write(x,window=window);ds.write_mask(valid.astype(np.uint8)*255,window=window)
        if count==v.classes.size and not categorical:
            for i,k in enumerate(v.classes.codes,1):ds.set_band_description(i,str(k))


def _export(life,v,result,year,profile,*,validation=None,poll=None):
    l=life.ledger;t=TaskId(l.run,v.phase,'export',year=year);key=cache_key('export',inputs={'phase':result.phase_digest,'rf':result.rf_digest,'year':year,'members':[{'year':r.year,'id':r.realization,'status':str(r.status),'fractions':None if r.fractions is None else array_identity(r.fractions),'quotas':None if r.quotas is None else array_identity(r.quotas),'map':map_identity(r.map),'hard_flow':getattr(r.result,'hard_flow',None),'rf_flow':getattr(r.result,'rf_flow',None),'reason':getattr(r.result,'reason',None)} for r in sorted(result.members,key=lambda r:(r.year,r.realization)) if r.year<=year],'base':next(x for x in result.base['projections'] if x['year']==year),'bootstrap_diagnostics':[configuration_digest(plain(b.diagnostics())) for b in result.bootstraps],'validation':None if validation is None else validation['observed_identity']},parameters={'prefixes':profile.stability_prefixes,**({'allocation_strategy':result.allocation_strategy} if result.allocation_strategy!='reference' else {})},versions={'core':NUMERICAL_VERSION});parents=phase_tasks(l,v.phase,('ensemble_plan','base_ctmc','rf','flus'))
    if result.allocation_strategy!='reference':parents+=phase_tasks(l,v.phase,('flus',),scenario=result.allocation_strategy)
    parents=tuple(p for p in parents if p.stage!='flus' or p.year<=year)
    l.register(t,key,parents=parents)
    with TemporaryDirectory(dir=l.root,prefix='export-stage-') as d:
        root=Path(d)
        def work(checkpoint,save,should_stop):
            snapshot=None
            if checkpoint is not None:
                if checkpoint.metadata.get('key')!=key:raise IntegrityError('Aggregate snapshot identity differs')
                snapshot=(checkpoint.metadata['ids'],artifact_path(l,checkpoint,'counts.npy'))
            def save_counts(ids,path):
                save({'key':key,'ids':list(ids)}, {'counts.npy':path})
                if poll is not None and poll():raise SafeInterruption('Aggregate snapshot saved')
            s=summarize(result,v,year,count_path=root/'counts.npy',product_dir=root/'products',snapshot=snapshot,save_snapshot=save_counts);sp=s.pop('spatial');s['stability']=prefix_stability(result,v,year,profile.stability_prefixes,count_path=root/'prefix_counts.npy');sources={}
            if sp is not None:
                for name,k,cat in [('LULC_Mode','mode',True),('LULC_Probabilities','probabilities',False),('Modal_Probability','modal_probability',False),('Normalized_Entropy','entropy',False),('Change_Probability','change_probability',False),('Modal_Margin','modal_margin',False)]:
                    p=root/(name+'.tif');_tiff(p,v,sp[k],categorical=cat);sources[p.name]=p
                s['spatial']={k:x for k,x in sp.items() if not isinstance(x,np.ndarray)}
                for arr in sp.values():
                    if isinstance(arr,np.memmap):arr._mmap.close()
            if result.allocation_strategy!='reference':
                s['allocation_methodology']=l.manifest()['allocation_methodology']
                rows=[]
                for r in sorted((r for r in result.members if r.year==year),key=lambda r:r.realization):
                    md=getattr(r.result,'diagnostics',None) or {}
                    rows.append({'realization':r.realization,'status':str(r.status),'transition_quotas':md.get('transition_quotas'),'actual_transitions':md.get('actual') if r.status.valid_map else None,'target_changes':md.get('target_changes'),'actual_changes':md.get('actual_changes') if r.status.valid_map else None})
                p=root/'endpoint_transitions.json';_write_json(p,{'methodology':s['allocation_methodology'],'class_codes':result.class_codes,'year':year,'per_id':rows});sources[p.name]=p
            _write_json(root/'summary.json',s);sources['summary.json']=root/'summary.json'
            earlier=sorted(y for y in result.years if y<year)
            if earlier:
                from prediktor_core.postprocessing import paired_year_quantities
                p=root/'paired_year_quantities.json';_write_json(p,[paired_year_quantities(result,v,y,year,kind=kind) for y in earlier for kind in ('ctmc','target','flus')]);sources[p.name]=p
            # Long-form CSV retains each planned ID including upstream failures.
            p=root/'quantities_per_id.csv'
            with p.open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['realization','status','class_code','ctmc_fraction','target_count','actual_count','E','E_fraction','hard_flow_deficit','rf_flow_deficit','reason'])
                for row in s['quantities']['per_id']:
                    for k,code in enumerate(v.classes.codes):
                        w.writerow([row['realization'],row['status'],code,*[row[key][k] if row[key] is not None else 'N/A' for key in ('ctmc_fractions','target_counts','actual_counts')],*[row[key] if row[key] is not None else 'N/A' for key in ('E','E_fraction','hard_flow_deficit','rf_flow_deficit','reason')]])
            sources[p.name]=p
            _write_json_array(root/'bootstrap_diagnostics.json',(b.diagnostics() for b in sorted(result.bootstraps,key=lambda x:x.realization)),poll=poll);sources['bootstrap_diagnostics.json']=root/'bootstrap_diagnostics.json'
            if validation is not None:
                _write_json(root/'validation.json',{k:x for k,x in validation.items() if k!='agreement'});sources['validation.json']=root/'validation.json'
                if validation['agreement'] is not None:
                    import rasterio
                    a=validation['agreement'];m=a>=1;g=v.domains.grid;p=root/'Agreement.tif'
                    with rasterio.open(p,'w',driver='GTiff',height=g.rows,width=g.cols,count=1,dtype='uint8',crs=g.crs_wkt,transform=rasterio.Affine.from_gdal(*g.geotransform),compress='deflate',nodata=0) as ds:
                        ds.write(np.where(m,a,0).astype(np.uint8),1)
                    sources[p.name]=p
            return Outcome('EXPORT_CONFIRMED',True,{'year':year,'observed_identity':None if validation is None else validation['observed_identity']},sources)
        return life.run_task(t,work)


def _materialize(l,version,target):
    from .export_recovery import materialize
    return materialize(l,version,target)


def request_control(workdir,action):
    if action not in ('pause','stop'):raise InputVerificationError('Invalid control request')
    root=Path(workdir).resolve();path=root/'Internal/Database/ledger.sqlite3'
    from .project_snapshot import reject_archived
    reject_archived(root)
    if not path.is_file():raise IntegrityError('Ledger not found')
    # Avoid rebuilding the entire progress snapshot just to submit a request.
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    try:state=db.execute('SELECT state FROM lifecycle').fetchone()
    finally:db.close()
    if not state or state[0] not in ('RUNNING','RECOVERING'):raise IntegrityError('Run is not active')
    from .ipc import atomic_json
    atomic_json(root/'control.json',{'action':action})
    return {'requested':action,'state':'REQUESTED'}



def _check_completed_inputs(l,config,phases,*,failed=False):
    """A status read is historical; resume is an execution request.

    Revalidate the already completed phases only, never mutate a historical
    result on a mismatch. A new configuration requires an explicit new run.
    """
    for phase in phases:
        t=TaskId(l.run,phase,'verify')
        old=l.confirmed(t) if existing(l,t) else None
        if old is None:
            if failed:break
            raise IntegrityError('Completed run lacks verified input manifest')
        v=verify_phase(config,phase)
        if old.metadata.get('phase_input_digest')!=v.metadata['phase_input_digest']:
            raise IntegrityError(f'Input identity changed in {phase}; completed run is frozen; create a new run')
        if phase=='validation':
            from prediktor_core.inputs.verification import evaluation_inputs
            export=TaskId(l.run,phase,'export',year=v.targets[0])
            if existing(l,export):
                row=l.task(export)
                if row['result'] is not None:
                    identity=l.version_metadata(row['result']).metadata.get('observed_identity')
                    if identity is not None and configuration_digest(evaluation_inputs(config,v)[0].metadata())!=configuration_digest(identity):
                        raise IntegrityError('Holdout identity changed; completed validation is frozen')


def run_project(project,workdir,*,resume=False,profile=None,budget=None,reuse_from=None,disk_reserve_bytes=None,workflow=None,large_domain_rf_workers=None,large_domain_bootstrap_backend="numpy",large_domain_fast_flus=False,large_domain_resources=None,rf_strategy="reference",allocation_strategy="reference",ctmc_solver="reference"):
    """New immutable execution, optionally reuse verified units from a trusted run."""
    from .project_snapshot import managed_writer,reject_archived
    reject_archived(workdir)
    if reuse_from is not None:reject_archived(reuse_from)
    with managed_writer(workdir):
        if reuse_from is None:return _run_project(project,workdir,resume=resume,profile=profile,budget=budget,disk_reserve_bytes=disk_reserve_bytes,workflow=workflow,large_domain_rf_workers=large_domain_rf_workers,large_domain_bootstrap_backend=large_domain_bootstrap_backend,large_domain_fast_flus=large_domain_fast_flus,large_domain_resources=large_domain_resources,rf_strategy=rf_strategy,allocation_strategy=allocation_strategy,ctmc_solver=ctmc_solver)
        from .cross_run import CrossRunReuse
        source=Path(reuse_from).resolve();target=Path(workdir).resolve()
        if source==target or source in target.parents or target in source.parents:
            raise IntegrityError('Reuse source and destination must be separate run directories')
        with Ledger(source/'Internal'/'Database') as old:
            reuse=CrossRunReuse(old)
            old.db.execute('PRAGMA query_only=ON')
            return _run_project(project,workdir,resume=resume,profile=profile,budget=budget,reuse=reuse,disk_reserve_bytes=disk_reserve_bytes,workflow=workflow,large_domain_rf_workers=large_domain_rf_workers,large_domain_bootstrap_backend=large_domain_bootstrap_backend,large_domain_fast_flus=large_domain_fast_flus,large_domain_resources=large_domain_resources,rf_strategy=rf_strategy,allocation_strategy=allocation_strategy,ctmc_solver=ctmc_solver)


def _run_project(project,workdir,*,resume=False,profile=None,budget=None,reuse=None,disk_reserve_bytes=None,workflow=None,large_domain_rf_workers=None,large_domain_bootstrap_backend="numpy",large_domain_fast_flus=False,large_domain_resources=None,rf_strategy="reference",allocation_strategy="reference",ctmc_solver="reference"):
    from .cross_run import environment_identity
    from .resources import estimate_ensemble_storage,check_disk_space
    from prediktor_core.common.exceptions import ResourceError
    if disk_reserve_bytes is not None and (type(disk_reserve_bytes) is not int or disk_reserve_bytes<0):raise ResourceError("Invalid disk reserve")
    config=load_execution_project(project);profile=profile or config.reference_profile
    workflow,phases,m11_plan=admit_run(config,workflow,profile)
    root=Path(workdir).resolve();db=root/'Internal'/'Database';manifest={'config_digest':config.digest,'profile':profile.to_dict(),'core_version':NUMERICAL_VERSION,'environment':environment_identity()}
    if m11_plan is not None:manifest['m11_plan_digest']=m11_plan['plan_digest']
    # Explicit opt-in resource policy, separate from the scientific profile.
    resource_plan=None;disk_guard=None;objective_policy=None
    requested_sensitivity=m11_plan is not None and any(a["status"]!="NOT_REQUESTED" for p in m11_plan["phases"] for a in p["analyses"])
    from .admission import admit_rf_strategy
    admit_rf_strategy(rf_strategy,phases,m11_plan,reuse=reuse is not None,folds=profile.rf_folds)
    from .ctmc_policy import admit_ctmc_solver
    solver_policy=admit_ctmc_solver(ctmc_solver,rf_strategy,reuse=reuse is not None,sensitivity=requested_sensitivity)
    if solver_policy is not None:manifest["ctmc_numerical_policy"]=solver_policy
    if rf_strategy=="m12-ledger":
        from prediktor_core.random_forest.m12_screening import protocol_identity
        manifest['rf_methodology']=protocol_identity()
    from prediktor_core.flus.endpoint import PROTOCOL as ENDPOINT_PROTOCOL
    from prediktor_core.ensemble.execution import endpoint_methodology
    if allocation_strategy not in ('reference',ENDPOINT_PROTOCOL):raise InputVerificationError('Unknown allocation strategy')
    if allocation_strategy==ENDPOINT_PROTOCOL:
        if requested_sensitivity or reuse is not None or large_domain_fast_flus or not phases or phases[0]!='validation' or (budget is None and large_domain_resources is None):
            raise InputVerificationError('Experimental endpoint requires validation, worker budget, no sensitivity, cross-run reuse or fast_flus')
        manifest['allocation_methodology']=endpoint_methodology()
    grouped_sensitivity=False
    if large_domain_resources is not None:
        from .large_domain_resources import LargeDomainResources, saved_workers
        from prediktor_core.random_forest.worker_budget import plan_rf_workers
        from .resources import experimental_r10a9_budget
        from dataclasses import replace
        if not isinstance(large_domain_resources,LargeDomainResources):raise ResourceError('Invalid large-domain resource policy')
        if large_domain_rf_workers is not None:raise ResourceError('Specify automatic RF resource policy or explicit RF workers, not both')
        if disk_reserve_bytes is not None:raise ResourceError('Specify disk reserve in the large-domain resource policy only')
        if large_domain_resources.staged_disk and tuple(row[0] for row in large_domain_resources.staged_disk)!=tuple(phases):raise ResourceError('Staged disk policy does not cover requested phases')
        grouped_sensitivity=large_domain_resources.grouped_sensitivity
        if grouped_sensitivity!=requested_sensitivity:raise InputVerificationError("Grouped sensitivity policy does not match requested analyses")
        resource_plan=plan_rf_workers(large_domain_resources.rf,resume_workers=saved_workers(root) if resume else None)
        large_domain_rf_workers=resource_plan.workers
        disk_reserve_bytes=large_domain_resources.disk_reserve_bytes
        if budget is None:
            budget=replace(experimental_r10a9_budget(max_workers=large_domain_resources.rf.max_workers),headroom_bytes=large_domain_resources.rf.memory_reserve_bytes)
        manifest['large_domain_resource_policy']=large_domain_resources.manifest()
    # Guard every explicitly reserved run, including compatible sensitivity.
    # This is a safe-boundary free-space check, not a filesystem quota.
    if disk_reserve_bytes is not None:
        from .large_domain_resources import DiskGuard
        disk_guard=DiskGuard(root,disk_reserve_bytes)

    # Experimental R10B8A RF execution policy; independent of the scientific
    # profile. Freeze it in the manifest, including the worker count. Resume
    # requires the same explicit policy and cannot silently change identity.
    if large_domain_rf_workers is not None:
        if type(large_domain_rf_workers) is not int or large_domain_rf_workers < 1:
            raise InputVerificationError('Invalid large-domain RF worker count')
        if requested_sensitivity and not grouped_sensitivity:
            raise InputVerificationError('Experimental large-domain RF mode requires explicit grouped sensitivity policy')
        manifest['rf_execution_policy']={'mode':'large-domain-rf-v1','workers':large_domain_rf_workers}
        if large_domain_resources is not None and large_domain_resources.rf_tree_batch_size is not None:
            manifest['rf_execution_policy'].update(mode='large-domain-grouped-rf-v1',tree_batch_size=large_domain_resources.rf_tree_batch_size)
            # Local dev36 acceptance candidate: grouped execution explicitly
            # opts into the new objective engine. Freeze its identity on disk.
            # Keep sensitivity on the previous path until its separate gates pass.
            if not requested_sensitivity and rf_strategy=="reference":
                from prediktor_core.random_forest.objective_acceleration import ObjectiveAcceleration
                objective_policy=dict(max_workers=min(8,large_domain_resources.rf.max_workers or 8),
                                      reserve_bytes=max(768*1024**2,large_domain_resources.rf.memory_reserve_bytes))
                manifest['rf_execution_policy']['objective_acceleration']=ObjectiveAcceleration(**objective_policy).policy_identity()


    # Experimental exact science backends are technical, not profile changes.
    if large_domain_bootstrap_backend not in ("numpy","numba") or type(large_domain_fast_flus) is not bool:
        raise InputVerificationError("Invalid large-domain science backend")
    if large_domain_bootstrap_backend != "numpy" or large_domain_fast_flus:
        if m11_plan is not None and any(a["status"]!="NOT_REQUESTED" for p in m11_plan["phases"] for a in p["analyses"]):
            raise InputVerificationError("Experimental large-domain science mode does not yet support sensitivity analyses")
        policy={"mode":"large-domain-science-v1","bootstrap":large_domain_bootstrap_backend,"fast_flus":large_domain_fast_flus}
        if large_domain_bootstrap_backend == "numba":
            from prediktor_core.bootstrap.compiled_aggregation import check_backend
            policy.update(check_backend())
        manifest["science_execution_policy"]=policy

    from prediktor_core.inputs.portable import portable_root,input_inventory
    portable=portable_root(config)
    if portable is not None and config.path==portable/'Run_configs'/(root.name+'.json') and root==portable/'Results'/root.name:
        manifest['portable_inputs']=input_inventory(config,portable)
    frozen_params=None
    if workflow=='final' and config.has_holdout:
        from .validation_source import pin_path
        if reuse is not None and ('portable_inputs' in manifest or pin_path(config).exists()):raise IntegrityError('Managed final-only runs require automatic compatible validation selection, not explicit reuse')
        # A final-only run may not tune on the temporal holdout. The source
        # must contain a completed compatible validation with frozen RF parameters.
        from prediktor_core.random_forest import RFParameters
        if reuse is None and portable is not None and 'portable_inputs' in manifest:
            from .validation_source import find_validation_source,read_resume_source,pin_path
            pinned=read_resume_source(root) if resume else None
            sidecar=pin_path(config)
            if sidecar.is_file():
                from .validation_source import read_pin
                saved=read_pin(config)
                if resume and configuration_digest(saved)!=configuration_digest(pinned):raise IntegrityError('Validation source pin differs from run manifest')
                pinned=saved
            if resume and pinned is None:raise IntegrityError('Missing frozen validation source')
            source,_=find_validation_source(config,profile,exclude=root.name,pinned=pinned)
            if source is None:raise InputVerificationError('No compatible completed validation run. Run Validation + future prediction or Model validation only first.')
            frozen_params=RFParameters(**source['parameters']);manifest['validation_source']=source
        else:
            if reuse is None:raise InputVerificationError('Final-only workflow with holdout requires --reuse-from a completed compatible validation run')
            old=reuse.source
            if configuration_digest(old.manifest()['profile'])!=configuration_digest(profile.to_dict()):raise IntegrityError('Validation source profile differs')
            _check_completed_inputs(old,config,('validation',))
            t=TaskId(old.run,'validation','rf')
            if not existing(old,t) or not old.task(t)['valid']:raise IntegrityError('Validation source has no confirmed RF parameters')
            rf_version=old.confirmed(t)
            frozen_params=RFParameters(**rf_version.metadata['parameters'])
            manifest['validation_source']={'run':old.run,'manifest':old.manifest_digest,'rf_digest':rf_version.digest,'parameters':asdict(frozen_params)}
    manifest['workflow']=workflow
    if resume:
        ledger=Ledger(db)
    else:
        if root.exists():raise IntegrityError('Run directory already exists')
        root.mkdir(parents=True);db.parent.mkdir();manifest=producer_manifest(manifest);ledger=Ledger(db,run=uuid.uuid4().hex,manifest=manifest);_write_json(root/'project.json',config.to_dict())
    with ledger as l:
        l.reuse_source=reuse
        if resume:manifest=producer_manifest(manifest,l.manifest())
        if l.manifest_digest!=configuration_digest(manifest):raise IntegrityError('Run configuration differs')
        if m11_plan is not None:
            from .plan_v2 import freeze_plan,read_frozen_plan
            if resume:
                if read_frozen_plan(l)['plan_digest']!=m11_plan['plan_digest']:raise IntegrityError('Frozen M1.1 plan differs from current plan')
            else:freeze_plan(l,config)
        life=Lifecycle(l)
        if not resume:life.ready()
        else:
            from .export_recovery import _recover_derived_with_audit,restore_completed_exports
            historical=life.state in (R.COMPLETED,R.COMPLETED_WITH_WARNINGS,R.FAILED)
            if historical:
                _check_completed_inputs(l,config,phases,failed=life.state==R.FAILED)
            else:
                # Accept a queued Pause/Stop while the exclusive writer is
                # auditing. Complete the integrity check before any dispatch.
                with l._transaction():life._set(R.RECOVERING,'Checking confirmed artifacts')
            try:
                retired,audit=_recover_derived_with_audit(life)
                life._recover_from_audit(audit)
            except BaseException as exc:
                if life.state==R.RECOVERING:
                    with l._transaction():life._set(R.ACTION_REQUIRED if isinstance(exc,IntegrityError) else R.INTERRUPTED,str(exc))
                raise
            if life.state in (R.COMPLETED,R.COMPLETED_WITH_WARNINGS,R.FAILED):
                repaired=restore_completed_exports(l,root)
                from prediktor_core.reporting.summary import try_report
                report=try_report(l,root)
                return {'state':str(life.state),'directory':str(root),'input_identity':'UNCHANGED','restored_exports':repaired,'retired_derived_versions':retired,'report':report}
        if resume:life._resume_recovered()
        else:life.resume()
        params=frozen_params
        from .progress import ProgressClock
        clock=ProgressClock(l,config,profile,phases)
        def poll():
            clock.tick()
            p=root/'control.json'
            if p.exists() and life.state==R.RUNNING:
                action=json.loads(p.read_text())['action'];p.unlink()
                if action=='pause':life.request_pause()
                elif action=='stop':life.request_stop()
                else:raise IntegrityError('Unknown control request')
            stopping=life.should_stop()
            if disk_guard is not None and not stopping:disk_guard.check()
            return stopping
        def report_batch(report):
            # Technical observations only; the ledger remains the result authority.
            path=root/'Internal'/'parallel_reports.jsonl'
            with path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(plain(asdict(report)),allow_nan=False)+'\n')
        staged=large_domain_resources is not None and bool(large_domain_resources.staged_disk)
        def admit_stage(phase,stage,scenario=None):
            if not staged:return
            estimate={'total_payload_estimate':large_domain_resources.stage_bytes(phase,stage)}
            free=shutil.disk_usage(root).free
            with (root/'Internal'/'disk_reports.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'phase':phase,'stage':stage,'scenario':scenario,'estimate':estimate,'reserve_bytes':disk_reserve_bytes,'free_bytes':free,'scope':'staged_v1_incremental_payload_scenario'},allow_nan=False)+'\n')
            check_disk_space(root,estimate,reserve_bytes=disk_reserve_bytes,free_bytes=free)
        def sensitivity(v, **kwargs):
            if m11_plan is not None:
                from prediktor_core.sensitivity.dispatch import dispatch_phase
                phase_plan=next(p for p in m11_plan['phases'] if p['phase']==v.phase)
                ablation={}
                if grouped_sensitivity:
                    def admit_ablation(scenario):
                        if disk_guard is not None:disk_guard.check(force=True)
                        admit_stage(v.phase,'predictor',scenario)
                        admitted=plan_rf_workers(large_domain_resources.rf,resume_workers=large_domain_rf_workers)
                        with (root/'Internal'/'resource_reports.jsonl').open('a',encoding='utf8') as f:
                            f.write(json.dumps({'phase':v.phase,'scenario':scenario,'rf_plan':asdict(admitted),'policy':large_domain_resources.manifest()},allow_nan=False)+'\n')
                    ablation=dict(rf_tree_batch_size=large_domain_resources.rf_tree_batch_size,rf_workers=large_domain_rf_workers,rf_admission=admit_ablation)
                if staged:ablation['spatial_admission']=lambda scenario:admit_stage(v.phase,'spatial',scenario)
                dispatch_phase(config,v,profile,phase_plan,lifecycle=life,root=root,clock=clock,poll=poll,budget=budget,report_sink=report_batch,**ablation,**kwargs)
        try:
            for phase in phases:
                if poll():raise SafeInterruption('Phase boundary')
                clock.switch(phase,'verify')
                v=verify_phase(config,phase);t=TaskId(l.run,phase,'verify');ck=cache_key('verify',inputs={'phase':v.metadata['phase_input_digest']},parameters={},versions={'core':NUMERICAL_VERSION});l.register(t,ck);life.run_task(t,lambda *_:Outcome('INPUTS_VERIFIED',True,v.manifest(),{}))
                clock.close(phase,'verify');clock.switch(phase,'base')
                # Original CTMC is independent of NBB and RF. Seal it first.
                base=durable_base(life,v,profile);clock.close(phase,'base')
                if poll():raise SafeInterruption('Original CTMC boundary')
                from prediktor_core.bootstrap.npi import pilot_plan
                plan=pilot_plan(v.domains.calibration_mask,[y for y,_ in v.historical])
                clock.pilot_plan(phase,len(plan.sides) if plan.feasible and plan.roles[1]!=plan.roles[2] else 0,profile.pilot_sizes)
                F=profile.rf_folds;P=len(config.to_dict()['predictors']);H=len(v.targets);trials=profile.tpe_trials if params is None else 0
                trial_units=285 if rf_strategy=='m12-ledger' and phase=='validation' else (trials if large_domain_rf_workers is not None else F*trials)
                clock.plan(phase,'rf',4+F*(2+P*profile.permutation_repeats)+trial_units+H*((v.domains.n_sim+65535)//65536))
                if grouped_sensitivity:
                    spec=next(a for pp in m11_plan['phases'] if pp['phase']==phase for a in pp['analyses'] if a['analysis']=='predictor')
                    n=len(spec['alternatives'])
                    if n:clock.plan(phase,'sensitivity_predictor',2+n*(H*profile.ensemble_size+H+2+3+F*(2+(P-1)*profile.permutation_repeats)+H*((v.domains.n_sim+65535)//65536)))
                reason=None
                if base['generator'] is None:
                    reason='CTMC_CALIBRATION_FAILURE'
                elif not plan.feasible:
                    pilot=durable_pilots(life,v,profile=profile,budget=budget,poll=poll,report_sink=report_batch,aggregation_backend=large_domain_bootstrap_backend)
                    if pilot['status']!='NO_NBB' or pilot['side'] is not None:raise IntegrityError('Inconsistent NBB decision')
                    reason='NO_NBB'
                if reason is not None:
                    for group in ('rf','pilot','ensemble'):clock.close(phase,group,skipped=True)
                    clock.switch(phase,'export')
                    for year in v.targets:
                        if poll():raise SafeInterruption('CTMC-only export boundary')
                        e=export_ctmc_only(life,config,v,base,year,reason=reason)
                        target=root/('05_Validation' if phase=='validation' else '06_Future_Prediction')/str(year)
                        _materialize(l,e,target)
                    clock.close(phase,'export')
                    sensitivity(v,unavailable=reason)
                    if reason=='CTMC_CALIBRATION_FAILURE':
                        # Stop the run rather than train final RF on an unvalidated
                        # configuration after a failed original validation fit.
                        life.finish(failure=f'{phase}: original CTMC calibration failed')
                        break
                    continue
                if staged:admit_stage(phase,'rf')
                if disk_reserve_bytes is not None and not staged:
                    # Full phase payload: includes already computed products on
                    # resume/reuse, intentionally conservative. No scientific edits.
                    g=v.domains.grid
                    estimate=estimate_ensemble_storage(g.rows*g.cols,v.classes.size,profile.ensemble_size,len(v.targets),8)
                    if m11_plan is not None:
                        pp=next(p for p in m11_plan['phases'] if p['phase']==phase)
                        n=1+sum(len(a['alternatives']) for a in pp['analyses'] if a['analysis']!='temporal')
                        estimate={k:value*n for k,value in estimate.items()}
                    if large_domain_resources is not None:
                        estimate['additional_phase_payload']=large_domain_resources.additional_phase_disk_bytes
                        estimate['total_payload_estimate']+=estimate['additional_phase_payload']
                    free=shutil.disk_usage(root).free
                    with (root/'Internal'/'disk_reports.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps({'phase':phase,'estimate':estimate,'reserve_bytes':disk_reserve_bytes,'free_bytes':free,'scope':'full_phase_uncompressed_payload'},allow_nan=False)+'\n')
                    check_disk_space(root,estimate,reserve_bytes=disk_reserve_bytes,free_bytes=free)
                if (m11_plan is not None or rf_strategy=='m12-ledger') and phase=='final' and config.has_holdout and params is None:
                    raise InputVerificationError('No frozen validation RF parameters; final tuning on the holdout is forbidden')
                clock.switch(phase,'rf')
                if disk_guard is not None:disk_guard.check(force=True)
                if large_domain_resources is not None:
                    # Recheck after input verification; do not change frozen count.
                    resource_plan=plan_rf_workers(large_domain_resources.rf,resume_workers=large_domain_rf_workers)
                    with (root/'Internal'/'resource_reports.jsonl').open('a',encoding='utf8') as f:
                        f.write(json.dumps({'phase':phase,'rf_plan':asdict(resource_plan),'policy':large_domain_resources.manifest()},allow_nan=False)+'\n')
                journal=root/'Internal'/f'{phase}-tpe.json'
                rf_options={} if large_domain_rf_workers is None else dict(workers=large_domain_rf_workers,compact_storage=True,objective_only_storage=True,sequential_folds=True,sequential_models=True)
                if large_domain_resources is not None and large_domain_resources.rf_tree_batch_size is not None:
                    rf_options["tree_batch_size"]=large_domain_resources.rf_tree_batch_size
                    if objective_policy is not None and params is None:
                        rf_options['objective_acceleration']=ObjectiveAcceleration(**objective_policy)

                if rf_strategy=="m12-ledger" and phase=="validation":
                    rf_options["rf_strategy"]=rf_strategy
                    other_units=4+F*(2+P*profile.permutation_repeats)+H*((v.domains.n_sim+65535)//65536)
                    rf_options['screening_plan_callback']=lambda plan:clock.rf_screening_plan(phase,plan,other_units)
                rf=fit_phase_rf(v,config,profile,parameters=params,journal=journal if params is None else None,lifecycle=life,poll=poll,**rf_options);params=rf.parameters
                if rf_strategy=='m12-ledger' and phase=='final':rf.report['rf_strategy']='m12-frozen-validation'
                if poll():raise SafeInterruption('RF phase boundary')
                # Confirm the assembled RF report after all durable units.
                from prediktor_core.ensemble.execution import rf_identity
                t=TaskId(l.run,phase,'rf');ck=cache_key('rf',inputs={'phase':v.metadata['phase_input_digest'],'rf':rf_identity(rf)},parameters=profile.to_dict(),versions={'core':NUMERICAL_VERSION});parents=phase_tasks(l,phase,('verify','rf_samples','rf_folds','rf_encoder_fold','rf_trial_objective','rf_screening_fold','rf_fold_model','rf_final_model','rf_permutation','rf_suitability_segment'))
                if phase=='final' and config.has_holdout:parents+=existing(l,TaskId(l.run,'validation','rf'))
                l.register(t,ck,parents=parents);life.run_task(t,lambda *_:Outcome('RF_CONFIRMED',True,rf.report,{}))
                if large_domain_rf_workers is not None and not grouped_sensitivity:
                    # No sensitivity requires the full reference RF object. All RF artifacts
                    # and the complete report are already confirmed; the spatial
                    # ensemble requires only the suitability arrays and identity.
                    # Do not retain the trained forest, samples, OOF and fold
                    # arrays while allocating bootstrap/FLUS workers.
                    from types import SimpleNamespace
                    rf=SimpleNamespace(suitability=rf.suitability,report={k:rf.report[k] for k in ('phase_input_digest','parameters','class_codes')})
                clock.close(phase,'rf');clock.switch(phase,'pilot')
                admit_stage(phase,'pilot')
                pilot=durable_pilots(life,v,profile=profile,budget=budget,poll=poll,report_sink=report_batch,aggregation_backend=large_domain_bootstrap_backend)
                clock.close(phase,'pilot')
                if pilot['side'] is None:raise IntegrityError('Unexpected unavailable NBB after feasibility check')
                if poll():raise SafeInterruption('Pilot boundary')
                if large_domain_resources is not None:
                    # NPI has selected the actual block side. Reassess the
                    # ensemble disk payload before creating main realizations;
                    # intentionally conservative on resume (full phase maps).
                    from .large_domain_resources import main_weight_payload
                    g=v.domains.grid
                    weights=main_weight_payload(g.rows,g.cols,v.domains.n_cal,int(pilot['side']),profile.ensemble_size,len(v.targets))
                    remaining=estimate_ensemble_storage(g.rows*g.cols,v.classes.size,profile.ensemble_size,len(v.targets),8)
                    remaining['main_weights']=weights
                    remaining['total_payload_estimate']+=weights['weight_only_payload_upper']
                    free=shutil.disk_usage(root).free
                    with (root/'Internal'/'disk_reports.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps({'phase':phase,'estimate':remaining,'reserve_bytes':disk_reserve_bytes,'free_bytes':free,'scope':'main_ensemble_and_weight_payload_after_npi'},allow_nan=False)+'\n')
                    check_disk_space(root,remaining,reserve_bytes=disk_reserve_bytes,free_bytes=free)
                clock.switch(phase,'ensemble')
                result=run_ensemble(v,rf,pilot['side'],profile=profile,lifecycle=life,should_stop=poll,budget=budget,report_sink=report_batch,aggregation_backend=large_domain_bootstrap_backend,fast_flus=large_domain_fast_flus,allocation_strategy=allocation_strategy,defer_main_weights=(large_domain_rf_workers is not None or large_domain_bootstrap_backend != "numpy" or large_domain_fast_flus))
                if not result.complete:raise SafeInterruption('Ensemble interrupted')
                clock.close(phase,'ensemble');clock.switch(phase,'export')
                ev=evaluate_ensemble(config,v,result) if phase=='validation' else None
                for year in result.years:
                    e=_export(life,v,result,year,profile,validation=ev,poll=poll);target=root/'05_Validation'/str(year) if phase=='validation' else root/'06_Future_Prediction'/str(year);_materialize(l,e,target)
                clock.close(phase,'export')
                if disk_guard is not None:disk_guard.check(force=True)
                sensitivity(v,rf=rf,reference=result)
                # Release previous phase data and mapped member arrays before
                # verifying or training the next phase. Keep only frozen params.
                del rf,result,ev,v,base,pilot
            if life.state==R.RUNNING:life.finish()
        except SafeInterruption:life.settle()
        except BaseException as exc:
            with l._transaction():
                if life.state==R.RUNNING:life._set(R.ACTION_REQUIRED if isinstance(exc,(IntegrityError,InputVerificationError)) else R.INTERRUPTED,str(exc))
            raise
        finally:clock.finish()
        from prediktor_core.reporting.summary import try_report,STATES
        report=try_report(l,root) if str(life.state) in STATES else {'status':'NOT_TERMINAL'}
        return {'state':str(life.state),'directory':str(root),'registered_task_counts':dict(l.db.execute('SELECT state,count(*) FROM tasks GROUP BY state')),'report':report}
