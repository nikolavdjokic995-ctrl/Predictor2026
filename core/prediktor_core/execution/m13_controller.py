"""M1.3-I8A opt-in serial integration, isolated from legacy run/resume.
No automatically chosen scientific settings. No untrusted model deserialization.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
import html,json,os,shutil,sys,uuid,hashlib
from functools import lru_cache
from threadpoolctl import threadpool_limits
import numpy as np
import scipy,sklearn,rasterio,optuna
from prediktor_core.common.constants import REFERENCE_PROFILE,ReferenceProfile
from prediktor_core.common.exceptions import IntegrityError,ResourceError,InputVerificationError
from prediktor_core.common.statuses import RunStatus as R
from prediktor_core.inputs.identity import canonical_json_bytes,configuration_digest
from prediktor_core.inputs.verification import verify_phase
from prediktor_core.bootstrap.blocks import from_verified
from prediktor_core.bootstrap.weighted import WeightedRunner
from prediktor_core.random_forest import conditional
from prediktor_core.random_forest.training import RFParameters
from prediktor_core.flus.contracts import hard_allowed,require_suitability
from prediktor_core.flus.gaussian_endpoint import FieldSpec
from prediktor_core.ensemble.adaptive import PrecisionPlan
from prediktor_core.ensemble.split import HorizonDomain
from prediktor_core.ctmc import fit_ctmc,phase_ctmc_report
from prediktor_core.ctmc.report import plain
from prediktor_core.rng.streams import Phase
from prediktor_core.storage.ledger import Ledger
from .lifecycle import Lifecycle,Outcome,SafeInterruption,artifact_path
from .identity import TaskId,cache_key
from .durable import array_identity,map_storage_dtype
from .split_durable import SplitRun
from .gaussian_split import GaussianSplitRun
from .adaptive_split import AdaptiveSpatialRun
from .regional_scope import RegionalPlan,RegionalScope
from .split_validation import evaluate_split
from .m13_products import publish_products

PROTOCOL='m13-integrated-core-i8b2-v1'
TERMINAL=(R.COMPLETED,R.COMPLETED_WITH_WARNINGS)

@dataclass(frozen=True)
class Plan:
    block_side:int
    rf_cap:int
    B:int
    spatial_B:int
    solver:str
    rf_parameters:RFParameters|None
    field:FieldSpec|None
    quantity_precision:PrecisionPlan|None=None
    spatial_precision:PrecisionPlan|None=None
    profile:ReferenceProfile=REFERENCE_PROFILE
    workers:int=1
    ensemble_workers:int=1
    ensemble_auto:bool=False
    memory_reserve_bytes:int=256*1024**2
    selection_seed:int=42
    order_seed:int=43
    experiment:int=0
    field_max_bytes:int=512*1024**2
    disk_reserve_bytes:int=512*1024**2
    export_products:bool=True
    bootstrap_method:str="weighted"
    coordinated_precision:bool=False
    regional:RegionalPlan|None=None
    quantity_precision_method:str="fixed_look"
    def __post_init__(self):
        if any(type(x)!=int or x<1 for x in (self.block_side,self.rf_cap,self.B,self.spatial_B,self.workers,self.ensemble_workers,self.memory_reserve_bytes,self.field_max_bytes,self.disk_reserve_bytes)) or self.spatial_B>self.B:raise IntegrityError('Invalid M1.3 sizes')
        if any(type(x)!=int or not 0<=x<2**32 for x in (self.selection_seed,self.order_seed,self.experiment)):raise IntegrityError('Invalid M1.3 identity')
        if type(self.export_products)!=bool or type(self.ensemble_auto)!=bool:raise IntegrityError('Invalid export setting')
        if self.solver not in ('reference','newton_experimental','newton_staged_v14') or (self.rf_parameters is not None and not isinstance(self.rf_parameters,RFParameters)) or (self.field is not None and not isinstance(self.field,FieldSpec)) or not isinstance(self.profile,ReferenceProfile):raise IntegrityError('Invalid method settings')
        if self.bootstrap_method not in ("weighted","nbb"):raise IntegrityError("Unknown bootstrap method")
        for p,b in ((self.quantity_precision,self.B),(self.spatial_precision,self.spatial_B)):
            if p is not None and (not isinstance(p,PrecisionPlan) or p.looks[-1]!=b):raise IntegrityError('Precision plan cap mismatch')
        if type(self.coordinated_precision)!=bool:raise IntegrityError('Invalid coordinated precision setting')
        if self.coordinated_precision and (self.quantity_precision is None or self.spatial_precision is None or self.quantity_precision.alpha!=self.spatial_precision.alpha):raise IntegrityError('Coordinated precision needs two plans with common overall alpha')
        if self.regional is not None and (not isinstance(self.regional,RegionalPlan) or not self.coordinated_precision):raise IntegrityError('Regional precision requires coordinated precision and explicit region plan')
        if self.quantity_precision_method not in ("fixed_look","betting_v20"):raise IntegrityError("Unknown quantity precision method")
        if self.quantity_precision_method=="betting_v20" and not self.coordinated_precision:raise IntegrityError("Betting precision requires coordinated endpoint scope")
    def precision_plans(self):
        if not self.coordinated_precision:return self.quantity_precision,self.spatial_precision
        return tuple(replace(p,alpha=p.alpha/(3 if self.regional is not None else 2)) for p in (self.quantity_precision,self.spatial_precision))
    def metadata(self):return plain(asdict(self))

class PollLifecycle(Lifecycle):
    def __init__(self,l,poll=None):super().__init__(l);self.poll=poll
    def should_stop(self):
        if self.state==R.RUNNING and self.poll is not None:
            signal=self.poll()
            if signal=='pause':self.request_pause()
            elif signal=='stop':self.request_stop()
            elif signal is not None:raise IntegrityError('Unknown control signal')
        return super().should_stop()

@lru_cache(maxsize=1)
def _source_identity():
    root=Path(__file__).resolve().parents[1]
    return configuration_digest({p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts})

def _versions():
    return {'protocol':PROTOCOL,'source_sha256':_source_identity(),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'rasterio':rasterio.__version__,'optuna':optuna.__version__}

def _manifest(config,v,plan,regional=None):
    result={'protocol':PROTOCOL,'config_digest':config.digest,'phase':v.phase,'phase_input_digest':v.metadata['phase_input_digest'],'settings':plan.metadata(),'versions':_versions()}
    if regional is not None:result['regional_scope']=regional.metadata
    return result

def _register(life,stage,manifest,parents=()):
    t=TaskId(life.ledger.run,manifest['phase'],stage,scenario=PROTOCOL)
    life.ledger.register(t,cache_key(stage,inputs=manifest,parameters={},versions=manifest['versions']),parents=parents);return t

def _disk_guard(root,v,plan):
    # Lower-bound artifact estimate plus temporary RF publication copies.
    # Does not claim to bound RF scratch, SQLite or all future memory.
    cells=v.domains.grid.cells;k=v.classes.size;h=len(v.targets)
    n=2*8*k*cells*h+plan.spatial_B*h*cells*map_storage_dtype(k).itemsize
    if plan.export_products:n+=cells*h*(8*k+48)+cells*k*8
    free=shutil.disk_usage(root).free
    if free<plan.disk_reserve_bytes+n:raise ResourceError('Insufficient disk for conservative raw-array estimate and reserve')
    return {'raw_array_estimate_bytes':n,'reserve_bytes':plan.disk_reserve_bytes,'free_at_check_bytes':free}

def prepare(life,config,v,plan,manifest):
    l=life.ledger;inp=_register(life,'m13_verified',manifest)
    life.run_task(inp,lambda cp,pub,stop:Outcome('INPUTS_VERIFIED',True,plain(v.manifest()),{}))
    table=from_verified(v,plan.block_side);m=v.domains.simulation_mask;k=v.classes.size
    allowed=hard_allowed(v.initial_lulc,m,k,v.no_change,v.destination_masks,v.transition_allowed)
    # Include restriction source and actual compiled support in the durable RF binding.
    rf=_register(life,'m13_conditional_rf',manifest,(inp,))
    with TemporaryDirectory(dir=l.root,prefix='m13-rf-') as tmp:
        def work(cp,pub,stop):
            if cp is not None:raise IntegrityError('Unexpected RF partial checkpoint')
            def boundary():
                if stop():raise SafeInterruption('RF paused at a safe boundary')
            # TPE trial journal is internal, not a portable model pickle.
            model,rep=conditional.fit_phase(v,config,cap=plan.rf_cap,parameters=plan.rf_parameters,profile=plan.profile,workers=plan.workers,journal=l.root/'m13-tpe.json',boundary=boundary)
            src={};pred={}
            for y in v.targets:
                boundary();p,md=conditional.predict_phase(model,v,config,y,boundary=boundary);require_suitability(p,m,k)
                path=Path(tmp)/f'S_{y}.npy';np.save(path,p,allow_pickle=False);src[path.name]=path;pred[str(y)]={'identity':array_identity(p),'diagnostics':md}
            boundary()
            return Outcome('RF_SUITABILITY_CONFIRMED',True,plain({'training':rep,'predictions':pred,'hard_allowed':array_identity(allowed),'phase_input_digest':v.metadata['phase_input_digest']}),src)
        rv=life.run_task(rf,work)
    if rv.metadata['phase_input_digest']!=v.metadata['phase_input_digest'] or canonical_json_bytes(rv.metadata['hard_allowed'])!=canonical_json_bytes(array_identity(allowed)):raise IntegrityError('RF provenance mismatch')
    domains={}
    for y in v.targets:
        p=np.load(artifact_path(l,rv,f'S_{y}.npy'),allow_pickle=False)
        if canonical_json_bytes(array_identity(p))!=canonical_json_bytes(rv.metadata['predictions'][str(y)]['identity']):raise IntegrityError('RF suitability identity mismatch')
        domains[y]=HorizonDomain(v.initial_lulc,m,allowed,p,v.classes)
    base=_register(life,'m13_base_ctmc',manifest,(inp,))
    def base_work(cp,pub,stop):
        fit=fit_ctmc(table.counts.sum(0,dtype=np.int64),table.durations,plan.profile,solver=plan.solver)
        if stop():raise SafeInterruption('Base CTMC interrupted')
        from prediktor_core.ctmc.projection_diagnostics import projection_support_report
        rep=phase_ctmc_report(v,plan.profile,fit=fit)
        rep['projection_support']=projection_support_report(table.counts.sum(0,dtype=np.int64),fit,np.bincount(v.initial_lulc[m],minlength=k),v.classes.codes)
        return Outcome('BASE_CTMC_RECORDED',fit.valid,plain(rep),{})
    bv=life.run_task(base,base_work)
    runner=WeightedRunner(table,np.bincount(v.initial_lulc[m],minlength=k),Phase[v.phase.upper()],profile=plan.profile,solver=plan.solver,bootstrap_method=plan.bootstrap_method)
    cls=SplitRun if plan.field is None else GaussianSplitRun
    extra={} if plan.field is None else {'field':plan.field,'max_bytes':plan.field_max_bytes}
    split=cls(life,runner,domains,v.origin,plan.B,plan.spatial_B,experiment=plan.experiment,selection_seed=plan.selection_seed,quantity_plan=plan.precision_plans()[0],quantity_transitions=plan.coordinated_precision,quantity_precision_method=plan.quantity_precision_method,prepare_parents=(inp,rf,base),**extra)
    return split,rv,bv

def _atomic(path,content):
    path=Path(path);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('wb') as f:f.write(content);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()

def _publish(root,report):
    body=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    target=root/'M13_report.json'
    # First evaluation is immutable; a changed holdout requires a separate run.
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=report:raise IntegrityError('Published report differs; preserve original run')
    if not target.exists():_atomic(target,body.encode('utf-8'))
    r=report;esc=lambda x:html.escape(str(x));val=r.get('validation') or {};metrics=''.join(f'<tr><th>{esc(k)}</th><td>{esc(val.get(k,"N/A"))}</td></tr>' for k in ('Brier','Brier_change','categorical_vs','change_joint_brier','delta_Brier_persistence'))
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>Predictor2026 M1.3 research run</title><style>body{{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:1rem;color:#18334b}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.5rem;border:1px solid #ccd8df;text-align:left}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f6;padding:1rem}}</style><h1>Predictor2026 M1.3 — research run</h1><p>{esc(r['state'])} · {esc(r['phase'])}</p><p>Experimental methodology. Empirical intervals are not predictive guarantees.</p><p>Quantity draws: {r['quantity_count']} · spatial members: {len(r['spatial_ids'])}</p><h2>Validation</h2><table>{metrics}</table><details><summary>Complete numerical evidence</summary><pre>{esc(body)}</pre></details></html>'''
    _atomic(root/'M13_report.html',page.encode('utf-8'))

def run_phase(config,phase,root,plan,*,poll=None):
    """New or resumed phase. Existing legacy ledgers are rejected by manifest.
    Explicitly experimental, bounded spawn opt-in, no automatic phase-to-phase selection.
    """
    if not isinstance(plan,Plan):raise IntegrityError('Explicit M1.3 plan required')
    d=config.to_dict()
    if d['schema_version']=='2.0' and (d['sensitivity'] or d['workflow'] not in ('all',phase)):raise InputVerificationError('M1.3 I8A does not implement requested workflow/sensitivity')
    v=verify_phase(config,phase,strict_holdout=True);regional=None if plan.regional is None else RegionalScope(plan.regional,config,v);manifest=_manifest(config,v,plan,regional);root=Path(root).resolve()
    if root.exists() and not (root/'ledger.sqlite3').is_file():raise IntegrityError('Output directory already exists without ledger')
    if not root.exists():root.parent.mkdir(parents=True,exist_ok=True);_disk_guard(root.parent,v,plan)
    with (Ledger(root) if root.exists() else Ledger(root,run=uuid.uuid4().hex,manifest=manifest)) as l:
        if l.manifest()!=manifest:raise IntegrityError('Frozen M1.3 plan/input/environment differs')
        life=PollLifecycle(l,poll)
        if life.state==R.CREATED:life.ready()
        if life.state not in TERMINAL:
            life.recover();life._resume_recovered()
        else:
            life.recover()
            if life.state not in TERMINAL:raise IntegrityError('Terminal ledger has inconsistent tasks')
        batch=None
        try:
            split,rf,base=prepare(life,config,v,plan,manifest)
            if plan.ensemble_workers>1:
                from .m13_parallel import BatchExecutor
                batch=BatchExecutor(split,plan.ensemble_workers,plan.memory_reserve_bytes,plan.disk_reserve_bytes,auto=plan.ensemble_auto)
            with threadpool_limits(limits=1):
                q=split.run_quantities(None if batch is None else batch.quantities)
            if batch is not None:batch.close()
            sel=split.freeze_selection();adaptive=None;decision=None
            if plan.spatial_precision is not None:
                adaptive=AdaptiveSpatialRun(split,plan.precision_plans()[1],plan.order_seed,regional=regional)
                while True:
                    with threadpool_limits(limits=1):
                        decision=adaptive.advance(None if batch is None else batch.spatial)
                    if decision.metadata['status']!='CONTINUE':break
                ids=decision.metadata['ids']
                if batch is not None:batch.close()
                products=publish_products(split,v,ids,decision=decision) if plan.export_products else {}
                if life.state not in TERMINAL:
                    if life.should_stop():raise SafeInterruption('Interrupted before finalization')
                    adaptive.finish()
            else:
                ids=sel.metadata['selected']
                with threadpool_limits(limits=1):
                    (split.spatial_batch if batch is None else batch.spatial)([(b,y) for b in ids for y in split.years])
                if batch is not None:batch.close()
                products=publish_products(split,v,ids) if plan.export_products else {}
                if life.state not in TERMINAL:
                    if life.should_stop():raise SafeInterruption('Interrupted before finalization')
                    split.finish()
            validation=evaluate_split(config,v,split,adaptive) if phase=='validation' else None
            report=plain({'protocol':PROTOCOL,'state':str(life.state),'phase':phase,'manifest':manifest,'class_codes':v.classes.codes,'origin':v.origin,'targets':v.targets,'n_cal':v.domains.n_cal,'n_sim':v.domains.n_sim,'input_warnings':v.metadata['warnings'],'rf':rf.metadata,'base_ctmc':base.metadata,'quantity_count':len(split.ids),'quantity_cap':plan.B,'quantity_stop':None if q is None else q.metadata,'quantity_summary':split.report(),'selection':sel.metadata,'spatial_ids':ids,'products':products,'spatial_stop':None if decision is None else decision.metadata,'validation':validation,'limitations':[f'Bootstrap {plan.bootstrap_method}; block side not automatically calibrated; empirical quantiles not guaranteed confidence intervals','Conditional RF is a ranking, not a calibrated future probability','Spatial maps conditional on common feasible quantities','Separate numerical precision budgets; no predictive coverage claim']})
            from prediktor_core.ctmc.projection_diagnostics import summarize_projection_support
            report['projection_support']=summarize_projection_support(split.records(),split.ids,eligible=sel.metadata['eligible'],selected=ids)
            report['limitations'].append('Reachability witnesses are candidate-specific; no automatic removal of affected draws; no proof of identifiability in the absence of a witness')
            if plan.coordinated_precision:
                from .precision_report import coordinated_report
                report['coordinated_precision']=coordinated_report(q.metadata,decision.metadata,plan,split.quantity_columns())
            _publish(root,report);return report
        except ResourceError as exc:
            if life.state==R.RUNNING:
                with l._transaction():life._set(R.INTERRUPTED,str(exc))
            raise
        except SafeInterruption:
            life.settle();return {'protocol':PROTOCOL,'state':str(life.state),'phase':phase,'report':None}
        finally:
            if batch is not None:batch.close()


def rolling_configs(config):
    """Growing history, with strict target availability. Never train on a fold's target.
    Retain the source path base and managed bundle identities. Earlier folds may
    be inadmissible (e.g. explicit restrictions on an as-yet unseen class).
    """
    from prediktor_core.validation.spatial import rolling_origins
    from prediktor_core.config.project import ProjectConfig,_semantic_checks
    from prediktor_core.config.project_v2 import build_project_v2
    source=config.to_dict()
    if source['schema_version']=='2.0' and (source['sensitivity'] or source['workflow']=='final'):
        raise InputVerificationError('Rolling validation not admitted by project')
    for fold in rolling_origins(config.historical_years):
        d=config.to_dict();target=fold['target'];origin=fold['origin'];d['historical_lulc']=[r for r in d['historical_lulc'] if r['year']<=target]
        for p in d['predictors']:
            if p['temporal']=='static':continue
            p['observations']=[r for r in p['observations'] if r['year']<=origin and r.get('available_year',r['year'])<=origin]
            if not p['observations']:raise InputVerificationError('No available observations for rolling fold: '+p['id'])
            if 'historical_links' in p:p['historical_links']=[r for r in p['historical_links'] if r['lulc_year']<=origin]
            if 'future_projections' in p:p['future_projections']=[r for r in p['future_projections'] if r['target_year']==target]
        if d['schema_version']=='2.0':
            d['workflow']='validation';fold_config=build_project_v2(config.path,d)
        else:
            _semantic_checks(d);fold_config=ProjectConfig(config.path,canonical_json_bytes(d))
        yield fold,fold_config


def run_rolling(config,root,plan,*,poll=None):
    """Each origin has its own durable ledger. No tuning across holdout results."""
    root=Path(root).resolve();folds=list(rolling_configs(config));root.mkdir(parents=True,exist_ok=True)
    spec={'protocol':PROTOCOL,'scope':'rolling origin evaluation; no across-fold tuning','source_config':config.digest,'plan':plan.metadata(),'versions':_versions(),'folds':[dict(f,config_digest=c.digest) for f,c in folds]}
    p=root/'rolling_plan.json'
    if p.exists() and json.loads(p.read_text())!=spec:raise IntegrityError('Frozen rolling plan differs')
    if not p.exists():_atomic(p,canonical_json_bytes(spec))
    results=[]
    for f,c in folds:
        name=f"Validation_{f['origin']}_{f['target']}";r=run_phase(c,'validation',root/name,plan,poll=poll)
        if r['state'] not in ('COMPLETED','COMPLETED_WITH_WARNINGS'):
            return {'status':r['state'],'completed_folds':results,'pending_fold':f}
        val=r['validation'];results.append(dict(f,state=r['state'],directory=name,B=val.get('B',0),Brier=val.get('Brier'),persistence_Brier=val.get('persistence',{}).get('Brier'),categorical_vs=val.get('categorical_vs')))
    report={'status':'COMPLETED_WITH_WARNINGS' if any(f['state']=='COMPLETED_WITH_WARNINGS' for f in results) else 'COMPLETED','folds':results,'scope':spec['scope']}
    p=root/'rolling_summary.json'
    if p.exists() and json.loads(p.read_text())!=report:raise IntegrityError('Published rolling summary differs')
    if not p.exists():_atomic(p,canonical_json_bytes(report))
    return report
