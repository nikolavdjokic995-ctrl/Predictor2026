"""M1.1 post-hoc standard analyses, isolated from the nominal run.

Only trusted local source artifacts are read. No primary task is registered,
no nominal CTMC fit, RF training, bootstrap or simulation is repeated.
"""
from pathlib import Path
import json
import uuid
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.execution.compatibility import producer_manifest
from prediktor_core.common.exceptions import ConfigurationError, IntegrityError
from prediktor_core.common.statuses import RunStatus as R
from prediktor_core.execution.admission import load_execution_project, is_v2
from prediktor_core.execution.plan_v2 import ANALYSES, build_plan, read_frozen_plan
from prediktor_core.execution.project_snapshot import managed_writer, managed_root, reject_archived
from prediktor_core.execution.cross_run import environment_identity
from prediktor_core.execution import TaskId, cache_key, Lifecycle, Outcome, SafeInterruption
from prediktor_core.execution.export_recovery import materialize
from prediktor_core.execution.ipc import atomic_json
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.storage import Ledger
from prediktor_core.postprocessing.workflow import restore_reference, _confirmed
from .workflow import restore_rf
from .dispatch import dispatch_phase, export_target, NAMES

PROTOCOL='m11_posthoc_v1'


class _NoEstimate:
    """No invented aggregate work estimate for auxiliary computations."""
    def switch(self,*args): pass
    def close(self,*args,**kwargs): pass


def _paths(workdir,output):
    root=Path(workdir).resolve(); target=Path(output).absolute()
    reject_archived(root);reject_archived(target)
    if (target.resolve()!=target or target==root or target in root.parents or
        (root in target.parents and root/'07_Sensitivity' not in target.parents)):
        raise IntegrityError('Unsafe sensitivity output directory')
    if managed_root(target) is not None and managed_root(target)!=managed_root(root):
        raise IntegrityError('Output belongs to another managed project')
    return root,target


def _request(config,source,phase,analyses):
    if not is_v2(config):raise ConfigurationError('Standard post-hoc sensitivity requires schema 2.0 / M1.1 reference')
    if not analyses or any(k not in ANALYSES for k in analyses) or len(set(analyses))!=len(analyses):
        raise ConfigurationError('Select one or more distinct standard analyses')
    frozen=read_frozen_plan(source)
    if frozen['methodology_version']!='1.1' or frozen['config_digest']!=config.digest:
        raise IntegrityError('Incompatible frozen M1.1 reference')
    plan=build_plan(config,requested=analyses)
    nominal=next((p for p in frozen['phases'] if p['phase']==phase),None)
    spec=next((p for p in plan['phases'] if p['phase']==phase),None)
    if nominal is None or spec is None:raise ConfigurationError('Phase not in confirmed reference workflow')
    if any(configuration_digest(plan['profile'])!=configuration_digest(p) for p in (frozen['profile'],source.manifest()['profile'])) or any(spec[k]!=nominal[k] for k in ('origin','history','targets','intervals')):
        raise IntegrityError('Frozen reference profile or phase differs')
    return spec,frozen['plan_digest']


def run_posthoc(project,workdir,output,*,phase='final',analyses=(),resume=False):
    root,target=_paths(workdir,output)
    if not (root/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Missing source ledger')
    if not resume and target.exists():raise IntegrityError('Sensitivity output already exists')
    if resume and not (target/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Missing post-hoc ledger')
    config=load_execution_project(project)
    with managed_writer(root), Ledger(root/'Internal/Database') as source:
        source.db.execute('PRAGMA query_only=ON')
        if 'rf_methodology' in source.manifest() or 'allocation_methodology' in source.manifest():raise IntegrityError('M1.2 candidate sensitivity is not admitted')
        spec,frozen_digest=_request(config,source,phase,tuple(analyses))
        v,reference,used=restore_reference(source,config,phase,allow_point_only=True)
        from prediktor_core.execution.controller import _check_completed_inputs
        _check_completed_inputs(source,config,(phase,))
        # Reference.validity uses the FLUS-valid ID axis, not nominal map presence.
        spatial=any(m.status.valid_map for m in reference.members)
        need_rf=any(a['analysis'] in ('predictor','spatial') and a['status']=='PENDING' for a in spec['analyses'])
        rf=restore_rf(source,v,reference,used=used) if spatial and need_rf else None
        bt=TaskId(source.run,phase,'base_ctmc');base=_confirmed(source,bt);base_row=source.task(bt)
        manifest={'protocol':PROTOCOL,'core_version':NUMERICAL_VERSION,'environment':environment_identity(),
                  'source_run':source.run,'source_manifest':source.manifest_digest,'source_plan':frozen_digest,
                  'source_versions':used,'phase_plan':spec,'reference_rf':reference.rf_digest,
                  'phase_input_digest':v.metadata['phase_input_digest']}
        if not resume:manifest=producer_manifest(manifest);target.mkdir(parents=True);ledger=Ledger(target/'Internal/Database',run=uuid.uuid4().hex,manifest=manifest)
        else:ledger=Ledger(target/'Internal/Database')
        with ledger as l:
            if resume:manifest=producer_manifest(manifest,l.manifest())
            if l.manifest_digest!=configuration_digest(manifest):raise IntegrityError('Post-hoc reference or request changed')
            life=Lifecycle(l)
            if not resume:life.ready()
            else:life.recover()
            def publish():
                reports={};products={}
                for ident, in l.db.execute("SELECT identity FROM tasks WHERE state='TERMINAL'"):
                    t=TaskId(**json.loads(ident));dest=export_target(target,t)
                    if dest is None:continue
                    result=_confirmed(l,t);materialize(l,result,dest)
                    for f in result.files:
                        p=dest/f['name'];products[p.relative_to(target).as_posix()]={k:f[k] for k in ('sha256','size_bytes')}
                    if t.stage=='sensitivity_batch_summary':reports[t.scenario]={'status':result.metadata['status'],'reason':result.metadata.get('reason')}
                if set(reports)!=set(analyses):raise IntegrityError('Incomplete requested analysis summaries')
                atomic_json(target/'manifest.json',{'protocol':PROTOCOL,'state':str(life.state),'source_run':source.run,'source_manifest':source.manifest_digest,'request_digest':l.manifest_digest,'analyses':reports,'products':products})
                return reports
            if life.state in (R.COMPLETED,R.COMPLETED_WITH_WARNINGS):
                return {'state':str(life.state),'directory':str(target),'analyses':publish()}
            life.resume()
            def poll():
                control=target/'control.json'
                if control.exists() and life.state==R.RUNNING:
                    action=json.loads(control.read_text())['action'];control.unlink()
                    if action=='pause':life.request_pause()
                    elif action=='stop':life.request_stop()
                    else:raise IntegrityError('Invalid control action')
                return life.should_stop()
            try:
                anchor=TaskId(l.run,phase,'source_reference')
                l.register(anchor,cache_key('source_reference',inputs=manifest,parameters={},versions={'core':NUMERICAL_VERSION}))
                life.run_task(anchor,lambda *_:Outcome('SOURCE_CONFIRMED',True,manifest,{}))
                t=TaskId(l.run,phase,'base_ctmc')
                l.register(t,base_row['cache_key'],parents=(anchor,))
                life.run_task(t,lambda *_:Outcome(base_row['outcome'],bool(base_row['valid']),base.metadata,{}))
                dispatch_phase(config,v,reference.profile,spec,lifecycle=life,root=target,clock=_NoEstimate(),poll=poll,
                               rf=rf,reference=reference if spatial else None,unavailable='No valid confirmed FLUS map')
                _check_completed_inputs(source,config,(phase,))
                if poll():raise SafeInterruption('Post-hoc finalization boundary')
                life.finish();reports=publish()
            except SafeInterruption:
                life.settle();reports={}
            except BaseException as exc:
                with l._transaction():
                    if life.state==R.RUNNING:life._set(R.ACTION_REQUIRED if isinstance(exc,IntegrityError) else R.INTERRUPTED,str(exc))
                raise
            return {'state':str(life.state),'directory':str(target),'analyses':reports}
