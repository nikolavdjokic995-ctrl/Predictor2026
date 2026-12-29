"""Local detached execution, no QGIS/Qt dependency, no shell or network service.

A small sibling spool exists before the new run directory is created. SQLite
remains the authority for scientific state. A process ticket is technical only.
"""
from pathlib import Path
import json, os, re, subprocess, sys, time, uuid  # nosec
import psutil
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.storage.ledger import writer_lock


def _spool(workdir):
    r=Path(workdir).resolve()
    return r.parent/('.'+r.name+'.prediktor-ipc')


def atomic_json(path,data):
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    # Retain the old complete snapshot until replacement succeeds. On Windows
    # transient sharing/access violations can occur even with share-delete readers.
    # Bounded retry only for the known Windows error codes; no in-place fallback.
    try:
        with tmp.open('x',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
        for delay in (0.02, 0.05, 0.10, 0.20, None):
            try:
                os.replace(tmp,path)
                break
            except OSError as exc:
                if delay is None or getattr(exc,'winerror',None) not in (5,32,33):raise
                time.sleep(delay)
    finally:
        # Best effort cleanup must not mask a publication error.
        try:tmp.unlink(missing_ok=True)
        except OSError:pass


def _read(path):
    from .snapshot_io import read_snapshot
    try:return json.loads(read_snapshot(path))
    except FileNotFoundError:return None


def _alive(identity):
    if not identity:return False
    try:
        p=psutil.Process(identity['pid'])
        return abs(p.create_time()-identity['created'])<.01 and p.status()!=psutil.STATUS_ZOMBIE and p.is_running()
    except (psutil.Error,KeyError,TypeError,ValueError):return False


def ticket_status(workdir):
    from .archive_marker import ARCHIVE
    if (Path(workdir)/ARCHIVE).exists():return {'process_state':'ARCHIVED'}
    s=_spool(workdir);latest=_read(s/'latest.json')
    if latest is None:return {'process_state':'NOT_LAUNCHED'}
    job=latest['job']
    if not isinstance(job,str) or not re.fullmatch('[0-9a-f]{32}',job):raise IntegrityError('Invalid IPC ticket')
    d=s/job;request=_read(d/'request.json');identity=_read(d/'process.json');exit_record=_read(d/'exit.json')
    if request is None:raise IntegrityError('Missing IPC request')
    supervisor=_read(d/'supervisor.json')
    launcher=_read(d/'launcher.json')
    active=_alive(identity) or _alive(supervisor) or _alive(_read(d/'worker_launcher.json'))
    if exit_record is not None:state='EXITED'
    elif active:state='ACTIVE'
    elif identity is None and supervisor is None and (_alive(launcher) or time.time()-request['created']<30):state='STARTING'
    else:state='PROCESS_LOST'
    out={'process_state':state,'job':job,'pid':None if identity is None else identity['pid'],'exit_code':None if exit_record is None else exit_record['code'],'log':str(d/'output.log')}
    if request.get('supervised'):
        out['supervisor_pid']=None if supervisor is None else supervisor['pid']
        out['diagnostics']=_read(d/'diagnostics.json')
        out['exit_source']=None if exit_record is None else exit_record.get('source')
    return out


def analysis_jobs(workdir):
    """Discover persisted auxiliary requests; never infer scientific success from exit alone."""
    root=Path(workdir).resolve();requests=root/'Analysis_requests'
    if not requests.is_dir():return []
    if requests.resolve()!=requests:raise IntegrityError('Unsafe analysis request directory')
    out=[]
    for d in sorted(requests.iterdir()):
        if not re.fullmatch(r'(Analysis|Sensitivity|Scenario)_[0-9a-f]{12}',d.name) or not d.is_dir() or d.resolve()!=d:continue
        req=d/'request.json'
        if not req.is_file() or req.resolve()!=req:continue
        prefix=d.name.split('_')[0];operation={'Analysis':'postprocess','Sensitivity':'sensitivity-batch','Scenario':'sensitivity'}[prefix]
        target=root/('08_Postprocessing' if prefix=='Analysis' else '07_Sensitivity')/d.name
        if target.resolve()!=target:raise IntegrityError('Linked analysis output')
        t=ticket_status(target);manifest=target/'manifest.json';state=None;outcomes=None
        if prefix!='Analysis' and (target/'Internal/Database/ledger.sqlite3').is_file():
            import sqlite3
            try:
                with sqlite3.connect((target/'Internal/Database/ledger.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
                    row=db.execute('SELECT state FROM lifecycle').fetchone();state=None if row is None else row[0]
                    outcomes=[{'analysis':json.loads(ident)['scenario'],'outcome':result} for ident,result in db.execute("SELECT identity,outcome FROM tasks WHERE state='TERMINAL' AND json_extract(identity,'$.stage')='sensitivity_batch_summary'")]
            except sqlite3.Error:pass # ledger initialization may still be running
        saved=t['process_state']=='EXITED' and t.get('exit_code')==0 and (
            (prefix=='Analysis' and manifest.is_file() and manifest.resolve()==manifest) or
            (prefix=='Sensitivity' and state in ('COMPLETED','COMPLETED_WITH_WARNINGS') and manifest.is_file() and manifest.resolve()==manifest) or
            (prefix=='Scenario' and state in ('COMPLETED','COMPLETED_WITH_WARNINGS') and manifest.is_file() and manifest.resolve()==manifest))
        out.append({'name':d.name,'output':str(target),'operation':operation,'state':state,'outcomes':outcomes,'saved':saved,**t})
    return out


def ipc_status(workdir):
    from .status_reader import read_status,LedgerInitializing
    root=Path(workdir).resolve();out=ticket_status(root)
    if (root/'Internal/Database/ledger.sqlite3').is_file():
        try:out['run']=read_status(root)
        except LedgerInitializing:
            # A detached process can be observed between SQLite file creation
            # and lifecycle initialization. Only a live startup may expose a
            # missing run snapshot. Do not suppress corruption after exit.
            if out['process_state'] not in ('STARTING','ACTIVE'):raise
            latest=ticket_status(root)
            if latest['process_state'] not in ('STARTING','ACTIVE'):
                out=latest;out['run']=read_status(root)
            else:
                latest['run']=None;return latest
        if out['process_state']!='ARCHIVED':out['additional_jobs']=analysis_jobs(root)
        out['requires_recovery']=(out['process_state']=='PROCESS_LOST' or (out['process_state']=='EXITED' and out.get('exit_code')!=0)) and out['run']['state'] in ('READY','RECOVERING','RUNNING','PAUSING','STOPPING')
    else:out['run']=None
    return out


def launch(project,workdir,*,resume=False,workflow=None,reuse_from=None,auto_workers=False,experimental_r10a9=False,large_domain_node_percent=None,large_domain_numba=False,parallel_worker_mib=None,max_workers=None,disk_reserve_mib=None,rf_group_memory_mib=None,auto_rf_group=False,grouped_sensitivity=False,staged_disk=False,rf_strategy="reference",allocation_strategy="reference",ctmc_solver="reference"):
    root=Path(workdir).resolve();project=Path(project).resolve()
    from .project_snapshot import reject_archived
    reject_archived(root)
    if reuse_from is not None:reject_archived(reuse_from)
    if not project.is_file():raise IntegrityError('Project JSON not found')
    from .admission import load_execution_project, admit_run
    config=load_execution_project(project)
    workflow,phases,plan=admit_run(config,workflow)
    from .admission import admit_rf_strategy, admit_public_strategies
    admit_public_strategies(rf_strategy,allocation_strategy,worker_mode=bool(auto_workers or experimental_r10a9 or large_domain_node_percent is not None or parallel_worker_mib is not None),staged_disk=staged_disk,grouped_sensitivity=grouped_sensitivity,disk_reserve_mib=disk_reserve_mib)
    admit_rf_strategy(rf_strategy,phases,plan,reuse=reuse_from is not None,folds=config.reference_profile.rf_folds)
    from .ctmc_policy import admit_ctmc_solver
    admit_ctmc_solver(ctmc_solver,rf_strategy,reuse=reuse_from is not None,sensitivity=grouped_sensitivity)
    if resume:
        from .rf_resume import check_resume_strategy
        check_resume_strategy(root,rf_strategy,allocation_strategy,ctmc_solver)
    if sum((bool(auto_workers),bool(experimental_r10a9),large_domain_node_percent is not None,parallel_worker_mib is not None))>1:raise IntegrityError('Conflicting worker modes')
    if max_workers is not None and not (auto_workers or experimental_r10a9 or large_domain_node_percent is not None or parallel_worker_mib is not None):raise IntegrityError('Worker cap requires a parallel mode')
    for name,n in [('parallel_worker_mib',parallel_worker_mib),('max_workers',max_workers),('disk_reserve_mib',disk_reserve_mib)]:
        if n is not None and (type(n) is not int or n<(0 if name=='disk_reserve_mib' else 1)):raise IntegrityError('Invalid '+name)
    if large_domain_node_percent is not None and (type(large_domain_node_percent) is not int or not 1<=large_domain_node_percent<=100):raise IntegrityError('Invalid large-domain node occupancy scenario')
    if rf_group_memory_mib is not None and (type(rf_group_memory_mib) is not int or rf_group_memory_mib<1 or large_domain_node_percent is None):raise IntegrityError('RF group memory requires large-domain mode and positive MiB')
    if type(auto_rf_group) is not bool or (auto_rf_group and (large_domain_node_percent is None or rf_group_memory_mib is not None)):raise IntegrityError('Automatic RF groups require large-domain mode without an explicit group budget')
    if type(grouped_sensitivity) is not bool or (grouped_sensitivity and (large_domain_node_percent is None or large_domain_numba or not (auto_rf_group or rf_group_memory_mib is not None))):raise IntegrityError('Grouped sensitivity requires grouped RF and NumPy bootstrap')
    if type(large_domain_numba) is not bool or (large_domain_numba and large_domain_node_percent is None):raise IntegrityError('Compiled bootstrap requires large-domain mode')
    if resume and not (root/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Resume requires an existing run ledger')
    if not resume and root.exists():raise IntegrityError('Run directory already exists')
    args=['resume' if resume else 'run',str(project),'--workdir',str(root),'--workflow',workflow]
    if rf_strategy!='reference':args+=['--rf-strategy',rf_strategy]
    if allocation_strategy!='reference':args+=['--allocation-strategy',allocation_strategy]
    if ctmc_solver!='reference':args+=['--ctmc-solver',ctmc_solver]
    if reuse_from is not None:args+=['--reuse-from',str(Path(reuse_from).resolve())]
    if auto_workers:args+=['--auto-workers']
    if experimental_r10a9:args+=['--experimental-r10a9']
    if large_domain_node_percent is not None:args+=['--large-domain-node-percent',str(large_domain_node_percent)]
    if large_domain_numba:args+=['--large-domain-numba']
    if type(staged_disk) is not bool or (staged_disk and (large_domain_node_percent is None or not (auto_rf_group or rf_group_memory_mib is not None))):raise IntegrityError('Staged disk admission requires grouped large-domain RF')
    if staged_disk:args+=['--staged-disk']
    if auto_rf_group:args+=['--auto-rf-group']
    if grouped_sensitivity:args+=['--grouped-sensitivity']
    if rf_group_memory_mib is not None:args+=['--rf-group-memory-mib',str(rf_group_memory_mib)]
    for flag,n in [('--parallel-worker-mib',parallel_worker_mib),('--max-workers',max_workers),('--disk-reserve-mib',disk_reserve_mib)]:
        if n is not None:args.extend([flag,str(n)])
    return _managed_spawn(root,args)


def launch_auxiliary(project,workdir,output,*,operation,scenario=None,resume=False,phase='final',years=None,groups=None,zones=None,zone_band=1,kinds=None,zone_codes=None,zone_systems=None,archive_zone_inputs=False,analyses=None):
    root=Path(output).resolve();source=Path(workdir).resolve();project=Path(project).resolve()
    from .project_snapshot import reject_archived
    reject_archived(source);reject_archived(root)
    if not project.is_file() or not (source/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Project or source ledger not found')
    if root==source or root in source.parents or (source in root.parents and source/('07_Sensitivity' if operation in ('sensitivity','sensitivity-batch') else '08_Postprocessing') not in root.parents):raise IntegrityError('Invalid auxiliary output location')
    if operation=='sensitivity-batch':
        if not analyses or len(set(analyses))!=len(analyses) or any(k not in ('predictor','temporal','spatial') for k in analyses) or scenario is not None or archive_zone_inputs:
            raise IntegrityError('Invalid standard sensitivity selection')
        args=['sensitivity-batch',str(project),'--workdir',str(source),'--output',str(root),'--phase',phase]
        for kind in analyses:args.extend(['--analysis',kind])
        if resume:args.append('--resume')
    elif operation=='sensitivity':
        if archive_zone_inputs:raise IntegrityError('Zone input archiving applies only to postprocessing')
        if scenario is None or not Path(scenario).is_file():raise IntegrityError('Scenario JSON required')
        args=['sensitivity',str(project),'--workdir',str(source),'--scenario',str(Path(scenario).resolve()),'--output',str(root)]
        if resume:args.append('--resume')
    elif operation=='postprocess':
        if resume:raise IntegrityError('Postprocessing does not support resume')
        args=['postprocess',str(project),'--workdir',str(source),'--output',str(root),'--phase',phase,'--zone-band',str(zone_band)]
        if archive_zone_inputs:args.append('--archive-zone-inputs')
        for flag,value in [('--groups',groups),('--zones',zones),('--zone-systems',zone_systems)]:
            if value is not None:args.extend([flag,str(Path(value).resolve())])
        for flag,values in [('--year',years),('--kind',kinds),('--zone-code',zone_codes)]:
            for value in values or ():args.extend([flag,str(value)])
    else:raise IntegrityError('Unknown auxiliary operation')
    if resume and not (root/'Internal/Database/ledger.sqlite3').is_file():raise IntegrityError('Resume requires existing scenario ledger')
    if not resume and root.exists():raise IntegrityError('Output directory already exists')
    return _managed_spawn(root,args)


def _managed_spawn(root,args):
    from .project_snapshot import managed_root
    project=managed_root(root)
    if project is None:return _spawn(root,args)
    with writer_lock(project/'.project.lock'):return _spawn(root,args)


def _spawn(root,args):
    s=_spool(root);s.mkdir(parents=True,exist_ok=True)
    if s.resolve()!=s:raise IntegrityError('Symlink IPC directory')
    with writer_lock(s/'launch.lock'):
        if ticket_status(root)['process_state'] in ('ACTIVE','STARTING'):raise IntegrityError('Detached execution already active')
        job=uuid.uuid4().hex;d=s/job;d.mkdir()
        atomic_json(d/'request.json',{'argv':args,'created':time.time(),'supervised':True});atomic_json(s/'latest.json',{'job':job})
        from .process_launch import background_options
        kw=background_options(detached=True)
        try:
            with (d/'output.log').open('ab',buffering=0) as log:
                proc=subprocess.Popen([sys.executable,'-m','prediktor_core.execution.supervisor',str(d)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,close_fds=True,**kw)  # nosec
        except BaseException:
            atomic_json(d/'exit.json',{'code':-1});raise
        try:
            atomic_json(d/'launcher.json',{'pid':proc.pid,'created':psutil.Process(proc.pid).create_time()})
        except psutil.Error:pass # process may already have exited
        return {'process_state':'STARTING','job':job,'pid':proc.pid,'log':str(d/'output.log')}
