"""R7B: verified independent copy of an owned project, including historical runs.

Historical ledgers retain their scientific identities. A relocated run is archival,
unless a new managed-bundle manifest proves location-independent identity.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from pathlib import Path
import json, os, re, shutil, tempfile, uuid
from prediktor_core.common.exceptions import IntegrityError, ResourceError, ConfigurationError
from prediktor_core.inputs.identity import file_identity, configuration_digest
from prediktor_core.storage.ledger import Ledger, writer_lock
from prediktor_core.execution.ipc import atomic_json, ticket_status
from prediktor_core.inputs.project_import import descriptors, _inventory

from .archive_marker import ARCHIVE
RUN = re.compile(r'Run_\d{4,}')


def reject_archived(root):
    p=Path(root).resolve()
    if any((q/ARCHIVE).exists() for q in (p,*p.parents)):
        raise IntegrityError('Relocated historical run is read-only; verify the copied project and create a new run')


def managed_root(workdir):
    p=Path(workdir).resolve()
    for q in (p,*p.parents):
        if RUN.fullmatch(q.name) and q.parent.name=='Results' and (q.parent.parent/'project.json').is_file():
            return q.parent.parent
    return None


@contextmanager
def managed_writer(workdir):
    """Serialize cooperating managed numerical writers against project snapshots."""
    root=managed_root(workdir)
    if root is None:yield
    else:
        with writer_lock(root/'.snapshot.lock'):yield


def _files(root):
    out={}
    for directory, dirs, names in os.walk(root,followlinks=False):
        d=Path(directory)
        for n in dirs+names:
            p=d/n
            if p.is_symlink() or p.resolve()!=p:raise IntegrityError('Linked project entry: '+str(p))
        for n in names:
            p=d/n;rel=p.relative_to(root).as_posix()
            if n in ('.project.lock','.snapshot.lock','writer.lock','launch.lock') or n in ('ledger.sqlite3-shm','ledger.sqlite3-wal'):continue
            if not p.is_file():raise IntegrityError('Non-regular project entry: '+str(p))
            out[rel]=asdict(file_identity(p))
    if len(set(k.casefold() for k in out))!=len(out):raise IntegrityError('Project filenames collide on a case-insensitive filesystem')
    return out


def _run_roots(root):
    base=root/'Results'
    if not base.exists():return []
    if base.resolve()!=base:raise IntegrityError('Linked Results directory')
    return sorted(p for p in base.iterdir() if RUN.fullmatch(p.name) and p.is_dir() and not p.is_symlink())


def _portable_document(root,raw,dest):
    """Require imported inputs; never keep live links to the source project."""
    d=json.loads(json.dumps(raw))
    for category,r in descriptors(d):
        p=Path(r['path']);p=(p if p.is_absolute() else root/p).resolve()
        if not p.is_relative_to(root/'Input_data'):raise IntegrityError('Import inputs with Verify before Save As: '+str(p))
        inv=_inventory(p);key=configuration_digest({'primary':p.name,'files':inv})
        if p.parent.name!=key or p.parent.parent!=root/'Input_data'/category:raise IntegrityError('Managed raster bundle identity differs: '+str(p))
        r['path']=p.relative_to(root).as_posix()
    d['project']['name']=dest.name;d['project']['output_directory']='Results'
    return d



def _portable_auxiliary(root, rel, ledger, source, config):
    """Admit only location-independent, fully identified sensitivity requests.

    Snapshot caller holds all writer locks and has already audited both ledgers.
    Resume still independently reconstructs and checks the complete request.
    Unknown/path-bound auxiliary formats deliberately stay historical.
    """
    from .compatibility import compatible_producer
    from .cross_run import environment_identity
    from .identity import TaskId
    from .plan_v2 import read_frozen_plan
    from prediktor_core.sensitivity.posthoc import PROTOCOL, _request
    from prediktor_core.sensitivity.workflow import load_scenario
    p=Path(rel);target=root/p;name=p.name
    if (target/ARCHIVE).exists() or not re.fullmatch(r'(Sensitivity|Scenario)_[0-9a-f]{12}',name):return False
    request=target.parent.parent/'Analysis_requests'/name/'request.json'
    if not request.is_file() or request.resolve()!=request:return False
    m=ledger.manifest()
    if not compatible_producer(m) or m.get('environment')!=environment_identity() or m.get('source_run')!=source.run or m.get('source_manifest')!=source.manifest_digest:return False
    state=source.db.execute('SELECT state FROM lifecycle').fetchone()
    if not state or state[0] not in ('COMPLETED','COMPLETED_WITH_WARNINGS'):return False
    if not isinstance(m.get('source_versions'),list) or not m['source_versions']:return False
    for item in m['source_versions']:
        t=TaskId(**item['task'])
        if t.run!=source.run:return False
        row=source.db.execute("SELECT result FROM tasks WHERE key=? AND state='TERMINAL'",(t.key,)).fetchone()
        if row is None or row[0]!=item['version'] or source.version_metadata(row[0]).digest!=item['digest']:return False
    if name.startswith('Sensitivity_'):
        if m.get('protocol')!=PROTOCOL:return False
        d=json.loads(request.read_text(encoding='utf-8'))
        spec,digest=_request(config,source,d['phase'],tuple(d['analyses']))
        return spec==m.get('phase_plan') and digest==m.get('source_plan')
    if read_frozen_plan(source)['methodology_version']!='1.1':return False
    original=load_scenario(request);effective=m.get('scenario',{})
    if original.get('kind')!='future' or effective.get('kind')!='future' or effective.get('phase','final')!='final' or original.get('zone') is not None or effective.get('zone') is not None:return False
    archive=target/'scenario_inputs.json'
    if not archive.is_file() or archive.resolve()!=archive:return False
    saved=json.loads(archive.read_text(encoding='utf-8'))
    if saved!={'request':original,'effective':effective}:return False
    inputs=m.get('inputs',{})
    if inputs.get('zone') is not None:return False
    rows=effective['replacements'];oldrows=original['replacements'];rasters=inputs.get('replacements',[])
    if not rows or len(rows)!=len(oldrows) or len(rows)!=len(rasters):return False
    if {k:v for k,v in original.items() if k!='replacements'}!={k:v for k,v in effective.items() if k!='replacements'}:return False
    for old,row,meta in zip(oldrows,rows,rasters):
        if {k:v for k,v in old.items() if k!='path'}!={k:v for k,v in row.items() if k!='path'}:return False
        path=config.resolve_path(row['path']);relative=path.relative_to(root).as_posix() if path.is_relative_to(root) else ''
        if path.resolve()!=path or path.parent.parent!=root/'Input_data'/'Scenario_predictors' or row['path']!='../'+relative or relative!=meta.get('path'):return False
        inv=_inventory(path)
        if path.parent.name!=configuration_digest({'primary':path.name,'files':inv}):raise IntegrityError('Managed scenario bundle changed: '+relative)
        files=[{'path':(path.parent/k).relative_to(root).as_posix(),**v} for k,v in inv.items()]
        if sorted(files,key=lambda x:x['path'])!=sorted(meta.get('files',[]),key=lambda x:x['path']):raise IntegrityError('Scenario input identity changed: '+relative)
        if meta.get('band')!=row.get('band',1):return False
    return True


def save_project_as(project,destination,expected_digest=None):
    project=Path(project).resolve();root=project.parent;dest=Path(destination).absolute()
    if project.name!='project.json' or not project.is_file():raise IntegrityError('Expected project-owned project.json')
    if dest.exists() or dest.is_symlink() or not dest.parent.is_dir() or dest.parent.resolve()!=dest.parent or dest.resolve()!=dest or root==dest or root in dest.parents or dest in root.parents:
        raise IntegrityError('Choose a new folder outside the source project')
    if not dest.name.strip() or dest.name.endswith((' ','.')) or re.search(r'[<>:"/\\|?*\x00-\x1f]',dest.name) or dest.name.split('.')[0].upper() in ('CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))):raise IntegrityError('Invalid destination project name')
    stage=None
    try:
        with ExitStack() as locks:
            locks.enter_context(writer_lock(root/'.project.lock'));locks.enter_context(writer_lock(root/'.snapshot.lock'))
            raw=json.loads(project.read_text(encoding='utf-8-sig'));original_digest=configuration_digest(raw)
            if expected_digest is not None and original_digest!=expected_digest:raise IntegrityError('Project changed before Save As')
            copied=_portable_document(root,raw,dest)
            # Check all IPC spools, not just the selected run. Hold their launch locks.
            for spool in sorted(root.rglob('.*.prediktor-ipc')):
                if not spool.is_dir() or spool.resolve()!=spool:raise IntegrityError('Unsafe IPC directory')
                locks.enter_context(writer_lock(spool/'launch.lock'))
                target=spool.parent/spool.name[1:-len('.prediktor-ipc')]
                if ticket_status(target)['process_state'] in ('ACTIVE','STARTING'):raise IntegrityError('Stop or pause all active simulations before Save As')
            ledgers=[];opened={};portable_runs=set();portable_aux=set();validation_dependencies={};validation_versions={}
            for db in sorted(root.rglob('ledger.sqlite3')):
                if not db.is_relative_to(root/'Results') or db.parent.name!='Database' or db.parent.parent.name!='Internal':raise IntegrityError('Unexpected ledger location: '+str(db))
                if db.parent.resolve()!=db.parent:raise IntegrityError('Linked ledger')
                ledger=locks.enter_context(Ledger(db.parent));a=ledger.audit()
                if a['damaged'] or a['task_errors'] or a['sqlite_integrity']!=['ok'] or a['foreign_key_violations']:raise IntegrityError('Cannot copy damaged ledger: '+str(db))
                if a['running_tasks']:raise IntegrityError('Recover interrupted run before Save As: '+str(db))
                state=ledger.db.execute('SELECT state FROM lifecycle').fetchone()
                if state is None or state[0] not in ('COMPLETED','COMPLETED_WITH_WARNINGS','FAILED','PAUSED','STOPPED','INTERRUPTED','READY','CREATED'):raise IntegrityError('Run is not at a safe snapshot boundary: '+str(db))
                # Flush the SQLite WAL before copying; no database writes until release.
                busy,frames,done=ledger.db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
                if busy or frames!=done:raise IntegrityError('SQLite checkpoint is busy')
                ledgers.append({'path':db.relative_to(root).as_posix(),'run':ledger.run,'manifest_digest':ledger.manifest_digest,'state':state[0]})
                run_root=db.parent.parent.parent;manifest=ledger.manifest();opened[run_root.relative_to(root).as_posix()]=ledger
                if run_root.parent==root/'Results' and not (run_root/ARCHIVE).exists() and 'portable_inputs' in manifest and ('validation_source' not in manifest or manifest['validation_source'].get('contract')=='managed_validation_source_v1'):
                    from .cross_run import environment_identity
                    from .compatibility import compatible_producer
                    from .admission import load_execution_project
                    from prediktor_core.inputs.portable import portable_root,input_inventory
                    cfg=load_execution_project(root/'Run_configs'/(run_root.name+'.json'))
                    if portable_root(cfg)!=root or cfg.digest!=manifest['config_digest'] or input_inventory(cfg,root)!=manifest['portable_inputs']:
                        raise IntegrityError('Portable run input identity differs: '+run_root.name)
                    # No migration of old environments or model versions.
                    if compatible_producer(manifest) and manifest['environment']==environment_identity():
                        from .plan_v2 import read_frozen_plan
                        read_frozen_plan(ledger)
                        rel=run_root.relative_to(root).as_posix();portable_runs.add(rel)
                        if 'validation_source' in manifest:validation_dependencies[rel]=manifest['validation_source']
                        elif state[0] in ('COMPLETED','COMPLETED_WITH_WARNINGS') and manifest.get('workflow') in ('validation','all'):
                            validation_versions[rel]={r[0] for r in ledger.db.execute("SELECT v.digest FROM tasks t JOIN versions v ON v.id=t.result WHERE t.state='TERMINAL' AND t.valid=1 AND json_extract(t.identity,'$.phase')='validation' AND json_extract(t.identity,'$.stage') IN ('rf','export')")}
            for rel,source in validation_dependencies.items():
                name=source.get('source_name');src='Results/'+name if isinstance(name,str) and RUN.fullmatch(name) else None
                match=next((x for x in ledgers if src and x['path']==src+'/Internal/Database/ledger.sqlite3'),None)
                if src not in portable_runs or src in validation_dependencies or match is None or match['run']!=source.get('run') or match['manifest_digest']!=source.get('manifest') or not {source.get('rf_digest'),source.get('export_digest')}<=validation_versions.get(src,set()):
                    portable_runs.discard(rel)
                pin=root/'Run_configs'/(Path(rel).name+'.validation_source.json')
                if pin.exists() and configuration_digest(json.loads(pin.read_text(encoding='utf-8')))!=configuration_digest(source):raise IntegrityError('Validation source pin differs: '+rel)
            # Nested sensitivity runs must prove their source and input identities.
            # Keep unrecognized legacy, external and read-only jobs archival.
            from .admission import load_execution_project
            for rel,ledger in opened.items():
                parts=Path(rel).parts
                if len(parts)!=4 or parts[0]!='Results' or parts[2]!='07_Sensitivity':continue
                parent='/'.join(parts[:2])
                if parent not in portable_runs:continue
                cfg=load_execution_project(root/'Run_configs'/(parts[1]+'.json'))
                try:
                    if _portable_auxiliary(root,rel,ledger,opened[parent],cfg):portable_aux.add(rel)
                except (KeyError,TypeError,ValueError,ConfigurationError):
                    # Unrecognized descriptor: no promotion to live resume.
                    continue
            before=_files(root);directories=sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_dir());size=sum(f['size_bytes'] for f in before.values())
            entries=list(before)+directories
            if len({x.casefold() for x in entries})!=len(entries):raise IntegrityError('Project entries collide on a case-insensitive filesystem')
            if shutil.disk_usage(dest.parent).free<size+1024**2:raise ResourceError('Insufficient disk space for project snapshot')
            stage=Path(tempfile.mkdtemp(prefix='.predictor-copy-',dir=dest.parent))
            for rel in directories:(stage/rel).mkdir(parents=True,exist_ok=True)
            for rel,identity in before.items():
                src=root/rel;target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
                if asdict(file_identity(target))!=identity:raise IntegrityError('Copied file checksum differs: '+rel)
            if _files(root)!=before or sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_dir())!=directories:raise IntegrityError('Source project changed during Save As')
            # Keep historical configuration and ledger bytes exactly as copied.
            # Mark run roots (including nested auxiliary ledgers) archival.
            archived=set(p.relative_to(root).as_posix() for p in _run_roots(root))
            archived.update((root/x['path']).parent.parent.parent.relative_to(root).as_posix() for x in ledgers)
            archived-=portable_runs|portable_aux
            for rel in sorted(portable_runs|portable_aux):
                # Historical process tickets refer to the old machine. Preserve
                # every job/log but clear the active pointer in the new copy.
                r=stage/rel;spool=r.parent/('.'+r.name+'.prediktor-ipc')
                latest=spool/'latest.json'
                # Terminal auxiliary ticket is historical evidence, not an active process.
                if latest.exists() and not (rel in portable_aux and ticket_status(root/rel)['process_state']=='EXITED'):
                    history=spool/'relocated_latest.json'
                    if history.exists():history=spool/('relocated_latest_'+uuid.uuid4().hex+'.json')
                    latest.rename(history)
            for rel in sorted(archived):
                r=stage/rel;r.mkdir(parents=True,exist_ok=True)
                if not (r/ARCHIVE).exists():atomic_json(r/ARCHIVE,{'schema':1,'source_run':str(root/rel),'reason':'Path-bound historical identity; read-only after Save As'})
            atomic_json(stage/'project.json',copied)
            for rel in sorted(portable_runs):
                from .admission import load_execution_project
                from prediktor_core.inputs.portable import portable_root,input_inventory
                cfg=load_execution_project(stage/'Run_configs'/(Path(rel).name+'.json'))
                original=load_execution_project(root/'Run_configs'/(Path(rel).name+'.json'))
                if portable_root(cfg)!=stage or cfg.digest!=original.digest or input_inventory(cfg,stage)!=input_inventory(original,root):
                    raise IntegrityError('Copied frozen inputs differ: '+rel)
            atomic_json(stage/'Project_snapshot.json',{'schema':1,'source_project':str(project),'source_config_digest':original_digest,'copied_config_digest':configuration_digest(copied),'source_files':before,'ledgers':ledgers,'archived_runs':sorted(archived),'portable_runs':sorted(portable_runs),'portable_auxiliary_runs':sorted(portable_aux)})
            # Ensure snapshot contains independent managed data before publishing.
            for category,r in descriptors(copied):
                p=stage/r['path'];inv=_inventory(p)
                if p.parent.name!=configuration_digest({'primary':p.name,'files':inv}):raise IntegrityError('Copied managed dataset identity differs')
            if dest.exists():raise IntegrityError('Destination already exists')
            stage.rename(dest);stage=None
            return {'status':'PROJECT_COPIED','project':str(dest/'project.json'),'files':len(before),'bytes':size,'archived_runs':len(archived),'ledger_count':len(ledgers),'ready_for_simulation':False,'resume_supported_after_relocation':bool(portable_runs),'portable_runs':len(portable_runs),'portable_auxiliary_runs':len(portable_aux)}
    except (OSError,ValueError,KeyError,TypeError) as e:raise IntegrityError('Save As failed: '+str(e)) from e
    finally:
        if stage is not None:shutil.rmtree(stage,ignore_errors=True)
