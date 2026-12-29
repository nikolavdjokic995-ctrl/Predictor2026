"""Recovery of reference exports only, never primary science artifacts.
Retired manifests and damaged objects are retained for forensic inspection.
Rebuilt terminal products must reproduce the original confirmed file identities.
"""
from dataclasses import asdict
from pathlib import Path
import json, os, shutil, tempfile, uuid
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import RunStatus as R, TaskStatus as T
from prediktor_core.inputs.identity import configuration_digest, file_identity
from .identity import TaskId

TABLE='retired_derived_versions'

def _exists(l):
    return bool(l.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",(TABLE,)).fetchone())

def _is_export(t):
    return t.stage=='export' and t.phase in ('validation','final') and t.scenario=='reference' and t.variant=='default' and t.realization==0 and t.year>0

def _files(v):
    return sorted((f['name'],f['sha256'],f['size_bytes']) for f in v['files'])

def audit_retired(l,errors):
    if not _exists(l):return []
    ids=[]
    for row in l.db.execute(f'SELECT * FROM {TABLE} ORDER BY id'):  # nosec
        try:
            md=json.loads(row['record']);v=md['version'];t=TaskId(**md['task']);payload=dict(v);digest=payload.pop('digest')
            if (configuration_digest(md)!=row['digest'] or configuration_digest(payload)!=digest or v['id']!=row['id'] or v['task_key']!=t.key or row['task_key']!=t.key or t.run!=l.run or not _is_export(t) or v['kind'] not in ('checkpoint','result') or l.db.execute('SELECT 1 FROM versions WHERE id=?',(row['id'],)).fetchone()):
                raise IntegrityError('Retired derived manifest mismatch')
            l.task(t);ids.append(row['id'])
        except (IntegrityError,ValueError,KeyError,TypeError) as exc:errors.append({'task':None,'error':str(exc)})
    return ids

def check_rebuilt_result(l,t,v,outcome,valid):
    if not _is_export(t) or not _exists(l):return
    for row in l.db.execute(f'SELECT record FROM {TABLE} WHERE task_key=?',(t.key,)):  # nosec
        md=json.loads(row[0]);old=md['version']
        if old['kind']=='result' and (old['metadata']!=v.metadata or _files(old)!=_files(asdict(v)) or md['outcome']!=outcome or md['valid']!=int(valid)):
            raise IntegrityError('Rebuilt export differs from retired confirmed result')

def recover_derived(life):
    return _recover_derived_with_audit(life)[0]

def _recover_derived_with_audit(life):
    """Retire only damaged payloads with intact manifests of leaf reference exports.
    Audit the entire remaining graph in the same transaction; any primary or
    metadata damage rolls back all retirements. No object directory is deleted.
    """
    l=life.ledger;a=l.audit()
    if not a['damaged']:return [],a
    if a['sqlite_integrity']!=['ok'] or a['foreign_key_violations']:raise IntegrityError('Ledger integrity failure; no derived recovery')
    candidates=[]
    for damage in a['damaged']:
        v=l.version_metadata(damage['version'])
        row=l.db.execute('SELECT * FROM tasks WHERE key=?',(v.task_key,)).fetchone()
        if row is None:raise IntegrityError('Missing owner of damaged artifact')
        t=TaskId(**json.loads(row['identity']))
        if not _is_export(t) or l.descendants(t):raise IntegrityError('Confirmed primary or non-leaf artifacts damaged')
        if v.kind=='checkpoint':
            ids=v.metadata.get('ids')
            if (v.metadata.get('key')!=row['cache_key'] or not isinstance(ids,list) or not ids or any(type(i) is not int or i<1 for i in ids) or ids!=sorted(set(ids)) or [f['name'] for f in v.files]!=['counts.npy']):raise IntegrityError('Unrecognized aggregate checkpoint')
        elif v.kind=='result':
            if row['result']!=v.id or row['state']!=T.TERMINAL or row['outcome'] not in ('EXPORT_CONFIRMED','CTMC_ONLY_EXPORT_CONFIRMED','CTMC_ONLY_PROJECTION_UNAVAILABLE') or row['valid'] not in (0,1):raise IntegrityError('Unrecognized derived result')
            if l.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reuse_log'").fetchone() and l.db.execute('SELECT 1 FROM reuse_log WHERE task_key=?',(t.key,)).fetchone():raise IntegrityError('Cannot retire imported result')
        else:raise IntegrityError('Unrecognized artifact kind')
        candidates.append((t,v,dict(row),damage['error']))
    with l._transaction():
        l.db.execute(f'CREATE TABLE IF NOT EXISTS {TABLE}(id TEXT PRIMARY KEY,task_key TEXT NOT NULL REFERENCES tasks(key),record TEXT NOT NULL,digest TEXT NOT NULL)')
        rebuild=False
        for t,v,row,reason in candidates:
            md={'task':asdict(t),'version':asdict(v),'outcome':row['outcome'],'valid':row['valid'],'reason':reason}
            l.db.execute(f'INSERT INTO {TABLE} VALUES(?,?,?,?)',(v.id,t.key,json.dumps(md,sort_keys=True),configuration_digest(md)))  # nosec
            if v.kind=='checkpoint':l.db.execute('UPDATE tasks SET checkpoint=NULL WHERE key=? AND checkpoint=?',(t.key,v.id))
            else:
                l.db.execute('UPDATE tasks SET result=NULL,outcome=NULL,valid=NULL,state=? WHERE key=?',(T.INTERRUPTED,t.key));rebuild=True
            l.db.execute('DELETE FROM versions WHERE id=?',(v.id,))
        a=l.audit()
        if a['damaged'] or a['task_errors'] or a['sqlite_integrity']!=['ok'] or a['foreign_key_violations']:raise IntegrityError('Remaining ledger integrity failure; recovery rolled back')
        if rebuild and life.state in (R.COMPLETED,R.COMPLETED_WITH_WARNINGS,R.FAILED):life._set(R.INTERRUPTED,'Rebuild retired derived exports')
    return [v.id for _,v,_,_ in candidates],a


def _safe_dir(path):
    if path.resolve()!=path.absolute():raise IntegrityError('Symlink in export path')
    path.mkdir(parents=True,exist_ok=True)
    if path.resolve()!=path.absolute():raise IntegrityError('Symlink in export path')


def materialize(l,version,target):
    """Atomic validated copies; retain changed public files in a backup directory."""
    v=l.version(version.id);target=Path(target);_safe_dir(target);repaired=[]
    for f in v.files:
        src=l.root/f['path'];dst=target/f['name'];expected={k:f[k] for k in ('sha256','size_bytes')}
        if dst.is_symlink() or (dst.exists() and not dst.is_file()):raise IntegrityError('Unsafe public export path: '+str(dst))
        if dst.exists():
            old=file_identity(dst)
            if asdict(old)==expected:continue
            backup=l.root.parent/'Recovered_Exports'/uuid.uuid4().hex;_safe_dir(backup)
            l.admit_artifact_copy(backup,old.size_bytes)
            with dst.open('rb') as inp,(backup/dst.name).open('xb') as out:
                shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
            if file_identity(backup/dst.name)!=old or file_identity(dst)!=old:raise IntegrityError('Public export changed during backup')
        l.admit_artifact_copy(target,expected['size_bytes'])
        fd,tmp=tempfile.mkstemp(prefix='.export-',dir=target)
        try:
            with os.fdopen(fd,'wb') as out,src.open('rb') as inp:
                shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
            if asdict(file_identity(tmp))!=expected:raise IntegrityError('Export copy checksum mismatch')
            os.replace(tmp,dst);repaired.append(dst.name)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    return repaired


def restore_completed_exports(l,root):
    repaired=[]
    for row in l.db.execute("SELECT identity FROM tasks WHERE state='TERMINAL'"):
        t=TaskId(**json.loads(row[0]))
        if _is_export(t):
            target=root/('05_Validation' if t.phase=='validation' else '06_Future_Prediction')/str(t.year)
        else:
            from prediktor_core.sensitivity.dispatch import export_target
            target=export_target(root,t)
            if target is None:continue
        repaired.extend(str((target/name).relative_to(root)) for name in materialize(l,l.confirmed(t),target))
    return sorted(repaired)
