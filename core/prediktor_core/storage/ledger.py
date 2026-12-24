"""Single-controller local SQLite ledger; immutable published version files."""
from contextlib import contextmanager
from dataclasses import asdict,dataclass
from pathlib import Path
import json,os,re,shutil,sqlite3,uuid
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import TaskStatus as T,RealizationStatus as RS
from prediktor_core.inputs.identity import canonical_json_bytes,configuration_digest,file_identity
from prediktor_core.execution.identity import TaskId
from .metadata_codec import encode_metadata,decode_metadata


def _json(x):return canonical_json_bytes(x).decode('ascii')

def _sync(p):
    if os.name!='nt':
        fd=os.open(p,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(fd)
        finally:os.close(fd)

@contextmanager
def writer_lock(path):
    with path.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            if f.seek(0,2)==0:f.write(b'\0');f.flush()
            f.seek(0)
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise IntegrityError('Already a ledger writer') from e
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as e:raise IntegrityError('Already a ledger writer') from e
            try:yield
            finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

@dataclass(frozen=True)
class Version:
    id:str
    task_key:str
    kind:str
    metadata:dict
    files:tuple
    digest:str

class Ledger:
    def __init__(self,root,*,run=None,manifest=None):
        self.root=Path(root).resolve();create=run is not None or manifest is not None;self.db=None;self.reuse_source=None;self._live_rf_stages=set()
        if create:
            if not isinstance(run,str) or not run or not isinstance(manifest,dict):raise IntegrityError('Run and manifest required')
            md=_json(manifest);self.root.mkdir(parents=True,exist_ok=False);(self.root/'objects').mkdir();_sync(self.root);_sync(self.root.parent)
        elif not (self.root/'ledger.sqlite3').is_file():raise IntegrityError('Missing ledger')
        self._lock=writer_lock(self.root/'writer.lock');self._lock.__enter__()
        try:
            self.db=sqlite3.connect(self.root/'ledger.sqlite3',isolation_level=None);self.db.row_factory=sqlite3.Row
            if self.db.execute('PRAGMA journal_mode=WAL').fetchone()[0]!='wal':raise IntegrityError('WAL unavailable')
            self.db.execute('PRAGMA synchronous=FULL');self.db.execute('PRAGMA foreign_keys=ON')
            if create:
                self.db.executescript('''BEGIN IMMEDIATE;
                CREATE TABLE run_info(run TEXT PRIMARY KEY,manifest TEXT NOT NULL,digest TEXT NOT NULL,schema INTEGER NOT NULL);
                CREATE TABLE tasks(key TEXT PRIMARY KEY,identity TEXT UNIQUE NOT NULL,cache_key TEXT NOT NULL,state TEXT NOT NULL,outcome TEXT,valid INTEGER,result TEXT REFERENCES versions(id),checkpoint TEXT REFERENCES versions(id));
                CREATE TABLE versions(id TEXT PRIMARY KEY,task_key TEXT NOT NULL REFERENCES tasks(key),kind TEXT NOT NULL,metadata TEXT NOT NULL,files TEXT NOT NULL,digest TEXT NOT NULL);
                CREATE TABLE dependencies(task_key TEXT REFERENCES tasks(key),parent TEXT REFERENCES tasks(key),PRIMARY KEY(task_key,parent));
                ''');self.db.execute('INSERT INTO run_info VALUES(?,?,?,2)',(run,md,configuration_digest(manifest)));self.db.execute('COMMIT');_sync(self.root)
            r=self.db.execute('SELECT * FROM run_info').fetchone()
            if r is None or r['schema'] not in (1,2) or configuration_digest(json.loads(r['manifest']))!=r['digest']:raise IntegrityError('Ledger manifest invalid')
            self.run=r['run'];self.manifest_digest=r['digest'];self.schema=r['schema']
            self._publication_policy=json.loads(r['manifest']).get('large_domain_resource_policy')
        except BaseException:self.close();raise
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def close(self):
        if self.db is not None:self.db.close();self.db=None
        if self._lock is not None:lock=self._lock;self._lock=None;lock.__exit__(None,None,None)
    @contextmanager
    def _transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:yield;self.db.execute('COMMIT')
        except BaseException:
            if self.db.in_transaction:self.db.execute('ROLLBACK')
            raise
    def manifest(self):return json.loads(self.db.execute('SELECT manifest FROM run_info').fetchone()[0])
    def _key(self,t):
        if not isinstance(t,TaskId) or t.run!=self.run:raise IntegrityError('Wrong task/run')
        return t.key
    def register(self,t,cache,*,parents=()):
        self._register(t,cache,parents=parents)
        if self.reuse_source is not None:self.reuse_source.try_import(self,t,cache)

    def register_many(self, registrations):
        """Register a bounded ordered batch of pending task identities atomically.

        No result/checkpoint publication is grouped. With a reuse source, keep
        the original per-task import order and transaction boundaries.
        """
        rows=tuple((t,cache,tuple(parents)) for t,cache,parents in registrations)
        if not rows:return
        if self.reuse_source is not None:
            for t,cache,parents in rows:self.register(t,cache,parents=parents)
            return
        with self._transaction():
            for t,cache,parents in rows:self._register_inside(t,cache,parents=parents)

    def _register(self,t,cache,*,parents=()):
        with self._transaction():self._register_inside(t,cache,parents=parents)

    def _register_inside(self,t,cache,*,parents=()):
        k=self._key(t);parents=tuple(self._key(p) for p in parents);ident=_json(asdict(t))
        if not re.fullmatch('[0-9a-f]{64}',cache) or k in parents or len(set(parents))!=len(parents):raise IntegrityError('Invalid cache/dependencies')
        old=self.db.execute('SELECT * FROM tasks WHERE key=?',(k,)).fetchone()
        if old:
            saved={r[0] for r in self.db.execute('SELECT parent FROM dependencies WHERE task_key=?',(k,))}
            if (old['identity'],old['cache_key'],saved)!=(ident,cache,set(parents)):raise IntegrityError('Changed task dependencies')
            return
        if any(not self.db.execute('SELECT 1 FROM tasks WHERE key=?',(p,)).fetchone() for p in parents):raise IntegrityError('Register parents first')
        self.db.execute('INSERT INTO tasks(key,identity,cache_key,state) VALUES(?,?,?,?)',(k,ident,cache,T.PENDING));self.db.executemany('INSERT INTO dependencies VALUES(?,?)',[(k,p) for p in parents])
    def task(self,t):
        r=self.db.execute('SELECT * FROM tasks WHERE key=?',(self._key(t),)).fetchone()
        if not r:raise IntegrityError('Unknown task')
        return dict(r)
    def start(self,t):
        with self._transaction():self._start_inside(t)
    def start_fit_group(self,tasks):
        """Atomic bounded dispatch of independent CTMC fits, before spawn IPC."""
        tasks=tuple(tasks)
        if not 1<=len(tasks)<=16 or len(set(tasks))!=len(tasks) or any(t.stage!='ctmc_fit' for t in tasks):raise IntegrityError('Invalid fit dispatch group')
        with self._transaction():
            for t in tasks:self._start_inside(t)

    def _start_inside(self,t):
        r=self.task(t)
        if r['state'] not in (T.PENDING,T.INTERRUPTED):raise IntegrityError('Cannot start task')
        for p in self.db.execute('SELECT t.identity,t.state FROM tasks t JOIN dependencies d ON t.key=d.parent WHERE d.task_key=?',(t.key,)):
            if p['state']!=T.TERMINAL or self.confirmed(TaskId(**json.loads(p['identity']))) is None:raise IntegrityError('Parent not confirmed')
        if r['checkpoint']:self.confirmed(t,checkpoint=True)
        self.db.execute('UPDATE tasks SET state=? WHERE key=?',(T.RUNNING,t.key))

    def complete_science_metadata_batch(self,rows,*,start=False):
        """Bounded atomic publication of metadata-only pilot or fit results.

        Same FULL synchronous WAL and immutable per-task version digest. No
        artifacts, cross-run imports or checkpoint retirement are batched.
        On a crash, only the currently unconfirmed transaction is replayed.
        """
        rows=tuple(rows)
        if not rows:return ()
        if self.reuse_source is not None or type(start) is not bool or len(rows)>128:
            raise IntegrityError('Invalid science metadata batch')
        if len({t for t,_,_,_ in rows})!=len(rows):raise IntegrityError('Duplicate science task')
        versions=[]
        for t,outcome,valid,md in rows:
            self._key(t)
            if (t.stage!='pilot' if start else t.stage!='ctmc_fit') or not isinstance(md,dict):raise IntegrityError('Unsupported metadata batch task')
            if not isinstance(outcome,str) or not outcome or outcome==RS.TECHNICAL_INTERRUPTION or type(valid) is not bool or (outcome in RS._value2member_map_ and RS(outcome).valid_map!=valid):raise IntegrityError('Invalid terminal outcome')
            versions.append(self._publish(t,'result',md,{},None))
        with self._transaction():
            for (t,outcome,valid,md),v in zip(rows,versions):
                r=self.task(t)
                if r['checkpoint'] or r['result']:raise IntegrityError('Unexpected existing science version')
                if start:self._start_inside(t)
                elif r['state']!=T.RUNNING:raise IntegrityError('Task not running')
                self._insert_version(v)
                self.db.execute('UPDATE tasks SET result=?,state=?,outcome=?,valid=? WHERE key=?',(v.id,T.TERMINAL,outcome,int(valid),t.key))
        return tuple(versions)
    def interrupt(self,t):
        with self._transaction():
            if self.task(t)['state']!=T.RUNNING:raise IntegrityError('Task not running')
            self.db.execute('UPDATE tasks SET state=? WHERE key=?',(T.INTERRUPTED,t.key))
    def admit_artifact_copy(self,path,payload_bytes):
        """Apply the frozen reserve on the actual destination volume.

        Logical bytes for known copies, not a filesystem reservation or a
        bound on WAL, directory entries, filesystem overhead or concurrent I/O.
        Legacy policies without large-domain resources are unchanged.
        """
        if self._publication_policy is not None:
            from prediktor_core.execution.resources import check_disk_space
            return check_disk_space(path,{'total_payload_estimate':payload_bytes},
                                    reserve_bytes=self._publication_policy.get('disk_reserve_bytes'))

    def _publish(self,t,kind,metadata,sources,verify):
        md=json.loads(_json(metadata));names=list(sources)
        if not isinstance(md,dict) or len(set(n.casefold() for n in names))!=len(names):raise IntegrityError('Invalid artifact manifest')
        if any(not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,119}',n) or n.endswith('.') or n.split('.')[0].upper() in {'CON','NUL','PRN','AUX',*[f'COM{i}' for i in range(1,10)],*[f'LPT{i}' for i in range(1,10)]} for n in names):raise IntegrityError('Unsafe artifact names')
        vid=uuid.uuid4().hex;d=self.root/'objects'/vid;files=[]
        # Metadata-only versions are fully represented by the durable SQLite
        # row and its digest. There is no artifact to publish or fsync.
        # Legacy empty object directories remain readable and untouched.
        from .rf_scratch import transferable_rf_artifact
        if names and self._publication_policy is not None:
            # Check the whole version before creating an object directory or
            # consuming any owned scratch. No copy credit for external data.
            required=0
            for name,src in sources.items():
                source=Path(src)
                if not transferable_rf_artifact(self,t,name,source):
                    try:
                        if not source.is_file():raise IntegrityError(f'Not a regular file: {source}')
                        required+=source.stat().st_size
                    except OSError as exc:raise IntegrityError(f'Cannot read {source}: {exc}') from exc
            self.admit_artifact_copy(d.parent,required)
        if names:d.mkdir();_sync(d.parent)
        for i,(name,source) in enumerate(sorted(sources.items())):
            source=Path(source);old=file_identity(source);tmp=d/f'.stage-{i}'
            if transferable_rf_artifact(self,t,name,source):
                # Stage and destination share this ledger's filesystem. The
                # file is closed by joblib and no longer needed by the caller.
                # Flush before moving; a crash leaves only an unconfirmed
                # object, never a terminal pointer to an incomplete model.
                with source.open('r+b') as src:src.flush();os.fsync(src.fileno())
                os.replace(source,tmp);_sync(source.parent)
                if file_identity(tmp)!=old:raise IntegrityError('Transferred RF artifact changed')
            else:
                self.admit_artifact_copy(d,old.size_bytes)
                with source.open('rb') as src,tmp.open('xb') as dst:shutil.copyfileobj(src,dst);dst.flush();os.fsync(dst.fileno())
                if file_identity(tmp)!=old or file_identity(source)!=old:raise IntegrityError('Artifact changed during publication')
            if verify:verify(name,tmp)
            if file_identity(tmp)!=old:raise IntegrityError('Verifier modified artifact')
            os.replace(tmp,d/name);files.append({'name':name,'path':f'objects/{vid}/{name}',**asdict(old)})
        if names:_sync(d)
        payload=dict(id=vid,task_key=t.key,kind=kind,metadata=md,files=files);return Version(vid,t.key,kind,md,tuple(files),configuration_digest(payload))
    def _insert_version(self,v):self.db.execute('INSERT INTO versions VALUES(?,?,?,?,?,?)',(v.id,v.task_key,v.kind,encode_metadata(v.metadata,compact=self.schema==2),_json(v.files),v.digest))
    def _commit(self,t,kind,metadata,sources,verify,outcome=None,valid=None,provenance=None):
        if self.task(t)['state']!=T.RUNNING:raise IntegrityError('Task not running or already terminal')
        v=self._publish(t,kind,metadata,sources,verify)
        with self._transaction():
            if self.task(t)['state']!=T.RUNNING:raise IntegrityError('Task changed during publication')
            if kind=='result':
                from prediktor_core.execution.export_recovery import check_rebuilt_result
                check_rebuilt_result(self,t,v,outcome,valid)
            self._insert_version(v)
            if provenance is not None:
                if kind!='result':raise IntegrityError('Reuse provenance requires terminal result')
                self.db.execute('CREATE TABLE IF NOT EXISTS reuse_log(task_key TEXT PRIMARY KEY REFERENCES tasks(key),version_id TEXT NOT NULL REFERENCES versions(id),source TEXT NOT NULL,digest TEXT NOT NULL)')
                self.db.execute('INSERT INTO reuse_log VALUES(?,?,?,?)',(t.key,v.id,_json(provenance),configuration_digest(provenance)))
            if kind=='checkpoint':self.db.execute('UPDATE tasks SET checkpoint=? WHERE key=?',(v.id,t.key))
            else:self.db.execute('UPDATE tasks SET result=?,state=?,outcome=?,valid=? WHERE key=?',(v.id,T.TERMINAL,outcome,int(valid),t.key))
        return v
    def checkpoint(self,t,metadata,sources,*,verify=None):return self._commit(t,'checkpoint',metadata,sources,verify)
    def complete(self,t,outcome,*,valid,metadata=None,sources=None,verify=None,provenance=None):
        if not isinstance(outcome,str) or not outcome or outcome==RS.TECHNICAL_INTERRUPTION or type(valid) is not bool or (outcome in RS._value2member_map_ and RS(outcome).valid_map!=valid):raise IntegrityError('Invalid terminal outcome')
        return self._commit(t,'result',metadata or {},sources or {},verify,outcome,valid,provenance)
    def version_metadata(self,vid):
        """Verify the immutable manifest without reading artifact payloads."""
        r=self.db.execute('SELECT * FROM versions WHERE id=?',(vid,)).fetchone()
        if not r:raise IntegrityError('Unconfirmed version')
        v=Version(r['id'],r['task_key'],r['kind'],decode_metadata(r['metadata'],compact=self.schema==2),tuple(json.loads(r['files'])),r['digest'])
        p=dict(id=v.id,task_key=v.task_key,kind=v.kind,metadata=v.metadata,files=v.files)
        if configuration_digest(p)!=v.digest:raise IntegrityError('Version digest mismatch')
        for f in v.files:
            if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,119}',f['name']) or not re.fullmatch('[0-9a-f]{32}',v.id) or f['path']!=f"objects/{v.id}/{f['name']}":raise IntegrityError('Unexpected artifact path')
        return v
    def version(self,vid):
        v=self.version_metadata(vid)
        for f in v.files:
            p=self.root/f['path']
            if p.resolve()!=p or asdict(file_identity(p))!={k:f[k] for k in ('sha256','size_bytes')}:raise IntegrityError('Artifact identity mismatch')
        return v
    def confirmed(self,t,*,checkpoint=False):
        r=self.task(t);vid=r['checkpoint' if checkpoint else 'result']
        if not vid:return None
        v=self.version(vid)
        if v.task_key!=t.key or v.kind!=('checkpoint' if checkpoint else 'result') or (not checkpoint and r['state']!=T.TERMINAL):raise IntegrityError('Incorrect version pointer')
        return v
    def parents(self,t):
        self.task(t)
        return tuple(TaskId(**json.loads(r[0])) for r in self.db.execute(
            'SELECT t.identity FROM dependencies d JOIN tasks t ON t.key=d.parent WHERE d.task_key=? ORDER BY t.key',(self._key(t),)))

    def descendants(self,t):
        """Read-only conservative impact set in the registered DAG, excluding t."""
        self.task(t)
        return tuple(TaskId(**json.loads(r[0])) for r in self.db.execute('''WITH RECURSIVE affected(key) AS (
            SELECT task_key FROM dependencies WHERE parent=?
            UNION SELECT d.task_key FROM dependencies d JOIN affected a ON d.parent=a.key)
            SELECT t.identity FROM affected a JOIN tasks t ON t.key=a.key WHERE t.key<>? ORDER BY t.key''',(t.key,t.key)))

    def _graph_errors(self):
        """Kahn check of all registered nodes, plus confirmed-parent state invariant."""
        from collections import deque
        states=dict(self.db.execute('SELECT key,state FROM tasks'))
        degree=dict.fromkeys(states,0);children={k:[] for k in states};errors=[]
        for child,parent in self.db.execute('SELECT task_key,parent FROM dependencies'):
            if child not in states or parent not in states:
                errors.append({'task':child,'error':'Missing dependency endpoint'});continue
            degree[child]+=1;children[parent].append(child)
            if states[child] in (T.RUNNING,T.TERMINAL,T.INTERRUPTED) and states[parent]!=T.TERMINAL:
                errors.append({'task':child,'error':'Started task has nonterminal parent'})
        q=deque(k for k,n in degree.items() if n==0);visited=0
        while q:
            k=q.popleft();visited+=1
            for child in children[k]:
                degree[child]-=1
                if degree[child]==0:q.append(child)
        if visited!=len(states):errors.append({'task':None,'error':'Dependency graph contains a cycle'})
        return errors

    def audit(self):
        damaged=[];refs=set();errors=self._graph_errors();verified={}
        # Within this audit only, remember the ownership and kind of each
        # successfully checked version. No payload or trust cache survives
        # the call. Every manifest and every file is still checked once.
        for row in self.db.execute('SELECT id FROM versions'):
            refs.add(row[0])
            try:
                v=self.version(row[0]);verified[v.id]=(v.task_key,v.kind)
            except (IntegrityError,OSError,ValueError,KeyError,TypeError) as exc:damaged.append({'version':row[0],'error':str(exc)})
        for row in self.db.execute('SELECT * FROM tasks'):
            try:
                t=TaskId(**json.loads(row['identity']));state=T(row['state'])
                if t.key!=row['key'] or t.run!=self.run:raise IntegrityError('Task identity mismatch')
                if state==T.TERMINAL:
                    if row['valid'] not in (0,1) or not row['outcome'] or verified.get(row['result'])!=(row['key'],'result'):raise IntegrityError('Terminal task incomplete or incorrect version pointer')
                elif any(row[k] is not None for k in ('valid','outcome','result')):raise IntegrityError('Nonterminal task has terminal result')
                if row['checkpoint'] and verified.get(row['checkpoint'])!=(row['key'],'checkpoint'):raise IntegrityError('Incorrect checkpoint pointer')
            except (IntegrityError,OSError,ValueError,KeyError,TypeError) as exc:errors.append({'task':row['key'],'error':str(exc)})
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reuse_log'").fetchone():
            for row in self.db.execute('SELECT r.*,t.result,t.cache_key,t.state FROM reuse_log r JOIN tasks t ON r.task_key=t.key'):
                try:
                    md=json.loads(row['source'])
                    if (configuration_digest(md)!=row['digest'] or row['result']!=row['version_id'] or row['state']!=T.TERMINAL or md['cache_key']!=row['cache_key']):
                        raise IntegrityError('Reuse provenance mismatch')
                except (IntegrityError,ValueError,TypeError,KeyError) as exc:errors.append({'task':row['task_key'],'error':str(exc)})
        from prediktor_core.execution.export_recovery import audit_retired
        retired=audit_retired(self,errors);refs.update(retired)
        return {'retired_derived_objects':retired,'damaged':damaged,'task_errors':errors,'unconfirmed_objects':sorted(p.name for p in (self.root/'objects').iterdir() if p.name not in refs),'running_tasks':[r[0] for r in self.db.execute('SELECT key FROM tasks WHERE state=?',(T.RUNNING,))],'sqlite_integrity':[r[0] for r in self.db.execute('PRAGMA quick_check')],'foreign_key_violations':[tuple(r) for r in self.db.execute('PRAGMA foreign_key_check')]}
    def confirmed_results(self,*,phase,stage,year,scenario='reference',variant='default',valid_only=True):
        items=[]
        for row in self.db.execute('SELECT * FROM tasks WHERE state=?',(T.TERMINAL,)):
            t=TaskId(**json.loads(row['identity']))
            if (t.phase,t.stage,t.year,t.scenario,t.variant)==(phase,stage,year,scenario,variant) and (not valid_only or row['valid']==1):items.append(t)
        for t in sorted(items,key=lambda t:t.realization):
            v=self.confirmed(t)
            if v is None:raise IntegrityError('Missing terminal result')
            yield t,v
    def snapshot(self,t,included,metadata,sources):
        ids=list(included)
        if t in ids or len(set(ids))!=len(ids):raise IntegrityError('Invalid snapshot membership')
        members=[]
        for k in sorted(ids,key=lambda x:(x.phase,x.year,x.scenario,x.realization,x.stage,x.variant)):
            v=self.confirmed(k)
            if v is None or self.task(k)['valid']!=1:raise IntegrityError('Snapshot member not valid')
            members.append(dict(task=asdict(k),result=v.id,digest=v.digest))
        return self.checkpoint(t,{'aggregate':metadata,'included':members},sources)

    def retire_rf_objective_checkpoints(self,t):
        """Retire only verified fold scratch after its objective is terminal.

        DB pointers are retired transactionally before deleting files. A crash
        may leave unconfirmed orphan objects, never a dangling confirmed result.
        No other task, result, or checkpoint type is eligible.
        """
        from prediktor_core.random_forest.objective_checkpoint import SCHEMA, NAME
        row=self.task(t)
        if t.stage!='rf_trial_objective' or row['state']!=T.TERMINAL:
            raise IntegrityError('Cannot retire unfinished RF objective scratch')
        result=self.confirmed(t)
        if not row['valid'] or result.metadata.get('schema')!='rf-objective-only-v1':
            raise IntegrityError('Cannot retire RF scratch without verified objective')
        ids=[]
        for r in self.db.execute("SELECT id FROM versions WHERE task_key=? AND kind='checkpoint'",(t.key,)):
            v=self.version(r[0])
            if (v.metadata.get('schema')!=SCHEMA or v.metadata.get('key')!=t.variant
                    or [f['name'] for f in v.files]!=[NAME]):
                raise IntegrityError('Unknown RF objective checkpoint type')
            ids.append(v.id)
        if not ids:return
        with self._transaction():
            self.db.execute('UPDATE tasks SET checkpoint=NULL WHERE key=?',(t.key,))
            self.db.executemany('DELETE FROM versions WHERE id=?',[(i,) for i in ids])
        for i in ids:
            folder=self.root/'objects'/i
            if folder.resolve()==folder and not folder.is_symlink() and not getattr(folder,'is_junction',lambda:False)():
                try:
                    (folder/NAME).unlink();folder.rmdir()
                except OSError:pass  # orphan only; confirmed result stays intact
        _sync(self.root/'objects')

    def prune_superseded_flus_checkpoints(self,*,dry_run=True):
        """Offline maintenance; never remove a result or latest checkpoint.

        Exclusive writer and no running tasks required. Commit DB deletion first;
        a crash before directory deletion leaves only unconfirmed orphan files.
        Caller must ensure no readers of retired versions; no automatic cleanup.
        """
        if type(dry_run) is not bool:raise IntegrityError('Expected explicit dry_run boolean')
        if self.db.execute("SELECT 1 FROM tasks WHERE state='RUNNING'").fetchone():raise IntegrityError('Cannot prune active tasks')
        audit=self.audit()
        if audit['damaged'] or audit['task_errors'] or audit['sqlite_integrity']!=['ok'] or audit['foreign_key_violations']:raise IntegrityError('Cannot prune damaged ledger')
        sql="""SELECT v.id FROM versions v JOIN tasks t ON t.key=v.task_key
            WHERE v.kind='checkpoint' AND json_extract(t.identity,'$.stage')='flus'
            AND v.id NOT IN (SELECT checkpoint FROM tasks WHERE checkpoint IS NOT NULL)
            AND v.id NOT IN (SELECT result FROM tasks WHERE result IS NOT NULL) ORDER BY v.id"""
        ids=[r[0] for r in self.db.execute(sql)]
        if not dry_run:
            with self._transaction():
                self.db.executemany('DELETE FROM versions WHERE id=?',[(i,) for i in ids])
            for i in ids:
                p=self.root/'objects'/i
                if p.exists():shutil.rmtree(p)
            _sync(self.root/'objects')
        return ids
