"""VER3 M1.3 scratch lifecycle; only marked generations are eligible for cleanup.
Caller holds the run ledger writer lock. Pool workers acquire a precreated slot
before mapping any files. The parent never deletes a spool while a slot is held.
Legacy/unmarked or inconsistent generations are retained, not guessed from PIDs.
"""
from contextlib import ExitStack
from pathlib import Path
import json,os,re,shutil,uuid
from prediktor_core.storage.ledger import writer_lock
from prediktor_core.common.exceptions import IntegrityError
PROTOCOL='m13-spool-lease-v1'
MARKER='lease.json'
BASE='.m13-spool-leases'
NAME=re.compile(r'm13-(quantity|spatial)-spool-[a-z0-9_]+\Z')


def _atomic(path,record):
    temp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        with temp.open('x',encoding='utf-8') as f:
            json.dump(record,f,sort_keys=True);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)

def _plain_dir(p):return p.is_dir() and not p.is_symlink() and not getattr(p,'is_junction',lambda:False)()
def _plain_file(p):return p.is_file() and not p.is_symlink()
def _read(p):
    if not _plain_file(p):raise IntegrityError('Missing or unsafe spool marker')
    with p.open(encoding='utf-8') as f:return json.load(f)
def _record(spool,lease):
    if not NAME.fullmatch(spool.name) or not _plain_dir(spool) or not _plain_dir(lease.parent) or not _plain_dir(lease):raise IntegrityError('Unsafe spool generation')
    a=_read(spool/MARKER);b=_read(lease/MARKER)
    if a!=b or not isinstance(a,dict) or set(a)!={'protocol','spool','token','slots'} or a['protocol']!=PROTOCOL or a['spool']!=spool.name or not isinstance(a['token'],str) or not re.fullmatch('[0-9a-f]{32}',a['token']) or type(a['slots'])!=int or not 0<=a['slots']<=4096:raise IntegrityError('Inconsistent spool lease')
    if any(not _plain_file(lease/f'{i}.lock') for i in range(a['slots'])):raise IntegrityError('Missing or unsafe spool lock')
    return a

class SpoolGuard:
    def __init__(self,spool):
        self.spool=Path(spool);base=self.spool.parent/BASE;base.mkdir(exist_ok=True)
        if not _plain_dir(base) or not _plain_dir(self.spool) or not NAME.fullmatch(self.spool.name):raise IntegrityError('Unsafe scratch path')
        self.lease=base/self.spool.name;self.lease.mkdir();self.record={'protocol':PROTOCOL,'spool':self.spool.name,'token':uuid.uuid4().hex,'slots':0};self._write()
    def _write(self):
        _atomic(self.lease/MARKER,self.record);_atomic(self.spool/MARKER,self.record)
    def configure(self,n):
        if self.record['slots']!=0 or type(n)!=int or not 1<=n<=4096:raise IntegrityError('Invalid or already configured spool capacity')
        for i in range(n):(self.lease/f'{i}.lock').touch(exist_ok=False)
        self.record=dict(self.record,slots=n);self._write()
        return str(self.spool),str(self.lease)
    def close(self):
        # Called after pool join; use the same lease proof as recovery.
        result=_reap(self.spool,self.lease)
        if result!='REMOVED':raise IntegrityError('Could not safely close spool: '+result)

def acquire_worker_slot(spool,lease):
    spool,lease=Path(spool),Path(lease);a=_record(spool,lease)
    for i in range(a['slots']):
        lock=writer_lock(lease/f'{i}.lock')
        try:lock.__enter__()
        except (IntegrityError,FileNotFoundError):continue
        try:
            if _record(spool,lease)!=a:raise IntegrityError('Spool generation changed during worker start')
        except BaseException:lock.__exit__(None,None,None);raise
        return lock
    raise IntegrityError('No available spool lease slot')

def _reap(spool,lease):
    try:a=_record(spool,lease)
    except (OSError,ValueError,IntegrityError):return 'UNVERIFIED_RETAINED'
    try:
        with ExitStack() as locks:
            for i in range(a['slots']):locks.enter_context(writer_lock(lease/f'{i}.lock'))
            if _record(spool,lease)!=a:return 'UNVERIFIED_RETAINED'
            # Lease files are outside the spool: safe to hold handles while
            # deleting data, including on Windows when runtime is verified.
            shutil.rmtree(spool)
    except IntegrityError:return 'ACTIVE_OR_UNVERIFIED_RETAINED'
    except OSError:return 'IO_ERROR_RETAINED'
    # A delayed worker must verify the spool after taking a slot; it cannot
    # map removed data. Deleting lease metadata is best-effort housekeeping.
    try:shutil.rmtree(lease)
    except OSError:return 'DATA_REMOVED_LEASE_RETAINED'
    return 'REMOVED'

def reap_stale_spools(root):
    root=Path(root);base=root/BASE;out=[]
    for spool in sorted(root.glob('m13-*-spool-*')):
        if not NAME.fullmatch(spool.name):continue
        result=_reap(spool,base/spool.name) if _plain_dir(base) else 'UNVERIFIED_RETAINED'
        out.append({'spool':spool.name,'status':result})
    return out
