"""Experimental single-phase detached M1.3 control bridge. No legacy IPC reuse.
One worker owns an OS lock; pause/stop are cooperative, token-bound requests.
Never kill a PID from a stale ticket. Resume uses the original frozen inputs.
"""
import argparse, hashlib, json, os, subprocess, sys, time, uuid  # nosec
from contextlib import contextmanager
from pathlib import Path
from prediktor_core.storage.ledger import writer_lock
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution.m13_status import read_status

PROTOCOL='m13-control-i8b2b-v1'

def spool(root):
    root=Path(root).resolve();return root.parent/('.'+root.name+'.m13-control')

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def atomic(p,d):
    t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex)
    try:
        with t.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False);f.flush();os.fsync(f.fileno())
        os.replace(t,p)
    finally:t.unlink(missing_ok=True)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def busy(s):
    p=s/'active.lock'
    if not p.exists():return False
    try:
        with writer_lock(p):return False
    except IntegrityError:return True

@contextmanager
def wait_lock(path,seconds=3):
    end=time.monotonic()+seconds
    while True:
        lock=writer_lock(path)
        try:lock.__enter__();break
        except IntegrityError:
            if time.monotonic()>=end:raise
            time.sleep(.025)
    try:yield
    finally:lock.__exit__(None,None,None)

def ticket(s):
    t=read(s/'ticket.json')
    if t.get('protocol')!=PROTOCOL:raise IntegrityError('Incompatible control ticket')
    return t

def pending_live(s):
    p=s/'pending.json'
    try:return time.time()-read(p)['time']<30
    except FileNotFoundError:return False

def status(root):
    root=Path(root).resolve();s=spool(root)
    if not (s/'ticket.json').exists():return {'protocol':PROTOCOL,'process':'STARTING' if busy(s) or pending_live(s) else 'NOT_STARTED','ledger':None,'ticket':None,'request':None}
    t=ticket(s);active=busy(s);e=read(s/'exit.json') if (s/'exit.json').exists() else None
    if e and e.get('attempt')!=t['attempt']:e=None
    req=read(s/'request.json') if (s/'request.json').exists() else None
    if req and req.get('attempt')!=t['attempt']:req=None
    ledger=read_status(root)
    return {'protocol':PROTOCOL,'process':'ACTIVE' if active else 'STARTING' if pending_live(s) else 'EXITED' if e else 'EXITED_WITHOUT_RECORD','ledger':ledger,'ticket':t,'exit':e,'request':req,'note':'Lock sampled; counts are not time percentage or ETA.'}

def control(root,action,attempt):
    if action not in ('pause','stop'):raise ValueError('Unknown control')
    s=spool(root);t=ticket(s)
    if t['attempt']!=attempt or not busy(s):raise IntegrityError('No matching active attempt')
    # A racing resume receives a new token and ignores this request.
    atomic(s/'request.json',{'attempt':attempt,'action':action,'time':time.time()})
    return {'accepted':True,'action':action,'attempt':attempt,'note':'Requested, not yet acknowledged'}

def worker(root,attempt,project=None,plan=None,phase=None,resume=False):
    root=Path(root).resolve();s=spool(root);s.mkdir(parents=True,exist_ok=True)
    with wait_lock(s/'active.lock'):
        # A pending launcher token is consumed only by its matching worker.
        with wait_lock(s/'dispatch.lock'):
            pending=read(s/'pending.json')
            if pending.get('attempt')!=attempt:raise IntegrityError('Launch token superseded')
            (s/'pending.json').unlink()
        if resume:
            old=ticket(s);project=old['project'];plan=old['plan'];phase=old['phase']
            if sha(project)!=old['project_sha256'] or sha(plan)!=old['plan_sha256']:raise IntegrityError('Original project/plan JSON changed; restore exact files')
        else:
            if root.exists() or (s/'ticket.json').exists():raise IntegrityError('Choose a new output directory; existing runs require explicit resume')
            project=str(Path(project).resolve());plan=str(Path(plan).resolve())
        if phase not in ('validation','final'):raise IntegrityError('Only single-phase managed runs supported')
        t={'protocol':PROTOCOL,'attempt':attempt,'project':project,'plan':plan,'phase':phase,'output':str(root),'project_sha256':sha(project),'plan_sha256':sha(plan),'pid':os.getpid(),'started':time.time()}
        atomic(s/'ticket.json',t)
        def poll():
            p=s/'request.json'
            if not p.exists():return None
            r=read(p);return r['action'] if r.get('attempt')==attempt else None
        e={'attempt':attempt,'exit_code':1}
        try:
            from prediktor_core.execution.admission import load_execution_project
            from prediktor_core.m13_cli import read_plan
            from prediktor_core.execution.m13_controller import run_phase
            cfg=load_execution_project(project);p=read_plan(plan)
            if sha(project)!=t['project_sha256'] or sha(plan)!=t['plan_sha256']:raise IntegrityError('Configuration changed while opening')
            r=run_phase(cfg,phase,root,p,poll=poll)
            e.update(exit_code=0,state=r['state']);return e
        except BaseException as exc:
            e['error']=str(exc);raise
        finally:atomic(s/'exit.json',dict(e,finished=time.time()))

def launch(root,project=None,plan=None,phase=None,*,resume=False):
    root=Path(root).resolve();s=spool(root);s.mkdir(parents=True,exist_ok=True)
    with wait_lock(s/'dispatch.lock'):
        if busy(s) or pending_live(s):raise IntegrityError('Worker already active or starting')
        if resume:
            if not (s/'ticket.json').is_file():raise IntegrityError('No saved managed attempt')
        elif root.exists() or (s/'ticket.json').exists():raise IntegrityError('Choose a new output directory')
        if not resume and (phase not in ('validation','final') or not project or not plan or not Path(project).is_file() or not Path(plan).is_file()):raise IntegrityError('Valid project, plan and phase required')
        attempt=uuid.uuid4().hex
        # Freeze a pending token before spawning. An abandoned pending token
        # expires after 30 seconds; a delayed worker cannot consume a newer token.
        atomic(s/'pending.json',{'attempt':attempt,'time':time.time()})
        source=str(Path(__file__).resolve().parents[2]);script='import sys;sys.path.insert(0,'+repr(source)+');from prediktor_core.execution.m13_control import main;main()'
        args=[sys.executable,'-I','-c',script,'worker',str(root),attempt]
        if resume:args+=['--resume']
        else:args+=['--project',str(Path(project).resolve()),'--plan',str(Path(plan).resolve()),'--phase',phase]
        opts={'creationflags':subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
        log=s/(attempt+'.log')
        try:
            with log.open('xb') as f:
                p=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,close_fds=True,**opts)  # nosec
        except BaseException:
            (s/'pending.json').unlink(missing_ok=True);raise
    return {'attempt':attempt,'pid':p.pid,'log':str(log),'note':'Spawn requested; confirm active ticket through status'}

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('launch','worker'):
        q=sub.add_parser(name);q.add_argument('root');
        if name=='worker':q.add_argument('attempt')
        q.add_argument('--project');q.add_argument('--plan');q.add_argument('--phase',choices=('validation','final'));q.add_argument('--resume',action='store_true')
    q=sub.add_parser('status');q.add_argument('root');q=sub.add_parser('control');q.add_argument('root');q.add_argument('action',choices=('pause','stop'));q.add_argument('attempt')
    a=p.parse_args()
    if a.cmd=='launch':r=launch(a.root,a.project,a.plan,a.phase,resume=a.resume)
    elif a.cmd=='worker':r=worker(a.root,a.attempt,a.project,a.plan,a.phase,a.resume)
    elif a.cmd=='status':r=status(a.root)
    else:r=control(a.root,a.action,a.attempt)
    print(json.dumps(r,ensure_ascii=True))
if __name__=='__main__':main()
