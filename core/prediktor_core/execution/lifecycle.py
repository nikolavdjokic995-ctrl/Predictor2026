"""Durable local lifecycle. Controller owns the SQLite connection."""
from dataclasses import dataclass
import json
from .identity import TaskId
from datetime import datetime,timezone
from prediktor_core.common.exceptions import IntegrityError,CheckpointError
from prediktor_core.common.statuses import RunStatus as R,TaskStatus as T

class SafeInterruption(CheckpointError):pass

@dataclass(frozen=True)
class Outcome:
    status:str
    valid:bool
    metadata:dict
    sources:dict

class Lifecycle:
    def __init__(self,ledger):
        self.ledger=ledger;self.active=False
        with ledger._transaction():
            ledger.db.execute('CREATE TABLE IF NOT EXISTS lifecycle(id INTEGER PRIMARY KEY CHECK(id=1),state TEXT NOT NULL)');ledger.db.execute('INSERT OR IGNORE INTO lifecycle VALUES(1,?)',(R.CREATED,));ledger.db.execute('CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, state TEXT NOT NULL, reason TEXT NOT NULL, time TEXT NOT NULL)')
    @property
    def state(self):return R(self.ledger.db.execute('SELECT state FROM lifecycle').fetchone()[0])
    def _set(self,r,reason=''):
        self.ledger.db.execute('UPDATE lifecycle SET state=?',(r,));self.ledger.db.execute('INSERT INTO events(state,reason,time) VALUES(?,?,?)',(r,reason,datetime.now(timezone.utc).isoformat()))
    def ready(self):
        with self.ledger._transaction():
            if self.state!=R.CREATED:raise IntegrityError('Not newly created')
            self._set(R.READY)
    def recover(self):
        if self.active:raise IntegrityError('Cannot recover active work')
        return self._recover_from_audit(self.ledger.audit())
    def _recover_from_audit(self,a):
        # Internal handoff within the same exclusive ledger ownership; never
        # retain a verified audit across runs or across scientific writes.
        if self.active:raise IntegrityError('Cannot recover active work')
        l=self.ledger;bad=bool(a['damaged'] or a['task_errors'] or a['sqlite_integrity']!=['ok'] or a['foreign_key_violations'])
        with l._transaction():
            if bad:self._set(R.ACTION_REQUIRED,'Integrity audit failed')
            else:
                l.db.execute('UPDATE tasks SET state=? WHERE state=?',(T.INTERRUPTED,T.RUNNING))
                if a['running_tasks'] or self.state in (R.RECOVERING,R.RUNNING,R.PAUSING,R.STOPPING,R.ACTION_REQUIRED):self._set(R.INTERRUPTED,'Restart recovery')
        if bad:raise IntegrityError('Confirmed artifacts damaged')
        from prediktor_core.storage.rf_scratch import recover_rf_scratch
        a['rf_scratch_recovery']=recover_rf_scratch(l)
        return a
    def resume(self):
        if self.state not in (R.READY,R.PAUSED,R.STOPPED,R.INTERRUPTED):raise IntegrityError('Explicit recovery required before resume')
        self.recover()
        self._resume_recovered()
    def _resume_recovered(self):
        if self.state not in (R.READY,R.PAUSED,R.STOPPED,R.INTERRUPTED):raise IntegrityError('Explicit recovery required before resume')
        with self.ledger._transaction():self._set(R.RUNNING)
    def _request(self,state):
        with self.ledger._transaction():
            if self.state!=R.RUNNING:raise IntegrityError('Run not active')
            self._set(state)
    def request_pause(self):self._request(R.PAUSING)
    def request_stop(self):self._request(R.STOPPING)
    def should_stop(self):return self.state!=R.RUNNING
    def settle(self):
        with self.ledger._transaction():
            if self.ledger.db.execute("SELECT 1 FROM tasks WHERE state='RUNNING'").fetchone():raise IntegrityError('Tasks still active')
            if self.state==R.PAUSING:self._set(R.PAUSED)
            elif self.state==R.STOPPING:self._set(R.STOPPED)
    def run_task(self,t,work):
        l=self.ledger
        if self.active:raise IntegrityError('Nested durable tasks forbidden')
        if l.task(t)['state']==T.TERMINAL:return l.confirmed(t)
        if self.should_stop():self.settle();raise SafeInterruption('Dispatch stopped')
        l.start(t);self.active=True
        try:
            out=work(l.confirmed(t,checkpoint=True),lambda md,src:l.checkpoint(t,md,src),self.should_stop)
            if not isinstance(out,Outcome):raise IntegrityError('Missing outcome')
            v=l.complete(t,out.status,valid=out.valid,metadata=out.metadata,sources=out.sources)
        except BaseException as exc:
            if l.task(t)['state']==T.RUNNING:l.interrupt(t)
            if isinstance(exc,SafeInterruption) and self.state in (R.PAUSING,R.STOPPING):self.settle()
            else:
                with l._transaction():self._set(R.ACTION_REQUIRED if isinstance(exc,IntegrityError) else R.INTERRUPTED,str(exc))
            raise
        finally:self.active=False
        if self.should_stop():self.settle()
        return v
    def finish(self,*,failure=None):
        a=self.ledger.audit()
        if a['damaged'] or a['task_errors'] or a['sqlite_integrity']!=['ok'] or a['foreign_key_violations']:raise IntegrityError('Final audit failed')
        with self.ledger._transaction():
            r=list(self.ledger.db.execute('SELECT state,valid,outcome FROM tasks'))
            if self.state!=R.RUNNING or not r or any(x['state']!=T.TERMINAL for x in r):raise IntegrityError('Unfinished registered tasks')
            for row in self.ledger.db.execute('SELECT identity FROM tasks'):
                t=TaskId(**json.loads(row['identity']))
                if t.stage in ('ensemble_plan','sensitivity_plan'):
                    plan=self.ledger.confirmed(t).metadata
                    scenario=t.scenario
                    if t.stage=='ensemble_plan' and 'allocation_methodology' in plan:
                        from prediktor_core.ensemble.execution import endpoint_methodology
                        if plan['allocation_methodology']!=endpoint_methodology() or self.ledger.manifest().get('allocation_methodology')!=plan['allocation_methodology']:raise IntegrityError('Endpoint plan methodology differs')
                        scenario=plan['allocation_methodology']['protocol']
                    for b in (range(1,plan['B']+1) if t.stage=='ensemble_plan' else plan['ids']):
                        for y in plan['years']:
                            if self.ledger.task(TaskId(t.run,t.phase,'flus',b,y,scenario=scenario))['state']!=T.TERMINAL:raise IntegrityError('Unfinished planned ensemble')
            if failure is not None:self._set(R.FAILED,failure)
            else:
                # A valid fallback or an unstable NPI estimate is usable, but
                # not warning-free. This does not alter any numerical result.
                warnings={'COMPLETED_WITH_DEVIATION','NPI_WITH_WARNING','FALLBACK','COMPLETED_WITH_WARNINGS'}
                self._set(R.COMPLETED_WITH_WARNINGS if any(not x['valid'] or x['outcome'] in warnings for x in r) else R.COMPLETED)


def artifact_path(l,v,name):
    for f in l.version(v.id).files:
        if f['name']==name:return l.root/f['path']
    raise IntegrityError('Missing confirmed artifact')
