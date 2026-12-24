"""Read-only durable status without importing scientific execution modules."""
from pathlib import Path
import json, sqlite3
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.inputs.identity import configuration_digest


class LedgerInitializing(IntegrityError):
    """A read snapshot predates publication of the lifecycle table."""

def read_status(workdir):
    p=Path(workdir).resolve()/'Internal'/'Database'/'ledger.sqlite3'
    if not p.is_file():raise IntegrityError('Ledger not found')
    db=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
    try:
        from .progress import snapshot
        db.execute('BEGIN')
        # Ledger creation and Lifecycle initialization are separate commits.
        # Observe schema and state in the same read transaction, never a
        # mutable precheck on a different connection.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lifecycle'").fetchone():
            raise LedgerInitializing('Ledger lifecycle not initialized')
        row=db.execute('SELECT state FROM lifecycle WHERE id=1').fetchone()
        if row is None:raise IntegrityError('Ledger lifecycle state missing')
        state=row[0];counts=dict(db.execute('SELECT state,count(*) FROM tasks GROUP BY state'));progress=snapshot(db,state)
        out={'state':state,'registered_task_counts':counts,'ETA':progress['ETA'],'progress':progress}
        raw,digest=db.execute('SELECT manifest,digest FROM run_info').fetchone()
        manifest=json.loads(raw)
        if configuration_digest(manifest)!=digest:raise IntegrityError('Ledger manifest invalid')
        active=progress.get('active')
        out['rf_strategy']='m12-ledger' if 'rf_methodology' in manifest else 'reference'
        from .ctmc_policy import solver_from_manifest
        out['ctmc_solver']=solver_from_manifest(manifest)
        out['allocation_strategy']=manifest.get('allocation_methodology',{}).get('protocol','reference')
        out['methodology_mode']='M1.2-T' if out['allocation_strategy']!='reference' else ('M1.2-RF' if out['rf_strategy']=='m12-ledger' else 'M1.1')
        if out['rf_strategy']=='m12-ledger':
            count=db.execute("SELECT count(*) FROM tasks WHERE state='TERMINAL' AND valid=1 AND json_extract(identity,'$.stage')='rf_screening_fold' AND json_extract(identity,'$.phase')='validation'").fetchone()[0]
            planned=285; finalized=False
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='progress_rf_screening_plan'").fetchone():
                plan=db.execute("SELECT tasks FROM progress_rf_screening_plan WHERE phase='validation'").fetchone()
                if plan is not None:planned=int(plan[0]);finalized=True
            progress['rf_screening']={'completed':count,'planned':planned,'plan_finalized':finalized}
        if out['rf_strategy']=='reference' and active and active['group']=='rf':
            from .tpe_status import journal_progress
            tpe=journal_progress(Path(workdir).resolve(),active['phase'],manifest.get('profile',{}))
            if tpe is not None:progress['tpe']=tpe
        if 'validation_source' in manifest:out['validation_source']=manifest['validation_source']
        if 'm11_plan_digest' in manifest:
            from .plan_v2 import read_plan_snapshot
            out['execution_plan']=read_plan_snapshot(db,manifest)
            out['sensitivity_status']=[{'phase':t['phase'],'analysis':t['scenario'],'task_state':state,'outcome':outcome,'valid':None if valid is None else bool(valid)} for ident,state,outcome,valid in db.execute("SELECT identity,state,outcome,valid FROM tasks WHERE json_extract(identity,'$.stage')='sensitivity_batch_summary' ORDER BY identity") for t in (json.loads(ident),)]
        return out
    finally:db.close()
