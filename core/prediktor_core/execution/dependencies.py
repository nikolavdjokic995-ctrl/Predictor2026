"""Explicit local DAG identities. Standalone numerical APIs need not have a controller."""
import json
from .identity import TaskId


def existing(ledger, *tasks):
    """Return only registered identities, in canonical order."""
    return tuple(t for t in sorted(set(tasks), key=lambda t:t.key)
                 if ledger.db.execute('SELECT 1 FROM tasks WHERE key=?',(t.key,)).fetchone())


def phase_tasks(ledger, phase, stages, *, scenario='reference', year=None):
    """Query stage identities; no artifact reads and no mutation."""
    stages=set(stages)
    rows=ledger.db.execute("SELECT identity FROM tasks WHERE json_extract(identity,'$.phase')=? AND json_extract(identity,'$.scenario')=?",(phase,scenario))
    result=[]
    for row in rows:
        t=TaskId(**json.loads(row[0]))
        if t.stage in stages and (year is None or t.year==year):result.append(t)
    return tuple(sorted(result,key=lambda t:t.key))
