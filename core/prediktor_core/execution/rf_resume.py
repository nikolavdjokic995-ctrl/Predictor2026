"""Read-only early admission guard; controller still verifies full manifest."""
from pathlib import Path
from contextlib import closing
import json, sqlite3
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.random_forest.m12_screening import protocol_identity
from prediktor_core.execution.compatibility import require_compatible_producer

def check_resume_strategy(root,strategy,allocation_strategy="reference",ctmc_solver="reference"):
    path=Path(root).resolve()/'Internal/Database/ledger.sqlite3'
    if not path.is_file():raise IntegrityError('Resume requires an existing run ledger')
    try:
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
            raw,digest=db.execute('SELECT manifest,digest FROM run_info').fetchone()
        m=json.loads(raw)
    except (sqlite3.Error,ValueError,TypeError) as exc:raise IntegrityError('Cannot verify resume methodology') from exc
    if configuration_digest(m)!=digest:raise IntegrityError('Run manifest invalid')
    require_compatible_producer(m)
    from .ctmc_policy import solver_from_manifest
    if solver_from_manifest(m)!=ctmc_solver:raise IntegrityError("Run CTMC solver differs; choose original solver or create a new run")
    expected=protocol_identity() if strategy=='m12-ledger' else None
    if m.get('rf_methodology')!=expected:raise IntegrityError('Run RF methodology differs; choose original strategy or create a new run')
    from prediktor_core.ensemble.execution import endpoint_methodology
    expected_allocation=None if allocation_strategy=='reference' else endpoint_methodology()
    if m.get('allocation_methodology')!=expected_allocation:raise IntegrityError('Run allocation methodology differs; choose original strategy or create a new run')
