"""Read-only, best-effort technical view of the atomically saved TPE journal.

No journal is created or modified; checksum validation is not scientific replay.
Missing, corrupt, or transiently inaccessible data never produces a guessed count.
"""
import json
from pathlib import Path
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.common.exceptions import IntegrityError
from .snapshot_io import read_snapshot


def journal_progress(root, phase, profile):
    if phase not in ('validation', 'final'):
        return None
    try:
        planned = profile['tpe_trials']
        if type(planned) is not int or planned <= 0:
            return None
        path = Path(root)/'Internal'/f'{phase}-tpe.json'
        doc = json.loads(read_snapshot(path))
        state = doc['state']
        if doc['sha256'] != configuration_digest(state) or state['schema'] != 2:
            return None
        trials = state['trials']; pending = state['pending']
        if not isinstance(trials, list) or len(trials) > planned:
            return None
        if any(type(row['trial']) is not int or row['trial'] != i for i, row in enumerate(trials)):
            return None
        if pending is not None and (type(pending['trial']) is not int or pending['trial'] != len(trials) or len(trials) >= planned):
            return None
        return {'completed': len(trials), 'planned': planned,
                'pending': None if pending is None else pending['trial']+1}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IntegrityError):
        return None
