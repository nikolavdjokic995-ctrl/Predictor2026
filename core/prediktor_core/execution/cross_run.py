"""Explicit, trusted local source for immutable cross-run reuse.
Only whitelisted successful units with identical scientific keys are imported.
Destination parents and provenance are recorded in its own ledger.
"""
from dataclasses import asdict
import json, platform, sys
from importlib.metadata import version
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.statuses import TaskStatus as T
from prediktor_core.execution.identity import TaskId
from prediktor_core.inputs.identity import file_identity

STAGES=frozenset(('ctmc_fit','pilot','bootstrap','rf_samples','rf_folds',
    'rf_encoder_fold','rf_fold_model','rf_final_model','rf_permutation',
    'rf_suitability_segment','flus','npi'))

def environment_identity():
    return {'core':NUMERICAL_VERSION,'python':sys.version,'platform':platform.platform(),
            'machine':platform.machine(), 'libraries':{n:version(n) for n in
            ('numpy','scipy','scikit-learn','optuna','joblib','rasterio','pyproj')}}

class CrossRunReuse:
    def __init__(self,source):
        self.source=source
        from prediktor_core.execution.compatibility import require_compatible_producer
        require_compatible_producer(source.manifest())
        if "allocation_methodology" in source.manifest():raise IntegrityError("Experimental allocation methodology is not admitted for cross-run reuse")
        if "rf_methodology" in source.manifest():raise IntegrityError("Experimental RF methodology is not admitted for cross-run reuse")
        if 'm11_plan_digest' in source.manifest():
            from .plan_v2 import read_frozen_plan
            read_frozen_plan(source)
        if source.manifest().get('environment')!=environment_identity():
            raise IntegrityError('Incompatible reuse source environment')
        state=source.db.execute('SELECT state FROM lifecycle').fetchone()
        if not state or state[0] not in ('COMPLETED','COMPLETED_WITH_WARNINGS'):
            raise IntegrityError('Reuse source must be completed')
        audit=source.audit()
        if audit['damaged'] or audit['task_errors'] or audit['running_tasks'] or audit['sqlite_integrity']!=['ok'] or audit['foreign_key_violations']:
            raise IntegrityError('Reuse source failed integrity audit')
        self.entries={}
        for row in source.db.execute("SELECT identity,cache_key FROM tasks WHERE state='TERMINAL' AND valid=1"):
            t=TaskId(**json.loads(row['identity']))
            if t.stage in STAGES:self.entries[(self._identity(t),row['cache_key'])]=t

    @staticmethod
    def _identity(t):
        return (t.phase,t.stage,t.realization,t.year,t.scenario,t.variant)

    def candidate(self,t,key):
        old=self.entries.get((self._identity(t),key))
        return None if old is None else self.source.confirmed(old)

    def try_import(self,dest,t,key,*,allow_npi=False):
        if t.stage not in STAGES or (t.stage=='npi' and not allow_npi):return False
        row=dest.task(t)
        if row['state']!=T.PENDING or row['checkpoint']:return False
        old=self.entries.get((self._identity(t),key))
        if old is None or any(dest.task(p)['state']!=T.TERMINAL for p in dest.parents(t)):return False
        source=self.source;v=source.confirmed(old);r=source.task(old)
        if not v or not r['valid'] or r['cache_key']!=key:raise IntegrityError('Reuse source changed')
        sources={f['name']:source.root/f['path'] for f in v.files}
        expected={f['name']:{k:f[k] for k in ('sha256','size_bytes')} for f in v.files}
        def verify(name,path):
            if asdict(file_identity(path))!=expected[name]:raise IntegrityError('Reused artifact checksum mismatch')
        provenance={'source_root':str(source.root),'source_run':source.run,'source_manifest_digest':source.manifest_digest,'source_task':old.key,'source_version':v.id,'source_version_digest':v.digest,'cache_key':key}
        dest.start(t)
        dest.complete(t,r['outcome'],valid=True,metadata=v.metadata,sources=sources,verify=verify,provenance=provenance)
        return True
