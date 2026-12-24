"""Opt-in resource admission. Estimates are not hard OS quotas.

The caller supplies conservative additional allocations for the RF workload
and non-ensemble disk payload. No scientific parameters are adjusted.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json, sqlite3, time
from contextlib import closing
from prediktor_core.common.exceptions import ResourceError, IntegrityError
from prediktor_core.random_forest.worker_budget import RFWorkerBudget, plan_rf_workers
from .resources import check_disk_space


@dataclass(frozen=True)
class LargeDomainResources:
    rf: RFWorkerBudget
    additional_phase_disk_bytes: int
    disk_reserve_bytes: int = 512 * 1024**2
    rf_node_percent: int | None = None
    rf_tree_batch_size: int | None = None
    grouped_sensitivity: bool = False
    staged_disk: tuple = ()  # (phase, RF, pilot, predictor alternative, spatial alternative)

    def __post_init__(self):
        if self.rf_node_percent is not None and (type(self.rf_node_percent) is not int or not 1<=self.rf_node_percent<=100):
            raise ResourceError('Invalid RF node occupancy scenario')
        if self.rf_tree_batch_size is not None and (type(self.rf_tree_batch_size) is not int or not 1<=self.rf_tree_batch_size<=32):
            raise ResourceError("Invalid grouped RF tree batch size (1..32)")
        if type(self.grouped_sensitivity) is not bool or (self.grouped_sensitivity and self.rf_tree_batch_size is None):
            raise ResourceError("Grouped sensitivity requires a bounded RF tree group")
        if type(self.staged_disk) is not tuple:raise ResourceError('Invalid staged disk policy')
        phases=set()
        for row in self.staged_disk:
            if (type(row) is not tuple or len(row)!=5 or row[0] not in ('validation','final') or row[0] in phases or any(type(n) is not int or n<0 for n in row[1:])):
                raise ResourceError('Invalid staged disk allowance')
            phases.add(row[0])
        if self.staged_disk and self.rf_tree_batch_size is None:raise ResourceError('Staged disk admission requires grouped RF')
        if not isinstance(self.rf, RFWorkerBudget):
            raise ResourceError('Invalid large-domain RF budget')
        for name in ('additional_phase_disk_bytes', 'disk_reserve_bytes'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ResourceError('Invalid large-domain disk budget: '+name)


    def manifest(self):
        data=asdict(self)
        # Keep the historical manually supplied resource policy schema.
        if self.rf_node_percent is None:del data["rf_node_percent"]
        else:data["workload_estimator"]="r10b8g-v1"
        if self.rf_tree_batch_size is None:del data["rf_tree_batch_size"]
        else:data["workload_estimator"]="r10b11-grouped-v1"
        if not self.grouped_sensitivity:del data["grouped_sensitivity"]
        else:data["workload_estimator"]="r10b11-grouped-sensitivity-v1"
        if not self.staged_disk:del data['staged_disk']
        else:
            data['staged_disk']=[list(row) for row in self.staged_disk]
            data['disk_admission']='staged-v1'
        return data

    def stage_bytes(self,phase,stage):
        if stage not in ('rf','pilot','predictor','spatial'):raise ResourceError('Unknown disk stage')
        for row in self.staged_disk:
            if row[0]==phase:return row[1+('rf','pilot','predictor','spatial').index(stage)]
        raise ResourceError('Missing frozen phase disk allowance')


def saved_resource_manifest(root):
    """Read the frozen selection without creating or migrating a ledger."""
    path=Path(root)/'Internal'/'Database'/'ledger.sqlite3'
    if not path.is_file():raise IntegrityError('Missing ledger for resource resume')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        row=db.execute('SELECT manifest,digest FROM run_info').fetchone()
    if not row:raise IntegrityError('Missing resource resume manifest')
    from prediktor_core.inputs.identity import configuration_digest
    try:m=json.loads(row[0])
    except (TypeError,ValueError) as exc:raise IntegrityError('Invalid resource resume manifest') from exc
    if not isinstance(m,dict) or configuration_digest(m)!=row[1]:raise IntegrityError('Invalid resource resume manifest digest')
    if 'large_domain_resource_policy' not in m:
        raise IntegrityError('Run has no frozen large-domain resource policy')
    return m

def saved_workers(root):
    m=saved_resource_manifest(root)
    w=m.get('rf_execution_policy',{}).get('workers')
    if type(w) is not int or w<1:raise IntegrityError('Invalid frozen RF worker count')
    return w


def saved_group_batch(root):
    """Freeze automatic RF mode/size across resume, never reselect by free RAM."""
    m=saved_resource_manifest(root)
    policy=m['large_domain_resource_policy'];rf=m.get('rf_execution_policy',{})
    batch=policy.get('rf_tree_batch_size')
    if batch is None:
        if rf.get('mode')!='large-domain-rf-v1' or 'tree_batch_size' in rf:raise IntegrityError('Invalid saved RF mode')
    elif type(batch) is not int or not 1<=batch<=32 or rf.get('mode')!='large-domain-grouped-rf-v1' or rf.get('tree_batch_size')!=batch:
        raise IntegrityError('Invalid saved RF group size')
    return batch


class DiskGuard:
    """Check free space at safe controller polls, without deleting any data."""
    def __init__(self,root,reserve_bytes,interval=5):
        self.root=root;self.reserve=reserve_bytes;self.interval=interval;self.next_check=0

    def check(self,*,force=False):
        now=time.monotonic()
        if force or now>=self.next_check:
            result=check_disk_space(self.root,{'total_payload_estimate':0},reserve_bytes=self.reserve)
            self.next_check=now+self.interval
            return result
        return None


def main_weight_payload(rows, cols, n_cal, side, planned, horizons):
    """Conservative weight-only payload bounds, NOT total run requirements.

    Non-overlapping blocks are aligned with the grid origin. The number of
    occupied blocks cannot exceed the geometric grid count or n_cal. For M
    nonnegative integers summing to M, the sum of decimal digit lengths is
    at most 2*M (each length <= 1 + weight). Compact JSON adds at most M+1
    separators/brackets. Pretty diagnostics add indentation, commas and
    line endings (including Windows CRLF). Allow 12*M+16 per weight array.
    Count up to three export copies per horizon (staging, ledger, public).
    Other metadata, RF, raster storage, WAL, filesystem overhead, prior
    damaged/recovered outputs and concurrent processes are NOT included.
    """
    if any(type(x) is not int or x < 1 for x in (rows,cols,n_cal,side,planned,horizons)) or n_cal>rows*cols:
        raise ResourceError('Invalid main weight payload inputs')
    blocks=min(n_cal,((rows+side-1)//side)*((cols+side-1)//side))
    ledger=(3*blocks+2)*planned
    public=(12*blocks+16)*planned
    return {'block_count_upper':blocks,'legacy_retained_weight_bytes_upper':8*blocks*planned,
            'one_weight_array_bytes_upper':8*blocks,'ledger_weight_json_bytes_upper':ledger,
            'one_horizon_weight_json_bytes_upper':public,
            'weight_only_payload_upper':ledger+3*horizons*public,
            'scope':'weight arrays and JSON only; not total RAM or disk, not a quota'}
