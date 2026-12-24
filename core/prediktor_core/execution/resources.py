"""Technical worker estimates; never change scientific parameters."""
from dataclasses import dataclass
from pathlib import Path
import os,math,psutil
from prediktor_core.common.exceptions import ResourceError

@dataclass(frozen=True)
class Available:
    cpus:int
    memory_bytes:int


def available_resources():
    p=psutil.Process()
    try:cpu=len(p.cpu_affinity())
    except (AttributeError,NotImplementedError,psutil.Error):cpu=os.cpu_count() or 1
    mem=int(psutil.virtual_memory().available)
    # Visible cgroup v2 limits, including ancestors of current cgroup.
    root=Path('/sys/fs/cgroup')
    try:
        rel=next(x.split(':',2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'));d=root/rel.lstrip('/')
        if not d.is_dir():d=root
        for group in (d,*[x for x in d.parents if x==root or root in x.parents]):
            try:
                q,t=(group/'cpu.max').read_text().split()
                if q!='max':cpu=min(cpu,max(1,int(q)//int(t)))
                limit=(group/'memory.max').read_text().strip()
                if limit!='max':mem=min(mem,max(0,int(limit)-int((group/'memory.current').read_text())))
            except (OSError,ValueError):pass
    except (OSError,StopIteration):pass
    return Available(max(1,cpu),mem)

@dataclass(frozen=True)
class WorkerBudget:
    worker_bytes:int
    memory_budget:int|None=None
    shared_bytes:int=0
    controller_bytes:int=0
    max_workers:int|None=None
    headroom_bytes:int=0
    def __post_init__(self):
        for k in ('worker_bytes','memory_budget','shared_bytes','controller_bytes','max_workers','headroom_bytes'):
            x=getattr(self,k)
            if x is None and k in ('memory_budget','max_workers'):continue
            if type(x) is not int or x<0 or (k in ('worker_bytes','max_workers') and not x):raise ResourceError('Invalid budget')
        if self.memory_budget is None and (self.shared_bytes or self.controller_bytes):raise ResourceError('Automatic memory budget already excludes resident allocations')


def plan_workers(budget,n,available=None):
    if type(n) is not int or n<0:raise ResourceError('Invalid task count')
    a=available or available_resources();cpu=max(1,a.cpus-1)
    if budget.max_workers is not None:cpu=min(cpu,budget.max_workers)
    mem=a.memory_bytes if budget.memory_budget is None else min(a.memory_bytes,budget.memory_budget-budget.shared_bytes-budget.controller_bytes)
    w=min(cpu,n,max(0,mem-budget.headroom_bytes)//budget.worker_bytes)
    if n and not w:raise ResourceError('Insufficient memory for one worker')
    return w


def peak_rss():
    p=psutil.Process();r=p.memory_info()
    if os.name=='nt':return max(r.rss,getattr(r,'peak_wset',r.rss))
    import resource,sys
    return max(r.rss,int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024))


def budget_from_profile(report,safety_factor=1.25,**kwargs):
    if not math.isfinite(safety_factor) or safety_factor<1 or not report.peaks:raise ResourceError('Invalid measured profile')
    return WorkerBudget(math.ceil(max(report.peaks.values())*safety_factor),**kwargs)


def estimate_ensemble_storage(cells,classes,planned,horizons,map_itemsize,*,snapshot_every=100):
    """Uncompressed payload estimate, not a filesystem guarantee.

    Includes immutable count snapshots and scratch for one active horizon
    (summary + two MC prefixes). Excludes RF, inputs, TIFF overhead, FLUS
    checkpoints, database and filesystem allocation; reserve separately.
    """
    values=(cells,classes,planned,horizons,map_itemsize,snapshot_every)
    if any(type(x) is not int or x<1 for x in values) or map_itemsize not in (1,2,4,8):raise ResourceError('Invalid storage estimate')
    width=2 if planned<=65535 else 4 if planned<=2**32-1 else 8
    c=cells*classes*width;products=8*cells*(classes+5)
    out={'confirmed_maps_payload':cells*planned*horizons*map_itemsize,'count_payload':c,'spatial_products_payload':products,'snapshot_payload_upper':c*((planned+snapshot_every-1)//snapshot_every)*horizons,'mc_scratch_payload':3*c+2*products}
    out['total_payload_estimate']=sum(out.values());return out

@dataclass(frozen=True)
class AutoBudget:
    """Opt-in measured spawn budget; first real job doubles as a probe.

    The initial estimate is a dispatch guard, not an OS memory limit. Peaks
    are full process RSS (including mapped pages); conservative by design.
    """
    initial_worker_bytes:int=512*1024**2
    safety_factor:float=1.5
    max_workers:int|None=None
    headroom_bytes:int=128*1024**2
    wave_tasks_per_worker:int=4
    reuse_workers:bool=False  # Experimental API opt-in; default remains reference scheduler.
    inline_fit_max_seconds:float|None=None  # Experimental CTMC-only measured switch; disabled by default.
    projection_cache_entries:int=0  # Experimental per-batch exact projection reuse.
    registration_batch_size:int=1  # Experimental pending identity registration only.
    fit_dispatch_batch_size:int=1  # Experimental: CTMC fits only; number of fits per IPC message.
    metadata_commit_batch_size:int=1  # Metadata-only pilot and fit publication.
    inline_batch_target_seconds:float|None=None  # Estimate total remaining work before choosing spawn.
    packed_flus_groups:bool=False  # Experimental exact group construction.
    def __post_init__(self):
        if type(self.metadata_commit_batch_size) is not int or not 1<=self.metadata_commit_batch_size<=128:
            raise ResourceError('Invalid metadata commit batch size (1..128)')
        x=self.inline_batch_target_seconds
        if x is not None and (isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0):raise ResourceError('Invalid inline batch target')
        if type(self.packed_flus_groups) is not bool:raise ResourceError('Invalid packed FLUS option')
        if type(self.fit_dispatch_batch_size) is not int or not 1<=self.fit_dispatch_batch_size<=16:
            raise ResourceError('Invalid fit dispatch batch size (1..16)')
        if type(self.registration_batch_size) is not int or not 1<=self.registration_batch_size<=128:
            raise ResourceError('Invalid registration batch size (1..128)')
        if type(self.projection_cache_entries) is not int or not 0<=self.projection_cache_entries<=64:
            raise ResourceError('Invalid projection cache capacity (0..64)')
        WorkerBudget(self.initial_worker_bytes,max_workers=self.max_workers,headroom_bytes=self.headroom_bytes)
        if isinstance(self.safety_factor,bool) or not isinstance(self.safety_factor,(float,int)) or not math.isfinite(self.safety_factor) or self.safety_factor<1:
            raise ResourceError('Invalid automatic safety factor')
        x=self.inline_fit_max_seconds
        if x is not None and (isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0):
            raise ResourceError('Invalid inline fit threshold')
        if type(self.reuse_workers) is not bool:raise ResourceError('Invalid reuse_workers option')
        if type(self.wave_tasks_per_worker) is not int or self.wave_tasks_per_worker<1:
            raise ResourceError('Invalid wave size')


def experimental_r10a9_budget(*,max_workers=None):
    """Explicit development preset; not the production or detached GUI default.

    Conservative opt-ins only. Projection reuse and RF prefix reuse remain
    excluded pending representative benefit and full TPE trajectory tests.
    """
    return AutoBudget(max_workers=max_workers,reuse_workers=True,
                      inline_fit_max_seconds=.05,wave_tasks_per_worker=8,
                      registration_batch_size=32,fit_dispatch_batch_size=8,
                      metadata_commit_batch_size=32,inline_batch_target_seconds=15.,
                      packed_flus_groups=True)


def check_disk_space(path,estimate,*,reserve_bytes=0,free_bytes=None):
    """Check a full uncompressed payload estimate plus a caller reserve.

    This is deliberately a preflight estimate, not a quota or guarantee.
    No deletion, compression or scientific changes are triggered.
    """
    import shutil
    required=estimate.get('total_payload_estimate')
    if type(required) is not int or required<0 or type(reserve_bytes) is not int or reserve_bytes<0:
        raise ResourceError('Invalid disk estimate')
    free=shutil.disk_usage(path).free if free_bytes is None else free_bytes
    if type(free) is not int or free<0:raise ResourceError('Invalid free space')
    result={'payload_bytes':required,'reserve_bytes':reserve_bytes,'free_bytes':free,'required_bytes':required+reserve_bytes,'sufficient':free>=required+reserve_bytes}
    if not result['sufficient']:raise ResourceError(f"Estimated disk requirement {required+reserve_bytes} bytes exceeds free space {free} bytes")
    return result
