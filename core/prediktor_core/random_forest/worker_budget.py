"""Experimental RF thread admission using caller-supplied memory estimates.

No scientific configuration or durable identity changes. Select an explicit
worker count before opening a TPE journal; keep that count on resume. This
is an admission estimate, not a hard memory cap or throughput optimizer.
"""
from dataclasses import dataclass
from prediktor_core.common.exceptions import ResourceError
from prediktor_core.execution.resources import Available, available_resources


@dataclass(frozen=True)
class RFWorkerBudget:
    fixed_bytes: int
    bytes_per_thread: int
    max_workers: int | None = None
    memory_reserve_bytes: int = 512 * 1024**2
    cpu_reserve: int = 1

    def __post_init__(self):
        for name in ('fixed_bytes', 'bytes_per_thread', 'max_workers',
                     'memory_reserve_bytes', 'cpu_reserve'):
            value = getattr(self, name)
            if name == 'max_workers' and value is None:
                continue
            minimum = 1 if name in ('bytes_per_thread', 'max_workers') else 0
            if type(value) is not int or value < minimum:
                raise ResourceError(f'Invalid RF worker budget: {name}')


@dataclass(frozen=True)
class RFWorkerPlan:
    workers: int
    estimated_additional_bytes: int
    available: Available
    cpu_limit: int
    memory_limit: int


def plan_rf_workers(budget: RFWorkerBudget, *, available: Available | None = None,
                    resume_workers: int | None = None) -> RFWorkerPlan:
    """Budget only *additional* allocations beyond currently resident memory.

    Fixed estimate includes model, validation and other concurrently retained
    allocations. Thread estimate covers extra scratch per active training thread.
    Use measured conservative inputs for the actual workload. No automatic
    downshift on resume: doing so would alter existing journal/artifact keys.
    """
    a = available if available is not None else available_resources()
    if (type(a.cpus) is not int or a.cpus < 1 or
            type(a.memory_bytes) is not int or a.memory_bytes < 0):
        raise ResourceError('Invalid available resources')
    cpu = max(1, a.cpus - budget.cpu_reserve)
    if budget.max_workers is not None:
        cpu = min(cpu, budget.max_workers)
    mem = max(0, a.memory_bytes - budget.memory_reserve_bytes - budget.fixed_bytes) // budget.bytes_per_thread
    admitted = min(cpu, mem)
    if not admitted:
        raise ResourceError('Insufficient estimated memory for one RF worker')
    if resume_workers is not None:
        if type(resume_workers) is not int or resume_workers < 1:
            raise ResourceError('Invalid saved RF worker count')
        if resume_workers > admitted:
            raise ResourceError('Saved RF worker count exceeds current budget; resume deferred')
        admitted = resume_workers
    return RFWorkerPlan(admitted, budget.fixed_bytes + admitted * budget.bytes_per_thread,
                        a, cpu, mem)
