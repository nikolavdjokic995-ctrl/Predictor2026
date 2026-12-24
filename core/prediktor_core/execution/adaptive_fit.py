"""Experimental inline CTMC-fit scheduling, never used for FLUS or by default.

Measure actual, committed work rather than duplicate calibration probes. A slow
fit switches the remaining jobs to the existing bounded spawn scheduler.
"""
from dataclasses import replace
from threading import Event
from time import monotonic
import multiprocessing as mp
import os
from threadpoolctl import threadpool_limits
from prediktor_core.common.exceptions import ResourceError
from .parallel import PoolReport, run_pool
from .resources import WorkerBudget, plan_workers, available_resources, peak_rss


def run_adaptive_fits(jobs, worker, data, budget, *, prepare, commit, poll, prepare_many=None):
    if mp.current_process().name != 'MainProcess':
        raise ResourceError('Nested adaptive execution forbidden')
    jobs = tuple(jobs)
    started = monotonic()
    if not jobs:
        return PoolReport(0, 0, 0, 0, False, 0., {})
    done = 0
    peaks = {}
    waves = []
    stopped = False
    slow = False
    stop = Event()
    fit_elapsed = 0.
    switch_reason = None
    guard = WorkerBudget(budget.initial_worker_bytes, max_workers=1,
                         headroom_bytes=budget.headroom_bytes)
    # The same native thread cap as spawned fits. Restore before spawning.
    with threadpool_limits(limits=1):
        while done < len(jobs):
            if poll():
                stopped = True
                break
            available = available_resources()
            plan_workers(guard, 1, available)
            job = jobs[done]
            payload = prepare(job)
            t = monotonic()
            value = worker(data, payload, stop)
            elapsed = monotonic() - t
            fit_elapsed += elapsed
            rss = peak_rss()
            peaks[os.getpid()] = max(peaks.get(os.getpid(), 0), rss)
            commit(job, value)
            done += 1
            # A single slow actual fit is a conservative switch trigger. No
            # return to inline in this batch; no scientific result discarded.
            if elapsed > budget.inline_fit_max_seconds:
                slow = True
                switch_reason = 'single_fit'
                break
            # Small individual fits can still form a substantial total batch.
            # Probe only real work, and keep a conservative minimum estimated
            # saving to cover spawn overhead; admission caps remain authoritative.
            if (budget.inline_batch_target_seconds is not None and done>=16
                    and (len(jobs)-done)*fit_elapsed/done>=budget.inline_batch_target_seconds):
                from math import ceil
                estimate=max(budget.initial_worker_bytes,ceil(max(peaks.values())*budget.safety_factor))
                try:
                    w=plan_workers(WorkerBudget(estimate,max_workers=budget.max_workers,headroom_bytes=budget.headroom_bytes),len(jobs)-done,available)
                except ResourceError:w=1
                if w>1:
                    slow=True;switch_reason='estimated_batch_work';break
    if done:
        waves.append({'mode': 'inline_fit', 'workers': 1, 'planned': done,
                      'completed': done, 'seconds': monotonic()-started,
                      'switch_to_spawn': slow and done < len(jobs),
                      'threshold_seconds': budget.inline_fit_max_seconds,
                      'switch_reason': switch_reason, 'measured_fit_seconds':fit_elapsed,
                      'peak_rss_bytes': peaks[os.getpid()]})
    sent = done
    workers = int(done > 0)
    if not stopped and poll():
        stopped = True
    if not stopped and done < len(jobs):
        # Existing adaptive admission remains authoritative for spawned workers;
        # parent RSS is already charged in the fresh resource measurement.
        r = run_pool(jobs[done:], worker, data,
                     replace(budget, inline_fit_max_seconds=None),
                     prepare=prepare, commit=commit, poll=poll,
                     fit_group=budget.fit_dispatch_batch_size,
                     **({} if prepare_many is None else {"prepare_many":prepare_many}))
        sent += r.dispatched
        done += r.completed
        workers = max(workers, r.workers)
        stopped = r.stopped
        for pid, rss in r.peaks.items():
            peaks[pid] = max(peaks.get(pid, 0), rss)
        waves.extend({'mode': 'spawn', **w} for w in r.waves)
    return PoolReport(len(jobs), workers, sent, done, stopped,
                      monotonic()-started, peaks, tuple(waves))
