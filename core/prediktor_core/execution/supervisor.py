"""Lightweight detached parent. Record actual OS worker exit independently of Python.

No scientific imports. Samples are technical, not scientific, and are lower
bounds on peaks between samples. The worker alone owns its scientific ledger.
"""
from pathlib import Path
import os
import subprocess  # nosec
import sys
import time
import traceback
import psutil
from .ipc import atomic_json
from .process_launch import background_options


def worker_command(directory):
    return [sys.executable, '-X', 'faulthandler', '-u', '-m',
            'prediktor_core.execution.service', str(directory), '--supervised']


def sample(pid, stats):
    """Include the venv redirector and descendants, when accessible."""
    try:
        parent = psutil.Process(pid)
        processes = [parent] + parent.children(recursive=True)
    except psutil.Error:
        processes = []
    rss = private = count = private_count = 0
    for process in processes:
        try:
            mem = process.memory_info()
        except psutil.Error:
            continue
        count += 1
        rss += mem.rss
        if hasattr(mem, 'private'):
            private += mem.private
            private_count += 1
    stats['samples'] += 1
    stats['sampled_at'] = time.time()
    stats['current_tree_rss_bytes'] = rss
    stats['current_tree_private_bytes'] = private if count and private_count == count else None
    stats['current_process_count'] = count
    stats['peak_tree_rss_bytes'] = max(stats['peak_tree_rss_bytes'], rss)
    if count and private_count == count:
        stats['peak_tree_private_bytes'] = max(stats['peak_tree_private_bytes'] or 0, private)
    stats['peak_process_count'] = max(stats['peak_process_count'], count)
    available = psutil.virtual_memory().available
    stats['current_system_available_bytes'] = available
    previous = stats['min_system_available_bytes']
    stats['min_system_available_bytes'] = available if previous is None else min(previous, available)


def supervise(directory):
    d = Path(directory).resolve()
    atomic_json(d/'supervisor.json', {'pid': os.getpid(), 'created': psutil.Process().create_time()})
    stats = {'samples': 0, 'peak_tree_rss_bytes': 0, 'peak_tree_private_bytes': None,
             'peak_process_count': 0, 'min_system_available_bytes': None, 'started': time.time(), 'sample_interval_s': 1}
    print('Predictor supervisor started; pid='+str(os.getpid()), file=sys.stderr, flush=True)
    try:
        proc = subprocess.Popen(worker_command(d), stdin=subprocess.DEVNULL, stdout=1, stderr=2, close_fds=True, **background_options())  # nosec
    except Exception:
        traceback.print_exc()
        atomic_json(d/'exit.json', {'code': -1, 'source': 'supervisor_spawn_error'})
        return 1
    # Record the Popen PID even when Python uses an intermediate venv launcher.
    try:
        atomic_json(d/'worker_launcher.json', {'pid': proc.pid, 'created': psutil.Process(proc.pid).create_time()})
    except psutil.Error:
        pass
    while True:
        try:
            sample(proc.pid, stats)
            atomic_json(d/'diagnostics.json', stats)
        except (OSError, psutil.Error):
            traceback.print_exc()  # telemetry failure must not terminate the worker
        try:
            code = proc.wait(timeout=1)
            break
        except subprocess.TimeoutExpired:
            pass
    # The OS exit is authoritative for technical termination; the SQLite
    # lifecycle remains authoritative for confirmed scientific outcomes.
    atomic_json(d/'exit.json', {'code': code, 'source': 'os_wait', 'ended': time.time()})
    stats['ended'] = time.time()
    try:
        atomic_json(d/'diagnostics.json', stats)
    except OSError:
        traceback.print_exc()
    print('Predictor worker OS exit code: '+str(code), file=sys.stderr, flush=True)
    return 0 if code == 0 else 1


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit('Expected private IPC job directory')
    return supervise(args[0])


if __name__ == '__main__':
    raise SystemExit(main())
