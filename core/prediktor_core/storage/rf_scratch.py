"""Owned temporary RF staging, never touching published objects or runtimes.

Only a controller holding its ledger writer lock may clean up after a successful
integrity audit. Old unmarked staging directories deliberately remain untouched.
"""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import re
import shutil

_MARKER='.predictor-rf-scratch.json'
_PATTERN=re.compile(r'rf-owned-stage-[a-z0-9_]{8}')


def _record(ledger, folder):
    return {'schema':1,'run':ledger.run,'manifest_digest':ledger.manifest_digest,'folder':folder.name}


def _plain(path):
    return not path.is_symlink() and not getattr(path,'is_junction',lambda:False)()


@contextmanager
def owned_rf_stage(ledger):
    with TemporaryDirectory(dir=ledger.root,prefix='rf-owned-stage-') as name:
        folder=Path(name)
        with (folder/_MARKER).open('x',encoding='utf-8') as f:
            json.dump(_record(ledger,folder),f,sort_keys=True);f.flush();os.fsync(f.fileno())
        # A marker alone is not permission to consume an artifact. Register
        # only the currently live local stage under this writer's ownership.
        ledger._live_rf_stages.add(folder)
        try:yield folder
        finally:ledger._live_rf_stages.discard(folder)


def transferable_rf_artifact(ledger, task, name, source):
    """Only consume files explicitly owned by a live selected-model stage.

    Unmarked, stale, linked, external and reuse-source artifacts use ordinary
    copy publication. No existing confirmed path is eligible for transfer.
    """
    if task.stage not in ('rf_fold_model','rf_final_model') or ledger._lock is None:
        return False
    source=Path(source)
    if not source.is_absolute() or not source.is_file() or not _plain(source) or source.resolve()!=source:
        return False
    for stage in ledger._live_rf_stages:
        if stage.parent!=ledger.root or not _plain(stage):continue
        if source.name!=name:continue
        if name=='rf.joblib' and source.parent==stage:pass
        elif re.fullmatch(r'[0-9]{8}\.joblib',name) and source.parent==stage/'groups' and _plain(source.parent):pass
        else:continue
        marker=stage/_MARKER
        try:
            if (_plain(marker) and marker.is_file() and marker.stat().st_size<=4096
                and json.loads(marker.read_text(encoding='utf-8'))==_record(ledger,stage)
                and source.stat().st_nlink==1 and source.stat().st_dev==ledger.root.stat().st_dev):
                return True
        except (OSError,ValueError):pass
    return False


def recover_rf_scratch(ledger):
    """Called exclusively from audited, inactive lifecycle recovery.

    Fail closed on uncertain ownership, links/junctions, invalid contents or
    OS refusal. Cleanup failure must not discard confirmed scientific results.
    """
    if ledger._lock is None or ledger.db is None:
        raise RuntimeError('RF scratch cleanup requires ledger writer ownership')
    removed=[];retained=[]
    for folder in sorted(ledger.root.glob('rf-owned-stage-*')):
        try:
            marker=folder/_MARKER
            if (not _PATTERN.fullmatch(folder.name) or not _plain(folder) or
                not folder.is_dir() or folder.resolve().parent!=ledger.root or
                not _plain(marker) or not marker.is_file() or marker.stat().st_size>4096 or
                json.loads(marker.read_text(encoding='utf-8'))!=_record(ledger,folder)):
                retained.append(folder.name);continue
            # A valid owned stage has only ordinary files and directories.
            # Never follow links, junctions or special filesystem objects.
            safe=True
            def fail_walk(exc):raise exc
            for parent,dirs,files in os.walk(folder,followlinks=False,onerror=fail_walk):
                for name in dirs+files:
                    p=Path(parent)/name
                    if not _plain(p) or not (p.is_file() or p.is_dir()):safe=False
                if not safe:break
            if not safe:retained.append(folder.name);continue
            shutil.rmtree(folder);removed.append(folder.name)
        except (OSError,ValueError):retained.append(folder.name)
    return {'removed':removed,'retained':retained}
