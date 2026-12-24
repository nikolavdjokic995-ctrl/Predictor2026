"""Byte identity only. M1 must identify any GDAL sidecars and virtual datasets."""
from pathlib import Path
import hashlib
import json
import os
from dataclasses import dataclass
from prediktor_core.common.exceptions import IntegrityError

@dataclass(frozen=True, slots=True)
class FileIdentity:
    sha256: str
    size_bytes: int

def _stat_snapshots_match(before, opened, closed, after, *, windows):
    """Check identity and stability without mixing Windows ctime semantics.

    Windows CPython stat(path) may expose creation time as ctime while
    fstat(fd) exposes metadata change time. Compare ctime within each API,
    and compare all shared identity fields across all four snapshots.
    See CPython issue #157671. POSIX retains the original strict check.
    """
    snapshots = (before, opened, closed, after)
    def shared(s):
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if not all(shared(s) == shared(before) for s in snapshots):
        return False
    if not windows:
        return all(s.st_ctime_ns == before.st_ctime_ns for s in snapshots)
    birth = [getattr(s, 'st_birthtime_ns', None) for s in snapshots]
    return (before.st_ctime_ns == after.st_ctime_ns
            and opened.st_ctime_ns == closed.st_ctime_ns
            and all(x == birth[0] for x in birth))


def file_identity(path, chunk_bytes=1024*1024):
    if type(chunk_bytes) is not int or chunk_bytes <= 0: raise ValueError('chunk_bytes must be positive integer')
    p = Path(path)
    try:
        before = p.stat()
        if not p.is_file(): raise IntegrityError(f'Not a regular file: {p}')
        h = hashlib.sha256(); n = 0
        with p.open('rb') as f:
            opened = os.fstat(f.fileno())
            for chunk in iter(lambda: f.read(chunk_bytes), b''):
                n += len(chunk); h.update(chunk)
            closed = os.fstat(f.fileno())
        after = p.stat()
    except OSError as e: raise IntegrityError(f'Cannot read {p}: {e}') from e
    if not _stat_snapshots_match(before, opened, closed, after, windows=os.name == 'nt') or n != before.st_size:
        raise IntegrityError(f'File changed during hashing: {p}')
    return FileIdentity(h.hexdigest(), n)

def canonical_json_bytes(value):
    """Versioned Python JSON convention, not cross-language RFC 8785 canonicalization."""
    try:
        return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(',', ':')).encode('ascii')
    except (TypeError, ValueError) as e: raise IntegrityError(f'Cannot serialize identity: {e}') from e

def configuration_digest(value):
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()
