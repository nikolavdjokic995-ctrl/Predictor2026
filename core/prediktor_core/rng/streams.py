"""Reference RNG namespace v1 (O-03). Address RAW 64-bit draws, not distribution draws."""
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import struct
import numpy as np
from prediktor_core.common.constants import MASTER_SEED, RNG_SCHEMA_VERSION

class Phase(IntEnum):
    VALIDATION = 1
    FINAL = 2
    DEVELOPMENT = 3
    SHARED = 4

class Mechanism(IntEnum):
    RF_FOLDS = 101
    TPE = 102
    RF_TRAIN = 103
    PERMUTATION = 104
    PILOT_NBB = 201
    MAIN_NBB = 202
    QUOTA_TIE = 203
    CARS = 301
    ROULETTE = 302
    THRESHOLD = 303
    FGDC = 304
    FGDC_CORRECTIVE = 305
    MODAL_TIE = 401


def _u64(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) < 2**64:
        raise ValueError('RNG key components must be unsigned 64-bit integers')
    return int(value)

def _words(value):
    v = _u64(value)
    return (v & 0xffffffff, v >> 32)

@dataclass(frozen=True, slots=True)
class StreamKey:
    phase: Phase
    mechanism: Mechanism
    realization: int = 0
    year: int = 0
    iteration: int = 0
    experiment: int = 0
    extra: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.phase, Phase) or not isinstance(self.mechanism, Mechanism): raise ValueError('Explicit enum required')
        for a in ('realization','year','iteration','experiment'):
            object.__setattr__(self, a, _u64(getattr(self, a)))
        object.__setattr__(self, 'extra', tuple(_u64(v) for v in self.extra))

    def spawn_key(self):
        fields = (self.realization, self.year, self.iteration, self.experiment, *self.extra)
        return (RNG_SCHEMA_VERSION, int(self.mechanism)//100, int(self.phase), int(self.mechanism), len(self.extra), *(w for v in fields for w in _words(v)))

    def bit_generator(self):
        return np.random.PCG64(np.random.SeedSequence(MASTER_SEED, spawn_key=self.spawn_key()))

    def generator(self): return np.random.Generator(self.bit_generator())

    def seed32(self):
        return int(np.random.SeedSequence(MASTER_SEED, spawn_key=self.spawn_key()).generate_state(1, dtype=np.uint32)[0])


def raw_at(key, offset, count=1):
    offset, count = _u64(offset), _u64(count)
    if offset + count > 2**64: raise ValueError('Raw range exceeds namespace address limit')
    bg = key.bit_generator(); bg.advance(offset)
    return bg.random_raw(count)

def uniform_at(key, offset, count=1):
    return (raw_at(key, offset, count) >> np.uint64(11)).astype(np.float64) * 2.0**-53

def cell_offset(row, col, ncols, *, k=None, K=None):
    row,col,ncols = map(_u64, (row,col,ncols))
    if ncols == 0 or col >= ncols: raise ValueError('Invalid global raster column')
    p = row*ncols+col
    if (k is None) != (K is None): raise ValueError('Both k and K required for class offset')
    if k is not None:
        k,K = _u64(k),_u64(K)
        if k >= K: raise ValueError('Invalid class index')
        p = p*K+k
    return _u64(p)


def modal_tie(phase, year, cell, candidates):
    """Uniform among sorted unique canonical indices; per-cell rejection stream."""
    c = tuple(sorted(_u64(x) for x in candidates))
    if not c or len(set(c)) != len(c): raise ValueError('Nonempty unique candidates required')
    if len(c) == 1: return c[0]
    key = StreamKey(phase, Mechanism.MODAL_TIE, year=year, extra=(_u64(cell),))
    bg = key.bit_generator(); m = len(c); limit = (2**64//m)*m
    while True:
        x = int(bg.random_raw())
        if x < limit: return c[x % m]


def quota_permutation(registry):
    """Same class codes => same tie permutation across phase, horizon and scenario."""
    h = hashlib.sha256(b''.join(struct.pack('<q', c) for c in registry.codes)).digest()
    extra = struct.unpack('<4Q', h)
    key = StreamKey(Phase.SHARED, Mechanism.QUOTA_TIE, extra=extra)
    return key.generator().permutation(registry.size)
