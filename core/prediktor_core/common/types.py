"""Pure data contracts, not GDAL/CRS verification. Internal indices use -1 outside mask."""
from dataclasses import dataclass
from numbers import Integral, Real
import math
import numpy as np
from .exceptions import GridMismatchError, InvalidClassError, InvariantViolationError

I64 = np.iinfo(np.int64)

def integer(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise InvariantViolationError(f"{label}: expected integer")
    return int(value)

def immutable_array(a):
    """Owned immutable snapshot, backed by immutable bytes (not just write=False)."""
    a = np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)

@dataclass(frozen=True, slots=True)
class GridSpec:
    rows: int
    cols: int
    geotransform: tuple[float, ...]
    crs_wkt: str
    cell_size_m: float

    def __post_init__(self):
        r, c = integer(self.rows, 'rows'), integer(self.cols, 'cols')
        if r <= 0 or c <= 0 or r*c > I64.max:
            raise GridMismatchError('Invalid grid dimensions or global ID range')
        if not isinstance(self.crs_wkt, str) or not self.crs_wkt.strip():
            raise GridMismatchError('CRS definition is required; semantic verification is M1')
        gt = tuple(self.geotransform)
        if len(gt) != 6 or any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in gt):
            raise GridMismatchError('Expected six finite geotransform coefficients')
        if isinstance(self.cell_size_m, bool) or not isinstance(self.cell_size_m, Real):
            raise GridMismatchError('Invalid cell size')
        d = float(self.cell_size_m)
        if not math.isfinite(d) or d <= 0 or not math.isfinite(d*d) or d*d == 0:
            raise GridMismatchError('Invalid cell size/area')
        # Strict reference grid: north-up square cells; rotated grids explicitly deferred.
        if tuple(gt[1:3]) != (d, 0.0) or tuple(gt[4:6]) != (0.0, -d):
            raise GridMismatchError('Foundation supports north-up square geometry only; no transformation')
        object.__setattr__(self, 'rows', r); object.__setattr__(self, 'cols', c)
        object.__setattr__(self, 'geotransform', tuple(float(x) for x in gt))
        object.__setattr__(self, 'cell_size_m', d)

    @property
    def shape(self): return self.rows, self.cols
    @property
    def cells(self): return self.rows*self.cols
    @property
    def cell_area_m2(self): return self.cell_size_m**2
    def same_geometry(self, other):
        """Geometry only: never implies semantic CRS equivalence."""
        return self.shape == other.shape and self.geotransform == other.geotransform

@dataclass(frozen=True, slots=True)
class ClassRegistry:
    codes: tuple[int, ...]
    names: tuple[str | None, ...] = ()

    def __post_init__(self):
        try: codes = tuple(integer(x, 'class code') for x in self.codes)
        except InvariantViolationError as e: raise InvalidClassError(str(e)) from e
        if not codes or len(set(codes)) != len(codes) or any(x < I64.min or x > I64.max for x in codes):
            raise InvalidClassError('Codes must be unique nonempty signed Int64 integers')
        names = tuple(self.names) if self.names else (None,)*len(codes)
        if len(names) != len(codes) or any(n is not None and not isinstance(n, str) for n in names):
            raise InvalidClassError('Names must correspond to class codes')
        pairs = sorted(zip(codes, names))
        object.__setattr__(self, 'codes', tuple(c for c,_ in pairs))
        object.__setattr__(self, 'names', tuple(n for _,n in pairs))

    @property
    def size(self): return len(self.codes)

    @staticmethod
    def _masked_integers(values, mask):
        a = np.asarray(values)
        if a.dtype.kind not in 'iu': raise InvalidClassError('Categorical arrays must be integer typed')
        m = np.ones(a.shape, dtype=bool) if mask is None else np.asarray(mask)
        if m.dtype != bool or m.shape != a.shape: raise InvalidClassError('Invalid boolean mask')
        valid = a[m]
        if valid.dtype.kind == 'u' and np.any(valid > I64.max): raise InvalidClassError('Code exceeds signed Int64')
        return a, m, valid.astype(np.int64, copy=False)

    def encode(self, values, mask=None):
        a, m, v = self._masked_integers(values, mask)
        codes = np.asarray(self.codes, dtype=np.int64)
        idx = np.searchsorted(codes, v)
        if np.any(idx >= self.size) or np.any(codes[idx] != v):
            raise InvalidClassError('Unknown class on valid domain')
        out = np.full(a.shape, -1, dtype=np.int64); out[m] = idx
        return out

    def decode(self, indices, mask=None, *, nodata=None):
        a, m, v = self._masked_integers(indices, mask)
        if np.any(v < 0) or np.any(v >= self.size): raise InvalidClassError('Unknown internal class index')
        if not m.all():
            try: nd = integer(nodata, 'explicit output NoData')
            except InvariantViolationError as e: raise InvalidClassError(str(e)) from e
            if nd in self.codes or not I64.min <= nd <= I64.max: raise InvalidClassError('NoData collides with class or exceeds Int64')
        else: nd = 0
        out = np.full(a.shape, nd, dtype=np.int64); out[m] = np.asarray(self.codes, dtype=np.int64)[v]
        return out

@dataclass(frozen=True, slots=True, eq=False)
class DomainSpec:
    grid: GridSpec
    calibration_mask: np.ndarray
    simulation_mask: np.ndarray

    def __post_init__(self):
        for attr in ('calibration_mask','simulation_mask'):
            a = np.asarray(getattr(self, attr))
            if a.dtype != bool or a.shape != self.grid.shape or not a.any():
                raise InvariantViolationError(f'{attr}: expected nonempty boolean mask on grid')
            object.__setattr__(self, attr, immutable_array(a))

    @property
    def n_cal(self): return int(np.count_nonzero(self.calibration_mask))
    @property
    def n_sim(self): return int(np.count_nonzero(self.simulation_mask))

    def evaluation_mask(self, observed_valid):
        """Postprediction only; may legitimately be empty."""
        a = np.asarray(observed_valid)
        if a.dtype != bool or a.shape != self.grid.shape: raise InvariantViolationError('Invalid observation mask')
        return immutable_array(self.simulation_mask & a)

@dataclass(frozen=True, slots=True)
class RasterSpec:
    """Metadata contract; construction alone does not verify a raster."""
    raster_id: str
    path: str
    role: str
    band: int
    grid: GridSpec
    dtype: str
    sha256: str
    year: int | None = None
    available_year: int | None = None
    nodata: int | float | None = None

    def __post_init__(self):
        import re
        if not isinstance(self.raster_id, str) or not self.raster_id.strip() or not isinstance(self.path, str) or not self.path.strip():
            raise InvariantViolationError('Raster identity and path required')
        if self.role not in ('lulc','predictor','constraint','zone'):
            raise InvariantViolationError('Unknown raster role')
        if integer(self.band, 'band') < 1 or not isinstance(self.grid, GridSpec):
            raise InvariantViolationError('Invalid raster band or grid contract')
        if not isinstance(self.sha256, str) or not re.fullmatch('[0-9a-f]{64}', self.sha256):
            raise InvariantViolationError('Expected lowercase SHA-256')
        try: dt = np.dtype(self.dtype)
        except (ValueError, TypeError) as e: raise InvariantViolationError('Invalid raster dtype') from e
        if dt.kind not in 'iuf': raise InvariantViolationError('Expected real numeric raster dtype')
        for y in (self.year,self.available_year):
            if y is not None and not 1 <= integer(y,'year') <= 9999: raise InvariantViolationError('Invalid year')
