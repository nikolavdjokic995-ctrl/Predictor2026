"""Read-only local GeoTIFF verification via Rasterio (GDAL) and PyProj.
No warp, rasterization, interpolation, scaling, or writes to source datasets.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from prediktor_core.common.types import GridSpec, immutable_array, I64
from prediktor_core.common.exceptions import (InputVerificationError, GridMismatchError,
    InvalidClassError, IntegrityError, MissingDataError)
from .identity import file_identity, configuration_digest

@dataclass(frozen=True, slots=True, eq=False)
class RasterData:
    path: str
    band: int
    grid: GridSpec
    values: np.ndarray
    valid: np.ndarray
    files: tuple[tuple[str, str, int], ...]
    dtype: str
    nodata: str | None
    identity_root: str | None = None

    def metadata(self):
        path=self.path; files=self.files
        if self.identity_root is not None:
            root=Path(self.identity_root)
            path=Path(path).relative_to(root).as_posix()
            files=tuple(sorted((Path(p).relative_to(root).as_posix(),h,n) for p,h,n in files))
        return {'path': path, 'band': self.band, 'dtype': self.dtype,
                'nodata': self.nodata, 'files': [dict(path=p, sha256=h, size_bytes=n) for p,h,n in files],
                'identity': configuration_digest([self.band, files]),
                'valid_cells': int(self.valid.sum()), 'invalid_cells': int(self.valid.size-self.valid.sum())}


def _backend():
    try:
        import rasterio
        from pyproj import CRS
    except ImportError as e:
        raise InputVerificationError('Install raster backend: pip install "prediktor-core[raster]"') from e
    return rasterio, CRS


def _metric_crs(wkt):
    _, CRS = _backend()
    try: crs = CRS.from_wkt(wkt)
    except Exception as e: raise GridMismatchError('Invalid CRS definition') from e
    if not crs.is_projected or len(crs.axis_info) != 2 or any(a.unit_conversion_factor != 1.0 for a in crs.axis_info):
        raise GridMismatchError('Expected two-dimensional projected CRS in metres')
    return crs


def require_same_grid(reference, candidate):
    if not reference.same_geometry(candidate):
        raise GridMismatchError('Grid dimensions or geotransform differ; prepare rasters externally')
    if not _metric_crs(reference.crs_wkt).equals(_metric_crs(candidate.crs_wkt), ignore_axis_order=True):
        raise GridMismatchError('CRS differs; prepare rasters externally')


def _identities(paths):
    out=[]
    for path in sorted(set(str(Path(p).resolve()) for p in paths)):
        f=file_identity(path); out.append((path,f.sha256,f.size_bytes))
    return tuple(out)


def read_raster(path, band=1, *, reference=None, categorical=False):
    rasterio, _ = _backend()
    path = Path(path).resolve()
    if type(band) is not int or band < 1: raise InputVerificationError('Invalid raster band')
    if not path.is_file(): raise MissingDataError(f'Missing local raster: {path}')
    try:
        # Read-only dataset access; existing PAM metadata and masks are included.
        with rasterio.open(path, mode='r') as ds:
            if ds.driver != 'GTiff': raise InputVerificationError(f'Expected local GeoTIFF: {path}')
            if band > ds.count: raise InputVerificationError(f'Band {band} absent: {path}')
            if ds.crs is None: raise GridMismatchError(f'No CRS: {path}')
            if ds.gcps[0] or ds.rpcs is not None: raise GridMismatchError(f'GCP/RPC geometry not supported: {path}')
            wkt=ds.crs.to_wkt(); _metric_crs(wkt)
            gt=ds.transform.to_gdal()
            grid=GridSpec(ds.height,ds.width,gt,wkt,gt[1])
            if reference is not None: require_same_grid(reference, grid)
            if ds.scales[band-1] != 1.0 or ds.offsets[band-1] != 0.0:
                raise InputVerificationError(f'Nonidentity scale/offset; prepare physical values externally: {path}')
            # The GDAL file list covers external masks, PAM metadata, overviews etc.
            paths=[str(path), *ds.files]; before=_identities(paths)
            a=ds.read(band); valid=ds.read_masks(band)!=0
            nd=ds.nodatavals[band-1]
            if a.dtype.kind not in 'iuf': raise InputVerificationError(f'Unsupported raster dtype: {a.dtype}')
            valid &= np.isfinite(a)
            # Combine explicit NoData with GDAL masks (a .msk may override NoData).
            if nd is not None and np.isfinite(nd):
                # Rasterio exposes some Int64 nodata as doubles. Do not guess at ambiguous sentinels.
                if a.dtype.kind in 'iu' and abs(nd) >= 2**53:
                    raise InputVerificationError(f'Int64 NoData outside exact binary64 range; use an explicit mask: {path}')
                valid &= a != (int(nd) if a.dtype.kind in 'iu' else nd)
            if categorical:
                if a.dtype.kind not in 'iu': raise InvalidClassError(f'Categorical raster must use integer dtype: {path}')
                if a.dtype.kind == 'u' and np.any(a[valid]>I64.max): raise InvalidClassError(f'Code outside signed Int64: {path}')
            after=_identities([str(path), *ds.files])
            if before != after: raise IntegrityError(f'Raster or sidecar changed during reading: {path}')
    except (rasterio.errors.RasterioError, OSError) as e:
        raise InputVerificationError(f'Cannot read {path}: {e}') from e
    return RasterData(str(path),band,grid,immutable_array(a),immutable_array(valid),before,str(a.dtype),None if nd is None else repr(nd))
