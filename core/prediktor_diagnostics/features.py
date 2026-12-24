"""Predictors derived from one LULC map (the origin map of a fold or projection).

They need no external data, so they work for any user and any study area, and
they cannot leak information from the future as long as the map of the origin
year is used. Classes outside the valid domain are unknown; distances near the
domain boundary are therefore upper bounds (reported in the metadata).
"""
import numpy as np
from scipy import ndimage


def _disk(radius_cells):
    k = int(radius_cells)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return ((xx ** 2 + yy ** 2) <= k * k).astype(np.float64)


def lulc_features(lulc, mask, codes, *, cell_size, radius_m=1000.0, distance=True, share=True, edge=True, boundary=True):
    """Return (names, stack[F,H,W] float32 with NaN outside mask, metadata).

    distance: Euclidean distance (m) to the nearest valid cell of each class.
              A class absent from the map gets the domain diagonal (a constant),
              listed in metadata['absent_codes'].
    share:    share of each class among valid cells inside a circle of radius_m.
    edge:     distance (m) to the nearest cell of a different valid class.
    boundary: distance (m) to the edge of the valid domain.
    """
    a = np.asarray(lulc); m = np.asarray(mask)
    if a.shape != m.shape or m.dtype != bool or a.dtype.kind not in 'iu':
        raise ValueError('Expected integer map and boolean mask of the same shape')
    if not np.isfinite(cell_size) or cell_size <= 0 or radius_m < cell_size:
        raise ValueError('Invalid cell_size or radius_m')
    codes = [int(c) for c in codes]
    if len(set(codes)) != len(codes):
        raise ValueError('Duplicate class codes')
    unknown = sorted(set(np.unique(a[m]).tolist()) - set(codes))
    if unknown:
        raise ValueError(f'Map contains codes missing from the registry: {unknown}')
    H, W = a.shape
    diag = float(np.hypot(H, W) * cell_size)
    names, layers, absent = [], [], []
    fp = _disk(round(radius_m / cell_size)) if share else None
    nvalid = ndimage.convolve(m.astype(np.float64), fp, mode='constant') if share else None
    for c in codes:
        cls = m & (a == c)
        if distance:
            if cls.any():
                d = ndimage.distance_transform_edt(~cls) * cell_size
            else:
                d = np.full((H, W), diag); absent.append(c)
            names.append(f'dist_class_{c}_m'); layers.append(d)
        if share:
            s = ndimage.convolve(cls.astype(np.float64), fp, mode='constant') / np.maximum(nvalid, 1.0)
            names.append(f'share_class_{c}_r{int(radius_m)}m'); layers.append(s)
    if edge:
        e = np.zeros((H, W), bool)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            src = np.zeros((H, W), bool); nb = np.full((H, W), -1, np.int64)
            ys = slice(max(dy, 0), H + min(dy, 0)); xs = slice(max(dx, 0), W + min(dx, 0))
            yt = slice(max(-dy, 0), H + min(-dy, 0)); xt = slice(max(-dx, 0), W + min(-dx, 0))
            nb[yt, xt] = np.where(m[ys, xs], a[ys, xs], -1)
            e |= m & (nb != -1) & (nb != a)
        names.append('dist_class_edge_m'); layers.append(ndimage.distance_transform_edt(~e) * cell_size if e.any() else np.full((H, W), diag))
    if boundary:
        # pad with invalid cells so the raster edge also counts as domain boundary
        names.append('dist_domain_boundary_m'); layers.append(ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * cell_size)
    stack = np.stack(layers).astype(np.float32)
    stack[:, ~m] = np.nan
    meta = {'cell_size': float(cell_size), 'radius_m': float(radius_m), 'absent_codes': absent, 'absent_fill_m': diag,
            'domain_note': 'Classes outside the valid domain are unknown; distances near the boundary are upper bounds.'}
    return names, stack, meta
