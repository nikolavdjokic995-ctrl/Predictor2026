"""Screening diagnostics of a historical categorical LULC series.

The warnings are heuristic screening flags with explicit, documented
thresholds. They are not statistical tests, they do not prove that a map is
wrong, and they never change the data. Their job is to tell a user, before a
long calibration, that the series may violate the assumptions of a stationary
CTMC (constant rates) or contain map revisions rather than land change.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage

STRUCT8 = np.ones((3, 3), dtype=int)


@dataclass(frozen=True)
class Thresholds:
    # max/min compound annual change rate between intervals
    rate_ratio: float = 3.0
    # share of first-step changes that return to the original class (A-B-A)
    reversal_share: float = 0.25
    # largest 8-connected patch of changed cells, as share of the domain
    largest_patch_share: float = 0.005
    # ...and at least this many cells (avoids flags on tiny domains)
    largest_patch_min_cells: int = 100
    # an interval with fewer changed cells than this has little rate information
    min_changes: int = 30
    # patch size used to report the share of changes in large contiguous blocks
    large_patch_cells: int = 25


def _require(maps, mask):
    if len(maps) < 2:
        raise ValueError('At least two dated maps are required')
    m = np.asarray(mask)
    if m.dtype != bool or m.ndim != 2 or not m.any():
        raise ValueError('mask must be a non-empty 2D boolean array')
    years = sorted(int(y) for y in maps)
    if len(set(years)) != len(years):
        raise ValueError('Duplicate years')
    out = {}
    for y in years:
        a = np.asarray(maps[y])
        if a.shape != m.shape or a.dtype.kind not in 'iu':
            raise ValueError(f'Map {y}: expected integer array with mask shape')
        out[y] = a
    return years, out, m


def compound_annual_rate(fraction, years):
    """Annual probability of change that compounds to `fraction` over `years`."""
    f = float(fraction)
    if not 0 <= f < 1 or years <= 0:
        return None
    return 1.0 - (1.0 - f) ** (1.0 / years)


def series_diagnostics(maps, mask, *, thresholds=Thresholds(), top=10):
    """maps: {year: int array of class codes}; mask: common valid domain.

    Returns a JSON-serialisable dict with class counts, per-interval change
    statistics, A-B-A reversal analysis, class exposure and screening warnings.
    """
    years, maps, m = _require(maps, mask)
    n = int(m.sum())
    codes = np.unique(np.concatenate([maps[y][m] for y in years]))
    counts = {str(y): {str(int(c)): int(k) for c, k in zip(*np.unique(maps[y][m], return_counts=True))} for y in years}
    intervals, warnings = [], []
    for y1, y2 in zip(years, years[1:]):
        a, b = maps[y1], maps[y2]
        chg = m & (a != b)
        nchg = int(chg.sum())
        frac = nchg / n
        lab, npatch = ndimage.label(chg, structure=STRUCT8)
        sizes = np.bincount(lab[chg]) [1:] if nchg else np.zeros(0, int)
        pairs = {}
        if nchg:
            ia = np.searchsorted(codes, a[chg]); ib = np.searchsorted(codes, b[chg])
            pc = np.bincount(ia * len(codes) + ib, minlength=len(codes) ** 2)
            order = np.argsort(-pc, kind='stable')[:top]
            pairs = [{'from': int(codes[i // len(codes)]), 'to': int(codes[i % len(codes)]), 'cells': int(pc[i])} for i in order if pc[i] > 0]
        new_codes = sorted(set(np.unique(b[m]).tolist()) - set(np.unique(a[m]).tolist()))
        lost_codes = sorted(set(np.unique(a[m]).tolist()) - set(np.unique(b[m]).tolist()))
        row = {
            'interval': [y1, y2], 'years': y2 - y1, 'changed_cells': nchg, 'changed_fraction': frac,
            'compound_annual_rate': compound_annual_rate(frac, y2 - y1),
            'patches_8conn': int(npatch), 'largest_patch_cells': int(sizes.max()) if len(sizes) else 0,
            'largest_patch_share_of_domain': float(sizes.max() / n) if len(sizes) else 0.0,
            'changes_in_patches_ge_large': int(sizes[sizes >= thresholds.large_patch_cells].sum()) if len(sizes) else 0,
            'top_transitions': pairs, 'codes_new_at_end': [int(c) for c in new_codes], 'codes_lost_at_end': [int(c) for c in lost_codes],
        }
        intervals.append(row)
        if nchg < thresholds.min_changes:
            warnings.append({'code': 'FEW_CHANGES', 'interval': [y1, y2], 'value': nchg,
                             'message': f'Only {nchg} changed cells; little information on rates for this interval.'})
        if row['largest_patch_share_of_domain'] > thresholds.largest_patch_share and row['largest_patch_cells'] >= thresholds.largest_patch_min_cells:
            warnings.append({'code': 'LARGE_CHANGE_PATCH', 'interval': [y1, y2], 'value': row['largest_patch_share_of_domain'],
                             'message': 'A single contiguous block of changed cells is unusually large; check for map revision or reclassification.'})
        if new_codes:
            warnings.append({'code': 'NEW_CLASS', 'interval': [y1, y2], 'value': [int(c) for c in new_codes],
                             'message': 'Classes appear that were absent at the start of the interval; a stationary model has no direct exposure for them.'})
    rates = [r['compound_annual_rate'] for r in intervals if r['compound_annual_rate'] is not None]
    pos = [r for r in rates if r > 0]
    ratio = (max(pos) / min(pos)) if len(pos) >= 2 else None
    if ratio is not None and ratio > thresholds.rate_ratio:
        warnings.append({'code': 'RATE_INSTABILITY', 'value': ratio,
                         'message': f'Annual change rate differs {ratio:.1f}x between intervals; a stationary CTMC may misestimate quantities.'})
    reversals = []
    for y1, y2, y3 in zip(years, years[1:], years[2:]):
        a, b, c = maps[y1], maps[y2], maps[y3]
        first = m & (a != b)
        nf = int(first.sum())
        rev = int((first & (c == a)).sum()); keep = int((first & (c == b)).sum())
        share = rev / nf if nf else None
        reversals.append({'years': [y1, y2, y3], 'first_step_changes': nf, 'reverted_A_B_A': rev, 'retained_A_B_B': keep,
                          'third_class': nf - rev - keep, 'reversal_share': share})
        if share is not None and share > thresholds.reversal_share and nf >= thresholds.min_changes:
            warnings.append({'code': 'HIGH_REVERSAL', 'years': [y1, y2, y3], 'value': share,
                             'message': 'Many changes return to the original class; possible classification noise.'})
    origins = years[:-1]
    origin_codes = set(np.unique(np.concatenate([maps[y][m] for y in origins])).tolist())
    no_exposure = sorted(set(codes.tolist()) - origin_codes)
    if no_exposure:
        warnings.append({'code': 'NO_INITIAL_EXPOSURE', 'value': [int(c) for c in no_exposure],
                         'message': 'Classes present only in the last map; their exit rates are not directly observed.'})
    return {
        'years': years, 'domain_cells': n, 'codes': [int(c) for c in codes], 'class_counts': counts,
        'intervals': intervals, 'rate_ratio_max_min': ratio, 'reversals': reversals,
        'codes_without_initial_exposure': [int(c) for c in no_exposure],
        'warnings': warnings, 'thresholds': asdict(thresholds),
        'note': 'Screening heuristics only; not statistical tests and not proof of map error.',
    }
