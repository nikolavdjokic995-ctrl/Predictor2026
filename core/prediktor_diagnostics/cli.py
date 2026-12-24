"""Diagnostics report for a schema 2.0 project.

python -m prediktor_diagnostics PROJECT.json NEW_OUTPUT_DIR [--hindcast] [--regions REGION_RASTER]
                                 [--report-only YEAR ...] [--seeds 1 2 3]

Reads the historical LULC rasters exactly as declared (no resampling, no
repair). Grids must already be identical; otherwise the report stops with the
alignment table. Writes diagnostics_report.json and diagnostics_summary.txt.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import rasterio
from prediktor_core.execution.admission import load_execution_project
from . import DIAGNOSTICS_PROTOCOL, __version__
from .series import series_diagnostics
from .leakage import temporal_leakage, summarize as leak_summary
from .hindcast import expanding_folds, run_hindcast


def _read(config, rec):
    p = config.resolve_path(rec['path']); b = rec.get('band', 1)
    with rasterio.open(p) as d:
        a = d.read(b); m = d.read_masks(b) > 0
        g = {'crs': d.crs.to_string() if d.crs else None, 'shape': list(d.shape), 'transform': list(d.transform)[:6], 'res': list(d.res)}
    if a.dtype.kind not in 'iu': raise SystemExit(f'{p}: LULC must be integer typed')
    return a.astype(np.int64), m, g, hashlib.sha256(Path(p).read_bytes()).hexdigest(), str(p)


def alignment(grids):
    ref = grids[0]; rows = []
    for g in grids:
        tol = 1e-3 * max(abs(ref['res'][0]), 1.0)
        ok = g['crs'] == ref['crs'] and g['shape'] == ref['shape'] and max(abs(x - y) for x, y in zip(g['transform'], ref['transform'])) <= tol
        rows.append({**g, 'aligned_with_first': bool(ok)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog='prediktor_diagnostics')
    ap.add_argument('project'); ap.add_argument('out')
    ap.add_argument('--hindcast', action='store_true'); ap.add_argument('--regions')
    ap.add_argument('--report-only', type=int, nargs='*', default=[]); ap.add_argument('--seeds', type=int, nargs='*', default=[1, 2, 3])
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()): raise SystemExit('Output directory must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    config = load_execution_project(a.project); d = config.to_dict()
    recs = sorted(d['historical_lulc'], key=lambda r: r['year'])
    data = {r['year']: _read(config, r) for r in recs}
    al = alignment([v[2] for v in data.values()])
    report = {'protocol': DIAGNOSTICS_PROTOCOL, 'tool_version': __version__, 'project': str(Path(a.project).resolve()),
              'project_digest': config.digest, 'inputs': {str(y): {'path': v[4], 'sha256': v[3]} for y, v in data.items()},
              'alignment': al}
    if not all(r['aligned_with_first'] for r in al):
        report['status'] = 'GRID_MISMATCH'
        (out / 'diagnostics_report.json').write_text(json.dumps(report, indent=1)); print('GRID_MISMATCH'); return 2
    mask = np.logical_and.reduce([v[1] for v in data.values()])
    maps = {y: v[0] for y, v in data.items()}
    report['series'] = series_diagnostics(maps, mask)
    findings = temporal_leakage(d); report['leakage'] = {'findings': findings, 'counts': leak_summary(findings)}
    if a.hindcast:
        regions = None
        if a.regions:
            with rasterio.open(a.regions) as r:
                g = {'crs': r.crs.to_string() if r.crs else None, 'shape': list(r.shape), 'transform': list(r.transform)[:6], 'res': list(r.res)}
                if not alignment([al[0], g])[1]['aligned_with_first']: raise SystemExit('Region raster grid differs from LULC grid')
                regions = r.read(1)
        folds = expanding_folds(list(maps), report_only=a.report_only)
        res = run_hindcast(lambda y: maps[y], mask, folds, out / 'hindcast', cell_size=abs(al[0]['res'][0]), regions=regions, random_seeds=tuple(a.seeds))
        report['hindcast_summary'] = res['summary']
    report['status'] = 'COMPLETE'
    (out / 'diagnostics_report.json').write_text(json.dumps(report, indent=1))
    (out / 'diagnostics_summary.txt').write_text(text_summary(report))
    print(text_summary(report)); return 0


def text_summary(r):
    s = r['series']; L = [f"Predictor2026 diagnostics ({r['protocol']})", f"Domain cells: {s['domain_cells']}  years: {s['years']}", '', 'Change per interval:']
    for i in s['intervals']:
        L.append(f"  {i['interval'][0]}-{i['interval'][1]}: {i['changed_cells']} cells ({100 * i['changed_fraction']:.2f}%), "
                 f"annual {100 * (i['compound_annual_rate'] or 0):.3f}%/yr, largest patch {i['largest_patch_cells']}")
    L.append('');L.append('Warnings:' if s['warnings'] else 'Warnings: none')
    for w in s['warnings']: L.append(f"  [{w['code']}] {w['message']}")
    lk = r['leakage']; L.append(''); L.append(f"Temporal leakage: {lk['counts']}")
    for f in lk['findings']:
        if f['severity'] != 'info': L.append(f"  [{f['severity']}] {f['subject']}: {f['message']}")
    for f in r.get('hindcast_summary', []):
        L.append(''); L.append(f"Hindcast {f['fold']} ({f['role']}): observed changes {f['observed_changes']}, CTMC quota {f['ctmc_quota_changes']}")
        for k, m in f['models'].items():
            L.append(f"  {k:22s} FoM {0 if m['FoM'] is None else m['FoM']:.3f}  Qdis {m['quantity_disagreement']:.4f}  beats persistence at block sizes {m['beats_persistence_blocks']}")
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    sys.exit(main())
