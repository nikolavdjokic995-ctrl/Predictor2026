"""Predictor2026 - regression check of a runtime against the validated reference (Toplica, project Toplica_FINAL).

1. In QGIS run Model check and Projection on Toplica_FINAL/project.json (default settings).
2. Run this script with the plugin's built-in Python (or double-click tools/Proveri_reprodukciju.bat):
     runtime\\python313\\python.exe tools\\regression_check.py <folder that holds model_check and projection>
It compares every number of the model check, every class quota and every cell of the projection maps
with REFERENCE_Toplica_1.5.json and writes regression_result.json next to the results.
Only reading: nothing is changed.
"""
import sys, json, hashlib
from pathlib import Path


def pixel_hash(tif):
    import rasterio, numpy as np
    with rasterio.open(tif) as r:
        a = r.read(1); return ['sha256:' + hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(), str(a.dtype), list(a.shape)]


def collect(results):
    results = Path(results)
    if results.name.lower() in ('model_check', 'projection', 'sensitivity'): results = results.parent  # a dragged step folder: use the results folder
    chk = sorted(results.rglob('M14_check_report.json'), key=lambda p: p.stat().st_mtime); prj = sorted(results.rglob('M14_project_report.json'), key=lambda p: p.stat().st_mtime)
    if not chk or not prj: raise SystemExit(f'M14_check_report.json and M14_project_report.json not found under {results}')
    c = json.loads(chk[-1].read_text(encoding='utf-8')); p = json.loads(prj[-1].read_text(encoding='utf-8'))
    out = {'check': {f['fold']: {k: f.get(k) for k in ('config', 'quota_changes', 'observed_changes', 'K1_auc', 'K2_FoM', 'K2_FoM_random', 'K3_qd',
                                                       'K3_qd_persistence', 'K4_ratio', 'K1_pass', 'K2_pass', 'K3_pass', 'K4_pass')} for f in c['folds']},
           'coverage90': c['summary'].get('envelope_coverage_90'),
           'projection': {str(t['target']): {'quota_changes': t['quota_changes'], 'total_change_90': t['total_change_90'],
                                             'classes': {str(k['code']): k['quota'] for k in t['classes']}} for t in p['targets_out']},
           'config': p.get('config'), 'maps': {}}
    for t in out['projection']:
        for kind in ('projection', 'change_suitability'):
            f = sorted(prj[-1].parent.glob(f'M14_{kind}_{t}.tif'))
            if f: out['maps'][f'{kind}_{t}'] = pixel_hash(f[0])
    return out


def compare(ref, new, tol=1e-9):
    diffs = []
    def walk(a, b, path):
        if isinstance(a, dict):
            for k in a:
                if k not in b: diffs.append(f'{path}/{k}: missing'); continue
                walk(a[k], b[k], f'{path}/{k}')
        elif isinstance(a, list) and a and isinstance(a[0], (int, float)) and not isinstance(a[0], bool):
            if len(a) != len(b) or any(abs(x - y) > tol * max(1, abs(x)) for x, y in zip(a, b)): diffs.append(f'{path}: {a} vs {b}')
        elif isinstance(a, float):
            if b is None or abs(a - b) > tol * max(1, abs(a)): diffs.append(f'{path}: {a} vs {b}')
        elif a != b: diffs.append(f'{path}: {a} vs {b}')
    walk(ref, new, ''); return diffs


if __name__ == '__main__':
    if sys.argv[1] == '--make-reference':
        ref = collect(sys.argv[2]); Path(sys.argv[3]).write_text(json.dumps(ref, indent=1), encoding='utf-8'); print('reference written'); sys.exit(0)
    here = Path(__file__).resolve().parent
    ref = json.loads((here / 'REFERENCE_Toplica_1.5.json').read_text(encoding='utf-8'))
    new = collect(sys.argv[1]); d = compare(ref, new)
    import platform, numpy, scipy, sklearn, rasterio
    res = {'status': 'IDENTICAL' if not d else 'DIFFERENT', 'differences': d, 'python': sys.version, 'executable': sys.executable,
           'platform': platform.platform(), 'numpy': numpy.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
           'rasterio': rasterio.__version__, 'gdal': rasterio.__gdal_version__}
    Path(sys.argv[1], 'regression_result.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1)); sys.exit(0 if not d else 1)
