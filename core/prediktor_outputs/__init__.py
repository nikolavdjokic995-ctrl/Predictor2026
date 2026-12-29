"""Predictor2026 additional outputs (plugin 1.9).

Runs after a step has finished and only READS what the computation wrote (reports, maps, project): it never changes
quantities, maps or metrics. Files written into the step folder:
  model check : validation_metrics.csv, accuracy_metrics.csv (1.9.1), run_configuration.json
  projection  : transition_matrix_YYYY.csv, change_from_to_YYYY.tif (+ .qml), class_area_summary.csv,
                quantity_coefficients.csv, run_configuration.json
  sensitivity : feature_importance.csv, run_configuration.json
and an extra section at the end of the step's HTML report (versions, predictors, tables, map previews, CTMC ranking, run time).
"""
import csv, json, hashlib, os, platform, sys, time, zlib, struct, base64, html
from pathlib import Path
import numpy as np

MARK_A, MARK_B = '<!-- P26-EXTRA-BEGIN -->', '<!-- P26-EXTRA-END -->'
LULC_COVARIATES = ['same_class_share_1km', 'log1p_distance_to_other_class_m']
FI_METHOD = ('leave-one-predictor-out: the random forest is retrained without the predictor; delta_brier_cv = cross-validated Brier score '
             'without the predictor minus with all predictors (> 0: the predictor improves the location of change)')


# ------------------------------------------------------------------ helpers
def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def _plugin_root():
    return Path(__file__).resolve().parents[2]


def _versions():
    from prediktor_m14 import pipeline as P
    v = {'plugin': '?', 'computation_core': P.VERSION, 'protocol': P.PROTOCOL, 'python': sys.version.split()[0], 'platform': platform.platform()}
    try:
        for line in (_plugin_root() / 'metadata.txt').read_text(encoding='utf-8').splitlines():
            if line.startswith('version='): v['plugin'] = line.split('=', 1)[1].strip()
    except OSError: pass
    for m in ('numpy', 'scipy', 'sklearn', 'rasterio', 'pandas'):
        try: v[m] = __import__(m).__version__
        except Exception: pass  # nosec
    try:
        import rasterio; v['gdal'] = rasterio.__gdal_version__
    except Exception: pass  # nosec
    man = Path(sys.executable).resolve().parent / 'PORTABLE_RUNTIME.json'
    if man.is_file():
        try:
            m = json.loads(man.read_text(encoding='utf-8')); v['runtime'] = {'type': 'built-in portable', 'python': m.get('python'),
                                                                         'embed_zip_sha256': m.get('embed_zip_sha256'), 'packages': len(m.get('packages', []))}
        except ValueError: pass
    else: v['runtime'] = {'type': 'external', 'executable': sys.executable}
    return v


def _project(project):
    p = Path(project); d = json.loads(p.read_text(encoding='utf-8-sig')); base = p.parent
    def res(x): q = Path(x); return q if q.is_absolute() else base / q
    files = [('lulc', str(h['year']), res(h['path'])) for h in d.get('historical_lulc', [])]
    preds = []
    for pr in d.get('predictors', []):
        row = {'id': pr['id'], 'kind': pr.get('kind'), 'temporal': pr.get('temporal')}
        if 'raster' in pr: files.append(('predictor', pr['id'], res(pr['raster']['path'])))
        for o in pr.get('observations', []): files.append(('predictor', f"{pr['id']}:{o['year']}", res(o['path'])))
        for f in pr.get('future_projections', []): files.append(('predictor_future', f"{pr['id']}:{f['target_year']}", res(f['raster']['path'])))
        row['years'] = sorted({o['year'] for o in pr.get('observations', [])}) or None
        row['future'] = sorted({f['target_year'] for f in pr.get('future_projections', [])}) or None
        preds.append(row)
    return d, preds, files


def _asdict(x):
    import dataclasses
    if dataclasses.is_dataclass(x): return dataclasses.asdict(x)
    if hasattr(x, '_asdict'): return dict(x._asdict())
    return str(x)


def _constants():
    from prediktor_m14 import pipeline as P, covariate_ctmc as C
    return {'RARE_MIN_MEAN': P.RARE_MIN_MEAN, 'RF_PARAMETERS': _asdict(P.PLAN_RF),
            'RF_CAP': P.RF_CAP, 'MIN_STEP_FRACTION': P.MIN_STEP_FRACTION, 'QUANTITY_MODEL_DEFAULT': P.QUANTITY_MODEL,
            'CLAMP_DYNAMIC_DEFAULT': P.CLAMP_DYNAMIC, 'INTENSITY_LINK': P.INTENSITY_LINK, 'COVARIATE_L2': C.L2, 'COVARIATE_MIN_EXITS': C.MIN_EXITS,
            'COVARIATE_GROUPS': C.GROUPS, 'LP_CLIP': C.LP_CLIP, 'ENVELOPE': P.ENVELOPE.get('version'),
            'seeds': 'deterministic: random-forest seeds are derived from (phase, mechanism, fold, class) stream keys; random-placement baselines in the model check use seeds 1, 2, 3'}


def _write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def _f(x, n=4):
    return '' if x is None else (round(float(x), n) if isinstance(x, (float, np.floating)) else x)


def _png(rgb):
    """Minimal PNG encoder (RGB uint8 array H x W x 3) - no extra packages needed."""
    h, w, _ = rgb.shape; raw = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))
    def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')


def _preview(arr, valid, legend, width=360):
    step = max(1, int(np.ceil(arr.shape[1] / width))); a = arr[::step, ::step]; v = valid[::step, ::step]
    rgb = np.full(a.shape + (3,), 255, np.uint8)
    for code, item in legend.items():
        m = v & (a == int(code))
        if m.any(): rgb[m] = item.get('rgb', [128, 128, 128])
    return 'data:image/png;base64,' + base64.b64encode(_png(rgb)).decode('ascii')


def _inject(html_path, section):
    p = Path(html_path)
    if not p.is_file(): return
    s = p.read_text(encoding='utf-8')
    if MARK_A in s: s = s[:s.index(MARK_A)] + s[s.index(MARK_B) + len(MARK_B):]
    block = f'{MARK_A}<h2>Additional outputs</h2>{section}{MARK_B}'
    s = s.replace('</body>', block + '</body>') if '</body>' in s else s + block
    p.write_text(s, encoding='utf-8')


def _table(header, rows, left=1):
    th = ''.join(f'<th{" class=l" if i < left else ""}>{html.escape(str(h))}</th>' for i, h in enumerate(header))
    tr = ''.join('<tr>' + ''.join(f'<td{" class=l" if i < left else ""}>{html.escape(str(c))}</td>' for i, c in enumerate(r)) + '</tr>' for r in rows)
    return f'<table><tr>{th}</tr>{tr}</table>'


def _num(x, n=2):
    return f'{x:,.{n}f}' if isinstance(x, (int, float, np.floating)) and not isinstance(x, bool) else str(x)


def _common_html(cfg, rep):
    v = cfg['versions']; rt = v.get('runtime', {})
    rows = [['Plugin', v['plugin']], ['Computation core', f"{v['computation_core']} ({v['protocol']})"],
            ['Runtime', f"{rt.get('type', '')} · Python {v['python']} · NumPy {v.get('numpy')} · SciPy {v.get('scipy')} · scikit-learn {v.get('sklearn')} · rasterio {v.get('rasterio')} · GDAL {v.get('gdal')}"],
            ['Run time', f"{rep.get('seconds', 0) / 60:.1f} min"], ['Settings', json.dumps(cfg.get('plan') or {}, ensure_ascii=False)]]
    out = '<h3>Versions and settings</h3>' + _table(['item', 'value'], rows, 2)
    pr = [[p['id'], p['kind'], p['temporal'], ', '.join(map(str, p['years'])) if p['years'] else '–', ', '.join(map(str, p['future'])) if p['future'] else '–'] for p in cfg['predictors']]
    out += '<h3>Predictors used</h3>' + _table(['predictor', 'kind', 'temporal', 'observed years', 'future rasters'], pr, 3)
    sel = rep.get('selection') or {}
    if sel.get('ranking'):
        g = sel['grid']; rk = [[i + 1, k, g[k]['s'], g[k]['W'] or 'all', _num(g[k]['mean_score'], 5)] for i, k in enumerate(sel['ranking'])]
        out += ('<h3>CTMC configurations (ranked on the check folds; lower score is better)</h3>' +
                _table(['rank', 'configuration', 'step s (years)', 'window W (years)', 'mean score'], rk, 2) +
                '<p class="muted">s = CTMC calibration step; W = calibration window; score = quantity disagreement + count error on rolling-origin folds.</p>')
    return out


def run_configuration(mode, project, out, rep):
    d, preds, files = _project(project)
    cfg = {'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'mode': mode, 'project_file': str(Path(project).resolve()),
           'project': d, 'plan': rep.get('plan'), 'predictors': preds, 'versions': _versions(), 'constants': _constants(),
           'inputs_sha256': [{'role': r, 'id': i, 'path': str(p), 'sha256': _sha256(p) if p.is_file() else 'MISSING'} for r, i, p in files],
           'run_seconds': rep.get('seconds'), 'status': rep.get('status')}
    for k in ('config', 'calib_years', 'origin', 'targets', 'validation', 'selection_mode'):
        if k in rep: cfg[k] = rep[k]
    (Path(out) / 'run_configuration.json').write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    return cfg


# ------------------------------------------------------------------ common accuracy measures (1.9.1)
ACC_MODELS = [('model', 'Predictor2026 (CTMC + random forest)', ['core_rf']), ('persistence', 'Null: no change', ['persistence']),
              ('ctmc_random', 'Null: CTMC + random location', ['ctmc_random_s1', 'ctmc_random_s2', 'ctmc_random_s3']),
              ('ctmc_distance', 'Null: CTMC + distance', ['ctmc_distance'])]
ACC_KEYS = ['overall_accuracy', 'kappa', 'kappa_simulation', 'quantity_disagreement', 'allocation_disagreement', 'figure_of_merit',
            'producers_accuracy', 'users_accuracy', 'hits', 'misses', 'wrong_hits', 'false_alarms']


def agreement(o, t, s):
    """Map comparison of origin o, observed target t and simulated target s (1-D arrays over the domain).
    Overall accuracy and Cohen's kappa; Kappa Simulation (van Vliet et al. 2011: chance agreement given the
    transitions from the origin map); quantity and allocation disagreement (Pontius & Millones 2011); Figure of Merit
    with its components and producer's/user's accuracy of change (Pontius et al. 2008)."""
    n = o.size; codes = np.unique(np.concatenate([o, t, s])); k = len(codes)
    oi, ti, si = (np.searchsorted(codes, a) for a in (o, t, s))
    cm = np.bincount(ti * k + si, minlength=k * k).reshape(k, k) / n
    po = float(np.trace(cm)); pt = cm.sum(1); ps = cm.sum(0); pe = float((pt * ps).sum())
    pe_tr = 0.0
    for i in np.unique(oi):
        m = oi == i; c = m.sum()
        pe_tr += c / n * float((np.bincount(ti[m], minlength=k) / c * np.bincount(si[m], minlength=k) / c).sum())
    qd = 0.5 * float(np.abs(pt - ps).sum())
    oc, sc = t != o, s != o
    H = int((oc & sc & (s == t)).sum()); W = int((oc & sc & (s != t)).sum()); M = int((oc & ~sc).sum()); F = int((~oc & sc).sum())
    div = lambda a, b: a / b if b else float('nan')
    return dict(overall_accuracy=po, kappa=div(po - pe, 1 - pe), kappa_simulation=div(po - pe_tr, 1 - pe_tr), quantity_disagreement=qd,
                allocation_disagreement=(1 - po) - qd, figure_of_merit=div(H, H + M + W + F), producers_accuracy=div(H, H + M + W),
                users_accuracy=div(H, H + W + F), hits=H, misses=M, wrong_hits=W, false_alarms=F)


def accuracy_outputs(project, out, rep):
    """accuracy_metrics.csv: the measures most often reported in land-change studies, for the model and the null models,
    computed from the frozen hindcast maps and the project's LULC maps. Returns rows (dicts)."""
    import rasterio
    d, _, _ = _project(project); base = Path(project).parent
    lulc = {int(h['year']): (Path(h['path']) if Path(h['path']).is_absolute() else base / h['path'], int(h.get('band', 1))) for h in d['historical_lulc']}
    def rd(y):
        f, b = lulc[y]
        with rasterio.open(f) as r: a = r.read(b); nd = r.nodata
        return a, (a != nd) if nd is not None else np.ones(a.shape, bool)
    rows = []
    for f in rep['folds']:
        fid = f['fold']; npz = Path(out) / 'hindcast' / f'{fid}_frozen_predictions.npz'
        if not npz.is_file() or 'K2_FoM' not in f: continue
        oy, ty = map(int, fid.split('_')[1:3]); (o, mo), (t, mt) = rd(oy), rd(ty); z = np.load(npz)
        mask = mo & mt & (z['persistence'] >= 0)
        for key, label, arrs in ACC_MODELS:
            have = [a for a in arrs if a in z.files]
            if not have: continue
            ms = [agreement(o[mask], t[mask], z[a][mask]) for a in have]
            r = {k: float(np.mean([m[k] for m in ms])) + 0.0 for k in ACC_KEYS}
            rows.append(dict(fold=fid, role=f.get('role'), origin=oy, target=ty, model=key, model_label=label, cells=int(mask.sum()), **r))
    hdr = ['fold', 'role', 'origin', 'target', 'model', 'model_label', 'cells'] + ACC_KEYS
    cnt = lambda x: int(x) if float(x).is_integer() else round(x, 1)
    _write_csv(Path(out) / 'accuracy_metrics.csv', hdr, [[r[h] if h in ('fold', 'role', 'origin', 'target', 'model', 'model_label', 'cells')
                                                          else cnt(r[h]) if h in ('hits', 'misses', 'wrong_hits', 'false_alarms') else _f(r[h] + 0.0, 5) for h in hdr] for r in rows])
    return rows


def _accuracy_html(rows):
    if not rows: return ''
    val = [r for r in rows if r['role'] == 'validation'] or rows
    fid = val[-1]['fold']; sel = [r for r in val if r['fold'] == fid]
    o, t = sel[0]['origin'], sel[0]['target']
    pct = lambda x: f'{100 * x:.1f}%'
    body = [[r['model_label'], pct(r['overall_accuracy']), _f(r['kappa'], 3), _f(r['kappa_simulation'], 3), _f(r['figure_of_merit'], 3),
             pct(r['producers_accuracy']), pct(r['users_accuracy']), pct(r['quantity_disagreement']), pct(r['allocation_disagreement'])] for r in sel]
    m = next((r for r in sel if r['model'] == 'model'), None)
    comp = (f"<p>Figure of Merit components for the model (cells): hits {m['hits']:,.0f}, misses {m['misses']:,.0f}, wrong hits {m['wrong_hits']:,.0f}, "
            f"false alarms {m['false_alarms']:,.0f}.</p>") if m else ''
    return (f'<h3>Common accuracy measures, validation {o} → {t}</h3>'
            + _table(['Model', 'Overall accuracy', 'Kappa', 'Kappa Simulation', 'Figure of Merit', "Producer's acc. (change)", "User's acc. (change)",
                      'Quantity disagr.', 'Allocation disagr.'], body) + comp
            + '<p class="muted">For comparison with other studies. Overall accuracy and Kappa compare whole maps, so they are dominated by cells that did '
              'not change: the no-change model usually scores highest on both, which is why they say little about a land-change model. Kappa Simulation '
              '(van Vliet et al. 2011) corrects for the transitions from the starting map (0 = no better than chance given the observed transitions). '
              'Figure of Merit = hits / (hits + misses + wrong hits + false alarms); producer\'s and user\'s accuracy of change follow Pontius et al. (2008); '
              'quantity and allocation disagreement follow Pontius & Millones (2011). Values for all folds: accuracy_metrics.csv.</p>')


# ------------------------------------------------------------------ model check
def check_outputs(project, out):
    out = Path(out); rep = json.loads((out / 'M14_check_report.json').read_text(encoding='utf-8'))
    cov = {}
    for c in rep.get('envelope_checks', []): cov.setdefault(c['fold'], []).append(bool(c['covered']))
    rows = []
    for f in rep['folds']:
        o, t = map(int, f['fold'].split('_')[1:3]); cv = cov.get(f['fold'], [])
        rows.append([f['fold'], f.get('role'), o, t, f.get('config'), ' '.join(map(str, f.get('calib_years', []))), _f(f.get('K1_auc')), _f(f.get('K2_FoM')),
                     _f(f.get('K2_FoM_random')), _f(f.get('K3_qd'), 5), _f(f.get('K3_qd_persistence'), 5), f.get('quota_changes'), f.get('observed_changes'),
                     _f(f.get('K4_ratio')), *(int(bool(f.get(k))) for k in ('K1_pass', 'K2_pass', 'K3_pass', 'K4_pass')), sum(cv), len(cv)])
    hdr = ['fold', 'role', 'origin', 'target', 'ctmc_configuration', 'calibration_years', 'change_auc', 'figure_of_merit', 'figure_of_merit_random',
           'quantity_disagreement', 'quantity_disagreement_no_change', 'predicted_changes', 'observed_changes', 'predicted_to_observed',
           'K1_pass', 'K2_pass', 'K3_pass', 'K4_pass', 'band90_covered', 'band90_checks']
    _write_csv(out / 'validation_metrics.csv', hdr, rows)
    try: acc = accuracy_outputs(project, out, rep)
    except Exception as e: acc = []; print(f'WARNING accuracy_metrics.csv not written: {type(e).__name__}: {e}', file=sys.stderr)
    cfg = run_configuration('check', project, out, rep)
    _inject(out / 'M14_check_report.html', _accuracy_html(acc) + _common_html(cfg, rep) + '<p class="muted">Files: validation_metrics.csv (all check metrics per fold), '
            'accuracy_metrics.csv (common accuracy measures for the model and the null models), run_configuration.json (complete configuration, versions and SHA-256 of every input).</p>')


# ------------------------------------------------------------------ projection
def project_outputs(project, out):
    import rasterio
    from prediktor_m14 import pipeline as P
    out = Path(out); rep = json.loads((out / 'M14_project_report.json').read_text(encoding='utf-8'))
    c, v = P.load(project); years, L, M = P.history(v); origin = rep['origin']; L0 = L[origin]
    leg = {int(k): x for k, x in rep.get('legend', {}).items()}; name = lambda k: leg.get(int(k), {}).get('name', str(k))
    km2 = float(rep.get('cell_area_km2', 0.01)); cfg = run_configuration('project', project, out, rep)
    codes = sorted(int(k) for k in leg) or sorted(np.unique(L0[M]).tolist())
    sec = _common_html(cfg, rep)
    # class area summary
    T = rep['targets_out']; hdr = ['code', 'name', f'cells_{origin}', f'km2_{origin}', f'share_{origin}_pct']
    for t in T: hdr += [f'cells_{t["target"]}', f'km2_{t["target"]}', f'change_km2_{origin}_{t["target"]}', f'change_pct_{origin}_{t["target"]}',
                        f'band50_low_km2_{t["target"]}', f'band50_high_km2_{t["target"]}', f'band90_low_km2_{t["target"]}', f'band90_high_km2_{t["target"]}']
    rows, hrows = [], []; dom = int(M.sum())
    cls = {t['target']: {k['code']: k for k in t['classes']} for t in T}
    for code in codes:
        n0 = int((L0[M] == code).sum()); r = [code, name(code), n0, round(n0 * km2, 2), round(100 * n0 / dom, 3)]
        h = [f'{code} {name(code)}', _num(n0 * km2)]
        for t in T:
            k = cls[t['target']].get(code)
            if k is None: r += [''] * 8; h += ['', '', '']; continue
            n1 = int(k.get('allocated', k['quota'])); dk = (n1 - n0) * km2; dp = 100 * (n1 - n0) / n0 if n0 else None
            r += [n1, round(n1 * km2, 2), round(dk, 2), '' if dp is None else round(dp, 2),
                  *[round(k[q] * km2, 2) for q in ('low50', 'high50', 'low90', 'high90')]]
            h += [_num(n1 * km2), f"{dk:+,.2f}" + ('' if dp is None else f" ({dp:+.1f} %)"), f"{k['low90'] * km2:,.1f}–{k['high90'] * km2:,.1f}"]
        rows.append(r)
        if n0 or any(cls[t['target']].get(code, {}).get('allocated', 0) for t in T): hrows.append(h)
    _write_csv(out / 'class_area_summary.csv', hdr, rows)
    hh = ['class', f'{origin} km²'] + sum([[f'{t["target"]} km²', f'change {origin}→{t["target"]} km² (%)', f'90% band {t["target"]} km²'] for t in T], [])
    sec += f'<h3>Class areas {origin}–' + '–'.join(str(t['target']) for t in T) + '</h3>' + _table(hh, hrows, 1)
    # transitions and maps
    prev = [(str(origin), _preview(L0, M, leg))]
    for t in T:
        y = t['target']; f = out / f'M14_projection_{y}.tif'
        if not f.is_file(): continue
        with rasterio.open(f) as r: L1 = r.read(1); prof = r.profile
        V = M & np.isin(L1, codes)
        idx = {c_: i for i, c_ in enumerate(codes)}; K = len(codes); TM = np.zeros((K, K), np.int64)
        a = np.vectorize(idx.get)(L0[V]); b = np.vectorize(idx.get)(L1[V]); np.add.at(TM, (a, b), 1)
        keep = [i for i in range(K) if TM[i].sum() or TM[:, i].sum()]
        mrows = [[codes[i], name(codes[i]), *[int(TM[i, j]) for j in keep], int(TM[i].sum())] for i in keep]
        mrows.append(['', f'total {y}', *[int(TM[:, j].sum()) for j in keep], int(TM.sum())])
        _write_csv(out / f'transition_matrix_{y}.csv', ['from_code', f'from \\ to (cells, {origin}→{y})', *[f'{codes[j]} {name(codes[j])}' for j in keep], f'total {origin}'], mrows)
        # change map: from*1000+to for changed cells, 0 = no change
        chg = np.full(L0.shape, -1, np.int32); chg[M] = 0; ch = V & (L0 != L1); chg[ch] = L0[ch].astype(np.int32) * 1000 + L1[ch].astype(np.int32)
        p2 = dict(prof); p2.update(dtype='int32', nodata=-1, count=1, compress='deflate')
        with rasterio.open(out / f'change_from_to_{y}.tif', 'w', **p2) as w_: w_.write(chg, 1)
        present = sorted(set(np.unique(chg[ch]).tolist()))
        ent = ['<paletteEntry value="0" color="#e6e6e6" label="no change" alpha="255"/>']
        for v_ in present:
            fr, to = divmod(v_, 1000); rgb = leg.get(to, {}).get('rgb', [128, 128, 128])
            ent.append(f'<paletteEntry value="{v_}" color="#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}" label="{html.escape(f"{fr} → {to}: {name(fr)} → {name(to)} ({int((chg == v_).sum()):,} cells)")}" alpha="255"/>')
        (out / f'change_from_to_{y}.qml').write_text('<!DOCTYPE qgis><qgis version="3.34"><pipe><rasterrenderer type="paletted" band="1" opacity="1" alphaBand="-1"><colorPalette>'
                                                     + ''.join(ent) + '</colorPalette></rasterrenderer></pipe></qgis>', encoding='utf-8')
        # HTML: main transitions (km² and % of the origin class)
        tl = sorted([(TM[i, j], codes[i], codes[j]) for i in range(K) for j in range(K) if i != j and TM[i, j]], reverse=True)
        trows = [[f'{fr} {name(fr)}', f'{to} {name(to)}', f'{n:,}', _num(n * km2), f'{100 * n / TM[idx[fr]].sum():.2f} %'] for n, fr, to in tl[:20]]
        sec += (f'<h3>Transitions {origin} → {y} (map)</h3>' + _table(['from', 'to', 'cells', 'km²', '% of the origin class'], trows, 2) +
                f'<p class="muted">The 20 largest transitions; complete matrix in transition_matrix_{y}.csv. change_from_to_{y}.tif codes every changed cell as from×1000+to (e.g. 62010 = 62 → 10).</p>')
        prev.append((str(y), _preview(L1, M, leg)))
    present = sorted(set(np.unique(L0[M]).tolist()) | {k['code'] for t in T for k in t['classes'] if k.get('allocated')})
    key = ''.join(f'<span style="display:inline-block;margin:2px 12px 2px 0"><span style="display:inline-block;width:12px;height:12px;vertical-align:middle;'
                  f'background:rgb({",".join(map(str, leg.get(c_, {}).get("rgb", [128, 128, 128])))});border:1px solid #8c959f"></span> {c_} {html.escape(name(c_))}</span>'
                  for c_ in present if c_ in leg)
    sec += ('<h3>Maps</h3><div class="cards">' + ''.join(f'<div class="card"><div class="k">{t_}</div><img src="{u}" style="max-width:360px;image-rendering:pixelated"></div>' for t_, u in prev)
            + f'</div><p style="font-size:12px">{key}</p><p class="muted">Previews only; open the GeoTIFF maps in QGIS for analysis.</p>')
    # quantity coefficients
    ids = [p['id'] for p in cfg['predictors'] if p['kind'] == 'continuous']; cols = LULC_COVARIATES + ids
    qm = (rep.get('quantity_model') or {}).get('classes', {}); qrows = []
    for code, x in sorted(qm.items(), key=lambda kv: int(kv[0])):
        if isinstance(x, dict):
            b = list(x.get('beta', [])) + [''] * (len(cols) - len(x.get('beta', [])))
            qrows.append([code, name(code), 'fitted' if x.get('converged') else 'not converged', x.get('link'), x.get('alpha'), x.get('exits'), x.get('rows'), *b[:len(cols)]])
        else: qrows.append([code, name(code), 'baseline CTMC', '', '', '', '', *[''] * len(cols)])
    _write_csv(out / 'quantity_coefficients.csv', ['code', 'name', 'status', 'link', 'alpha', 'exits', 'rows', *[f'beta_{c_}' for c_ in cols]], qrows)
    fit = [r for r in qrows if r[2] == 'fitted']
    if fit:
        tr_rows = [[c_, *[_num(r[7 + j], 3) if r[7 + j] != '' else '' for r in fit]] for j, c_ in enumerate(cols)]
        sec += ('<h3>Predictors in the quantities (CTMC with predictors)</h3><div style="overflow-x:auto">' +
                _table(['covariate \\ class', *[f'{r[0]} {r[1]}' for r in fit]], tr_rows, 1) + '</div>' +
                '<p class="muted">Standardised coefficients β of the exit intensity of each class (+: higher predictor value → the class changes more often). '
                'Classes without enough observed changes use the baseline CTMC. File: quantity_coefficients.csv.</p>')
    sec += '<p class="muted">Files: class_area_summary.csv, transition_matrix_YYYY.csv, change_from_to_YYYY.tif, quantity_coefficients.csv, run_configuration.json.</p>'
    _inject(out / 'M14_project_report.html', sec)


# ------------------------------------------------------------------ sensitivity
def sensitivity_outputs(project, out):
    out = Path(out); rep = json.loads((out / 'M14_sensitivity_report.json').read_text(encoding='utf-8'))
    cfg = run_configuration('sensitivity', project, out, rep); T = rep.get('targets_out', [])
    per = {}
    for t in T:
        for x in t.get('variants', []):
            if x.get('family') == 'predictors' and 'delta_brier_cv' in x: per.setdefault(x['left_out'], {})[t['target']] = x
    rows = []
    for pid, d in per.items():
        db = [d[t]['delta_brier_cv'] for t in d]; mean = float(np.mean(db))
        rows.append([pid, mean, *[_f(d.get(t['target'], {}).get('delta_brier_cv'), 6) for t in T],
                     *[d.get(t['target'], {}).get('cells_different_from_nominal', '') for t in T]])
    rows.sort(key=lambda r: -r[1])
    _write_csv(out / 'feature_importance.csv', ['rank', 'predictor', 'delta_brier_cv_mean', *[f'delta_brier_cv_{t["target"]}' for t in T],
                                                *[f'cells_different_from_nominal_{t["target"]}' for t in T], 'method'],
               [[i + 1, r[0], round(r[1], 6), *r[2:], FI_METHOD if i == 0 else ''] for i, r in enumerate(rows)])
    sec = _common_html(cfg, rep)
    if rows:
        sec += ('<h3>Importance of the predictors for the location of change</h3>' +
                _table(['rank', 'predictor', 'Δ Brier (CV)'], [[i + 1, r[0], f'{r[1]:+.5f}'] for i, r in enumerate(rows)], 2) +
                f'<p class="muted">{html.escape(FI_METHOD)}. Correlated predictors share importance, so a small Δ for one of them does not mean the '
                'information is useless. This is importance for prediction, not proof of cause. File: feature_importance.csv.</p>')
    _inject(out / 'M14_sensitivity_report.html', sec)


def main(mode, project, out):
    fn = {'check': check_outputs, 'project': project_outputs, 'sensitivity': sensitivity_outputs}.get(mode)
    if fn is None: return 0
    try: fn(project, out)
    except Exception as e:  # additional outputs must never turn a finished computation into a failure
        print(f'WARNING additional outputs not written: {type(e).__name__}: {e}', file=sys.stderr); return 1
    return 0
