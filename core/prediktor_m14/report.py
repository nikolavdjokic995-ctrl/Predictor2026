"""Self-contained HTML reports for M1.4 (no external libraries)."""
import html

CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1120px;margin:24px auto;padding:0 16px;color:#1f2328;line-height:1.45}
h1{font-size:24px;margin-bottom:4px}h2{font-size:19px;margin-top:28px;border-bottom:1px solid #d0d7de;padding-bottom:4px}h3{font-size:16px}
table{border-collapse:collapse;margin:10px 0;font-size:13px}td,th{border:1px solid #d0d7de;padding:4px 8px;text-align:right}th{background:#f6f8fa}
td.l,th.l{text-align:left}.ok{color:#1a7f37;font-weight:600}.no{color:#cf222e;font-weight:600}.muted{color:#57606a}
.note{background:#fff8c5;border-left:4px solid #d4a72c;padding:8px 12px;margin:10px 0}.info{background:#ddf4ff;border-left:4px solid #0969da;padding:8px 12px;margin:10px 0}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0}.card{border:1px solid #d0d7de;border-radius:6px;padding:10px 14px;min-width:170px}
.card .v{font-size:22px;font-weight:600}.card .k{font-size:12px;color:#57606a}"""


def _f(x, d=3):
    if x is None: return '—'
    if isinstance(x, bool): return '<span class="ok">yes</span>' if x else '<span class="no">no</span>'
    if isinstance(x, float): return f'{x:,.{d}f}'
    if isinstance(x, int): return f'{x:,}'
    return html.escape(str(x))


def _page(title, body):
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{CSS}</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>'


def _card(k, v): return f'<div class="card"><div class="v">{v}</div><div class="k">{html.escape(k)}</div></div>'


def _band_chart(classes, legend, width=780):
    """Diverging interval chart of the CHANGE in class area relative to the origin year:
    dot = expected change, thick bar = 50% band, thin line = 90% band (cells)."""
    rows = [c for c in classes if max(c['origin_cells'], c['high90']) > 0]
    if not rows: return ''
    d = lambda c, k: c[k] - c['origin_cells']
    vmax = max(max(abs(d(c, 'low90')), abs(d(c, 'high90')), abs(d(c, 'expected'))) for c in rows) * 1.08 or 1.0
    left, right, rh = 250, 24, 22; H = 34 + rh * len(rows); mid = left + (width - left - right) / 2
    X = lambda v: mid + (width - left - right) / 2 * v / vmax
    out = [f'<svg viewBox="0 0 {width} {H + 26}" width="100%" role="img" aria-label="Expected change in class area with uncertainty bands" style="max-width:{width}px">']
    for i in range(-2, 3):
        v = vmax * i / 2; x = X(v)
        out.append(f'<line x1="{x:.1f}" y1="24" x2="{x:.1f}" y2="{H}" stroke="{"#8c959f" if i == 0 else "#eaeef2"}"/><text x="{x:.1f}" y="{H + 16}" font-size="11" text-anchor="middle" fill="#57606a">{v:+,.0f}</text>')
    for j, c in enumerate(rows):
        y = 34 + j * rh; rgb = legend.get(c['code'], {}).get('rgb', [90, 90, 90]); col = f'rgb({rgb[0]},{rgb[1]},{rgb[2]})'
        name = html.escape(f"{c['code']} {c.get('name', '')}"[:36])
        out.append(f'<text x="{left - 8}" y="{y + 4}" font-size="12" text-anchor="end">{name}</text>')
        out.append(f'<line x1="{X(d(c, "low90")):.1f}" y1="{y}" x2="{X(d(c, "high90")):.1f}" y2="{y}" stroke="#57606a" stroke-width="2"/>')
        out.append(f'<line x1="{X(d(c, "low50")):.1f}" y1="{y}" x2="{X(d(c, "high50")):.1f}" y2="{y}" stroke="#57606a" stroke-width="7" stroke-opacity="0.5"/>')
        out.append(f'<circle cx="{X(d(c, "expected")):.1f}" cy="{y}" r="5" fill="{col}" stroke="#1f2328" stroke-width="1"/>')
    out.append(f'<text x="{left}" y="14" font-size="11" fill="#57606a">change vs origin year (cells) · dot: expected · bars: 50% and 90% bands</text></svg>')
    return ''.join(out)


def html_check(r):
    s = r.get('summary', {}); b = []
    b.append(f"<p class='muted'>Project: {html.escape(r['project'])}<br>Maps {r['years'][0]}–{r['years'][-1]} ({len(r['years'])} maps), {r['domain_cells']:,} cells, " + (f"check horizon {r['eval_horizon']} years" if r.get('eval_horizon') else 'unequal map intervals: checks use consecutive map pairs') + ".</p>")
    if r.get('verdict') == 'NOT_CHECKABLE':
        return _page('Predictor2026 — model check on your history', ''.join(b) + f"<div class='note'>{html.escape(r.get('warning', ''))}</div>")
    loc, qty = s.get('location_pass_all'), s.get('quantity_pass_all')
    b.append('<div class="cards">' + _card('Location better than random in all folds', _f(loc)) + _card('Quantities within tolerance in all folds', _f(qty))
             + _card('Median Figure of Merit (model)', _f(s.get('median_FoM'))) + _card('Median FoM (random location)', _f(s.get('median_FoM_random')))
             + _card('Coverage of the 90% quantity band', _f(s.get('envelope_coverage_90'), 2)) + '</div>')
    b.append('<div class="info"><b>How to read this.</b> The model was run as if it were standing in an earlier year, predicting a later year that is already mapped, '
             'with predictions frozen before the later map is read. The CTMC calibration setting of each fold is also chosen only from maps up to its origin, '
             'so no later map influences any checked prediction. <b>Location</b> is judged by the Figure of Merit (FoM: correctly predicted change divided by '
             'all predicted or observed change) against the same quantities placed at random. <b>Quantities</b> are rarely predictable exactly; '
             'use the uncertainty band that comes with every projection.</div>')
    lat = [f for f in r['folds'] if f.get('role') == 'validation' and 'K2_FoM' in f]
    vv = r.get('validation') or {}
    if r.get('mask_note'): b.append(f"<div class='note'>{html.escape(r['mask_note'])}</div>")
    if vv.get('warning'): b.append(f"<div class='note'>{html.escape(vv['warning'])}</div>")
    if lat:
        f = lat[-1]; o, t = f['fold'].split('_')[1:3]
        src = 'chosen by the user' if vv.get('source') == 'user' else 'suggested period'
        b.append(f"<h2>Independent validation: {o} → {t} ({src})</h2><div class='info'>The map of {t} is predicted from maps up to {o} only "
                 f"(calibration years {', '.join(map(str, f.get('calib_years') or []))}; CTMC setting {html.escape(str(f.get('config')))} chosen on earlier folds). "
                 "Report this fold as the model's validation; the other folds show how stable the result is over time.</div><div class='cards'>"
                 + _card('FoM (model)', _f(f.get('K2_FoM'))) + _card('FoM (random location)', _f(f.get('K2_FoM_random')))
                 + _card('change AUC', _f(f.get('K1_auc'))) + _card('quantity error / no-change map', f"{_f(f.get('K3_qd'), 4)} / {_f(f.get('K3_qd_persistence'), 4)}")
                 + _card('predicted / observed changes', _f(f.get('K4_ratio'), 2)) + '</div>')
    b.append('<h2>Folds</h2><table><tr><th class="l">fold (origin → target)</th><th class="l">CTMC configuration</th><th>change AUC</th><th>FoM</th><th>FoM random</th>'
             '<th>quantity error</th><th>quantity error, no-change map</th><th>predicted / observed changes</th><th>K1</th><th>K2</th><th>K3</th><th>K4</th></tr>')
    for f in r['folds']:
        b.append(f"<tr><td class='l'>{html.escape(f['fold'])}</td><td class='l'>{_f(f.get('config'))}</td><td>{_f(f.get('K1_auc'))}</td><td>{_f(f.get('K2_FoM'))}</td>"
                 f"<td>{_f(f.get('K2_FoM_random'))}</td><td>{_f(f.get('K3_qd'), 4)}</td><td>{_f(f.get('K3_qd_persistence'), 4)}</td><td>{_f(f.get('K4_ratio'), 2)}</td>"
                 f"<td>{_f(f.get('K1_pass'))}</td><td>{_f(f.get('K2_pass'))}</td><td>{_f(f.get('K3_pass'))}</td><td>{_f(f.get('K4_pass'))}</td></tr>")
    b.append('</table><p class="muted">K1: change AUC ≥ 0.70 · K2: FoM above CTMC quantities with random location · K3: quantity error ≤ 1.5 × that of the no-change map · '
             'K4: number of predicted changes within ±30% of observed. Fold IDs: V = independent validation, D = other check folds (stability over time).</p>')
    b.append('<h2>Limits of the quantity band</h2><ul>' + ''.join(f'<li>{html.escape(x)}</li>' for x in r['envelope']['limits']) + '</ul>')
    return _page('Predictor2026 — model check on your history', ''.join(b))


def html_project(r):
    a = r.get('cell_area_km2') or 0; leg = r.get('legend', {}); leg = {int(k): v for k, v in leg.items()}
    km = lambda n: f'{n * a:,.2f}' if a else '—'
    qm = (r.get('quantity_model') or {}).get('method', 'baseline')
    qtxt = 'CTMC with predictors' if qm == 'covariate' else 'baseline CTMC'
    b = [f"<p class='muted'>Project: {html.escape(r['project'])}<br>Origin year {r['origin']} · quantities: {qtxt} · CTMC calibration {_f(r.get('config'))} "
         f"({', '.join(map(str, r.get('calib_years') or []))}) · {r['domain_cells']:,} cells ({km(r['domain_cells'])} km²) · legend: {html.escape(str(r.get('legend_source', '')))}</p>"]
    b.append('<div class="info"><b>What you get.</b> For each target year: (1) a map with one most likely arrangement of the expected change, '
             '(2) a map of relative change suitability (a ranking of where change is most likely, from the random forest; not a calibrated probability), and (3) the expected area of every class with 50% and 90% uncertainty bands. '
             'The bands are empirical: in independent tests the 90% band contained the observed class area in 84% of cases. '
             'Treat the map as one plausible outcome and the bands as the honest range of quantities.</div>')
    if r.get('rare', {}).get('codes'): b.append(f"<div class='note'>Rare classes (mean &lt; 20 cells in the calibration maps) are kept unchanged: {r['rare']['codes']}</div>")
    if r.get('failed_targets'):
        b.append(f"<div class='note'><b>Status {html.escape(str(r.get('status')))}:</b> allocation failed for target year(s) {', '.join(map(str, r['failed_targets']))}; "
                 "no map or quantities were written for them.</div>")
    for t in r['targets_out']:
        if 'classes' not in t: b.append(f"<h2>{t['target']}</h2><p class='no'>Allocation failed: {html.escape(str(t.get('status')))}</p>"); continue
        lo, hi = t['total_change_90']
        b.append(f"<h2>Target year {t['target']} (horizon {t['horizon']} years)</h2><div class='cards'>" + _card('cells changing (expected)', f"{t['quota_changes']:,}")
                 + _card('90% band of changing cells', f'{lo:,.0f} – {hi:,.0f}') + _card('changing area, km²', km(t['quota_changes'])) + '</div>')
        for w in t['warnings']: b.append(f"<div class='note'>{html.escape(w)}</div>")
        b.append(_band_chart([{**c, 'name': c.get('name', '')} for c in t['classes']], leg))
        b.append('<table><tr><th class="l">class</th><th class="l">name</th><th>origin cells</th><th>expected</th><th>in map</th><th>50% band</th><th>90% band</th><th>expected km²</th><th class="l">note</th></tr>')
        for c in t['classes']:
            note = ('rare, kept unchanged; ' if c['rare_persistent'] else '') + ('small turnover: band may be too narrow' if c['narrow_warning'] else '')
            b.append(f"<tr><td class='l'>{c['code']}</td><td class='l'>{html.escape(c.get('name', ''))}</td><td>{c['origin_cells']:,}</td><td>{c['expected']:,.0f}</td><td>{c['allocated']:,}</td>"
                     f"<td>{c['low50']:,.0f} – {c['high50']:,.0f}</td><td>{c['low90']:,.0f} – {c['high90']:,.0f}</td><td>{km(c['expected'])}</td><td class='l'>{html.escape(note)}</td></tr>")
        b.append('</table>')
    b.append('<h2>Files</h2><ul><li><code>M14_projection_YYYY.tif</code> (+ .qml style) – projected classes</li><li><code>M14_change_suitability_YYYY.tif</code> – relative change suitability per cell (ranking, not a calibrated probability)</li>'
             '<li><code>M14_quantities_YYYY.csv</code> – class areas with bands</li><li><code>M14_project_report.json</code> – all numbers in machine-readable form</li></ul>')
    b.append('<h2>Limits</h2><ul>' + ''.join(f'<li>{html.escape(x)}</li>' for x in r['envelope']['limits'])
             + '<li>The projection extrapolates historical trends; it does not represent policy or socio-economic scenarios.</li></ul>')
    return _page('Predictor2026 — land-use change projection', ''.join(b))


def html_sensitivity(r):
    leg = {int(k): v for k, v in r.get('legend', {}).items()}
    b = [f"<p class='muted'>Project: {html.escape(r['project'])} · origin {r['origin']} · CTMC {html.escape(str(r['config']))} ({', '.join(map(str, r['calib_years']))})</p>",
         '<div class="info"><b>What this shows.</b> Each variant repeats the projection with one input left out: one predictor (random forest refitted, same quantities) '
         'or one calibration map (CTMC refitted, same suitability). <b>Nominal changes reproduced</b> is the share of cells the nominal map changes that the variant '
         'changes to the same class. The <b>agreement map</b> shows, per cell, the share of variants giving the nominal class; the <b>change-frequency map</b> '
         'shows the share of all runs predicting change. Robust changes are those reproduced by every variant.</div>']
    for t in r['targets_out']:
        b.append(f"<h2>Target year {t['target']}</h2><div class='cards'>" + _card('nominal changing cells', f"{t['nominal_changes']:,}")
                 + _card('changes reproduced by every variant', _f(t['robust_change_share'], 2)) + '</div>')
        for fam, title in (('predictors', 'Leave one predictor out'), ('calibration', 'Leave one calibration map out')):
            rows = [x for x in t['variants'] if x['family'] == fam]
            if not rows: continue
            b.append(f'<h3>{title}</h3><table><tr><th class="l">left out</th><th>changing cells</th><th>nominal changes reproduced</th><th>cells different from nominal</th>'
                     + ('<th>Δ Brier (CV)</th>' if fam == 'predictors' else '') + '<th class="l">status</th></tr>')
            for x in rows:
                b.append(f"<tr><td class='l'>{html.escape(str(x['left_out']))}</td><td>{_f(x.get('changed_cells'))}</td><td>{_f(x.get('nominal_changes_reproduced'), 2)}</td>"
                         f"<td>{_f(x.get('cells_different_from_nominal'))}</td>" + (f"<td>{_f(x.get('delta_brier_cv'), 5)}</td>" if fam == 'predictors' else '')
                         + f"<td class='l'>{html.escape(x.get('status', 'OK'))}</td></tr>")
            b.append('</table>')
        b.append('<p class="muted">Δ Brier &gt; 0 means the model without that predictor fits worse (the predictor helps).</p>')
    return _page('Predictor2026 — sensitivity analysis', ''.join(b))
