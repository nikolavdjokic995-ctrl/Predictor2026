"""R8C: offline, derived presentation of confirmed run artifacts.

No fitting, simulation, or changes to the scientific ledger. The report verifies
its consumed versions, not the entire scientific dependency graph. Public files
are linked only if their bytes match the corresponding source manifest.
"""
from collections import Counter
from dataclasses import asdict
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
import csv
import json
import math
import os

from prediktor_core import __version__
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution.identity import TaskId
from prediktor_core.inputs.identity import file_identity

TITLE='Predictor2026 | Run summary'
STATES=('COMPLETED','COMPLETED_WITH_WARNINGS','FAILED')
LIMIT=40
CSS='''*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#19334a;font:15px/1.5 system-ui,Arial,sans-serif}main{max-width:1120px;margin:auto;padding:28px}header{background:#18364b;color:white;padding:28px;border-radius:10px}header h1{margin:0;font-size:30px}header p{margin:8px 0}nav,section{background:white;border:1px solid #d7e1e8;border-radius:8px;padding:22px;margin:16px 0}nav a{display:inline-block;margin:4px 14px 4px 0}h2{font-size:24px;margin:0 0 10px}h3{font-size:19px;margin-top:24px}h4{margin:18px 0 8px}a{color:#176477}header a{color:white}table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 16px}th,td{padding:8px;text-align:left;border-bottom:1px solid #e0e7ec;vertical-align:top;overflow-wrap:anywhere}th{background:#eaf1f5}tr:nth-child(even){background:#f8fafb}.scroll{overflow:auto}.note{color:#40586b}.warn{border-left:4px solid #b56b21;background:#fff5e6;padding:12px}.badge{font-weight:bold;letter-spacing:.02em}details{margin:10px 0}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f8;padding:12px;font-size:12px}svg{display:block;max-width:100%;height:auto;margin:10px 0}footer{color:#40586b;font-size:12px}@media print{body{background:white}main{padding:0}section{border:0;break-inside:auto}header{color:#19334a;background:white}nav{display:none}tr{break-inside:avoid}a{color:#19334a}}'''


def e(x):
    return escape(str(x),quote=True)


def value(x):
    if x is None:return 'N/A'
    if isinstance(x,bool):return 'Yes' if x else 'No'
    if isinstance(x,float):return f'{x:.7g}' if math.isfinite(x) else 'N/A'
    if isinstance(x,(dict,list,tuple)):return e(json.dumps(x,ensure_ascii=False,allow_nan=False))
    return e(x)


def table(headers,rows):
    rows=list(rows);shown=rows[:LIMIT]
    if not shown:return '<p class="note">No entries available.</p>'
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+value(x)+'</td>' for x in r)+'</tr>' for r in shown)+'</tbody></table></div>'+ (f'<p class="note">Showing {LIMIT} of {len(rows)} rows. See primary data for all rows.</p>' if len(rows)>LIMIT else ''))


def compact(obj,depth=0):
    # Bound metadata previews without silently dropping scientific detail.
    if depth>=5 and isinstance(obj,(dict,list)):return f'[nested {type(obj).__name__}: {len(obj)} entries; see source]'
    if isinstance(obj,dict):
        out={k:compact(v,depth+1) for k,v in list(obj.items())[:LIMIT]}
        if len(obj)>LIMIT:out['[preview limit]']=f'{len(obj)-LIMIT} more entries'
        return out
    if isinstance(obj,list):
        out=[compact(v,depth+1) for v in obj[:LIMIT]]
        if len(obj)>LIMIT:out.append(f'[{len(obj)-LIMIT} more entries; see source]')
        return out
    return obj


def details(title,obj):
    return '<details><summary>'+e(title)+'</summary><pre>'+e(json.dumps(compact(obj),ensure_ascii=False,indent=2,allow_nan=False))+'</pre></details>'


def section(id,title,body):return f'<section id="{e(id)}"><h2>{e(title)}</h2>{body}</section>'


def _safe_file(p):
    return p.is_file() and not p.is_symlink() and p.resolve()==p


def _link(root,p,label):
    # All targets are inside the run. Paths are encoded, not interpolated HTML.
    rel=p.relative_to(root).as_posix()
    return f'<a href="../{quote(rel,safe="/")}">{e(label)}</a>'


def _files(root,l,v,target=None):
    links=[]
    for f in v.files:
        p=target/f['name'] if target is not None else l.root/f['path']
        good=_safe_file(p) and asdict(file_identity(p))=={k:f[k] for k in ('sha256','size_bytes')}
        if good:links.append(_link(root,p,f['name']))
        else:links.append(e(f['name'])+' (public copy missing or changed; confirmed source retained)')
    return '<p class="note">Files: '+' · '.join(links)+'</p>' if links else ''


def _json(l,v,name):
    f=next((f for f in v.files if f['name']==name),None)
    return None if f is None else json.loads((l.root/f['path']).read_text(encoding='utf-8'))


def _chart(title,rows):
    """rows: label, value; signed bars share a real zero axis. Missing != 0."""
    vals=[(str(k),float(x)) for k,x in rows if type(x) in (int,float) and math.isfinite(x)]
    if not vals:return '<p class="note">Chart unavailable (no finite values).</p>'
    omitted=len(vals)-min(len(vals),30);vals=vals[:30]
    mx=max(abs(x) for _,x in vals) or 1.;h=42+len(vals)*27
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {h}" role="img" aria-label="{e(title)}"><title>{e(title)}</title><line x1="430" y1="16" x2="430" y2="{h-12}" stroke="#8293a0"/>']
    for i,(k,x) in enumerate(vals):
        y=18+i*27;w=225*abs(x)/mx;start=430 if x>=0 else 430-w
        out.append(f'<text x="5" y="{y+13}" font-size="12">{e(k[:32])}</text><rect x="{start:.3f}" y="{y}" width="{w:.3f}" height="16" fill="{"#247b85" if x>=0 else "#a76b43"}"/><text x="{min(start+w+6,660):.3f}" y="{y+13}" font-size="11">{e(f"{x:.6g}")}</text>')
    out.append('</svg>')
    return '<h4>'+e(title)+'</h4>'+''.join(out)+(f'<p class="note">{omitted} more values in the source table.</p>' if omitted else '')


def _horizon(s):
    if s is None:return '<p class="warn">No confirmed horizon summary.</p>'
    if s.get('status') in ('CTMC_ONLY','CTMC_UNAVAILABLE'):
        return ('<p class="warn">'+e(s['status'])+' — '+e(s.get('reason'))+'. Point projection only, no spatial map or ensemble interval.</p>'+table(['Class','Initial ha','CTMC ha','Change ha','Target cells'],[(r['class_code'],r['initial_area_ha'],r['ctmc_area_ha'],r['delta_area_ha'],r['target_count']) for r in s['classes']])+_chart('Nominal CTMC area change (ha)',[(r['class_code'],r['delta_area_ha']) for r in s['classes']]))
    q=s['quantities'];valid=s['validity'];classes=q['classes'];rows=[]
    for r in classes:
        for kind in ('ctmc','target','flus'):
            d=r['distributions'][kind]['ha'];rows.append((r['code'],kind.upper(),r['initial_ha'],d['n'],d['mean'],d['lower'],d['upper'],r['distributions'][kind]['delta_ha']['mean']))
    nominal=table(['Class','Origin ha','Nominal CTMC ha','Mean target ha','Mean FLUS ha','Modal map ha','Medoid map ha'],[(r['code'],r['initial_ha'],*((r['central'].get(k) or {}).get('ha') for k in ('base_ctmc','target','flus','modal','medoid'))) for r in classes])
    stability=table(['Prefix','Valid Q','Valid L','Mean TV','Modal disagreement','Max MCSE'],[(r['prefix'],r['B_Q'],r['B_L'],(r.get('TV') or {}).get('mean'),r.get('mode_disagreement'),r.get('max_mcse')) for r in s.get('stability') or []])
    return ('<p>Simulation domain: '+value(q['domain_ha'])+' ha. Planned realizations: '+value(valid['planned'])+'.</p>'+table(['Validity category','Count'],valid['counts'].items())+'<h4>Nominal and ensemble central quantities</h4>'+nominal+'<h4>Uncertainty by class and quantity type</h4>'+table(['Class','Quantity','Initial ha','Valid n','Mean ha','2.5% ha','97.5% ha','Mean change ha'],rows)+_chart('FLUS mean area change (ha; valid spatial members)',[(r['code'],r['distributions']['flus']['delta_ha']['mean']) for r in classes])+details('Quota discrepancy and representative maps',{'quota_error_fraction':q['quota_error_fraction'],'representative':q['representative']})+details('Spatial uncertainty and valid member selection',{'spatial':s.get('spatial'),'selection':s.get('selection')})+'<h4>Ensemble prefix stability</h4>'+stability+details('Full preview of stability diagnostics',s.get('stability')))


def _validation(md):
    if md is None:return '<p class="warn">Independent holdout results unavailable.</p>'
    body='<h4>Independent holdout evaluation</h4>'+table(['Evaluation year','Valid observed cells','Coverage fraction'],[(md.get('year'),md.get('n_v'),md.get('coverage'))])
    if md.get('status')=='CTMC_ONLY_VALIDATION':
        body+='<p class="warn">CTMC-only validation: no spatial accuracy metrics.</p>'+table(['Quantity evaluation','QD'],[(k,(md.get(k) or {}).get('QD')) for k in ('base_ctmc','persistence')])
    else:
        metrics=('OA','kappa','macro_F1','TD','QD','AD','FoM')
        rows=[]
        for k in metrics:
            def point(d):
                x=d or {};return (x.get('change') or {}).get(k) if k=='FoM' else x.get(k)
            sd=(md.get('summary') or {});d=((sd.get('change') or {}) if k=='FoM' else sd).get(k) or {}
            rows.append((k,point(md.get('persistence')),point(md.get('modal')),d.get('n'),d.get('mean'),d.get('lower'),d.get('upper')))
        body+=table(['Metric','Persistence','Modal map','Valid n','Ensemble mean','2.5%','97.5%'],rows)
    return body+details('Holdout diagnostics and provenance',{k:x for k,x in md.items() if k!='per_id'})


def _csv_preview(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f);headers=next(reader,[]);rows=[]
        for i,r in enumerate(reader):
            if i>=LIMIT:break
            rows.append(r)
    return table(headers,rows)+'<p class="note">Preview: at most 40 rows; complete data in CSV.</p>'


def _interval_chart(title,rows):
    """Empirical intervals with true signed scale; no data shown as zero."""
    valid=[(str(label),d) for label,d in rows if isinstance(d,dict) and all(type(d.get(k)) in (float,int) and math.isfinite(d[k]) for k in ('mean','lower','upper'))]
    if not valid:return '<p class="note">'+e(title)+' — no finite ensemble intervals available.</p>'
    omitted=max(0,len(valid)-30);valid=valid[:30]
    lo=min(0.,*(min(d['lower'],d['mean']) for _,d in valid));hi=max(0.,*(max(d['upper'],d['mean']) for _,d in valid));span=hi-lo or 1.
    x=lambda n:310+390*(n-lo)/span
    h=55+27*len(valid);parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {h}" role="img" aria-label="{e(title)}"><title>{e(title)}</title><line x1="{x(0):.3f}" y1="12" x2="{x(0):.3f}" y2="{h-28}" stroke="#8293a0"/>']
    for i,(name,d) in enumerate(valid):
        y=22+27*i;a,b,c=(x(d[k]) for k in ('lower','upper','mean'))
        parts.append(f'<text x="5" y="{y+4}" font-size="11">{e(name[:45])}</text><line x1="{a:.3f}" x2="{b:.3f}" y1="{y}" y2="{y}" stroke="#247b85" stroke-width="3"/><circle cx="{c:.3f}" cy="{y}" r="4" fill="#18364b"><title>{e(str(d["mean"]))} [{e(str(d["lower"]))}, {e(str(d["upper"]))}]</title></circle>')
    parts.append(f'<text x="310" y="{h-7}" font-size="11">{lo:.5g} ha</text><text x="700" y="{h-7}" text-anchor="end" font-size="11">{hi:.5g} ha</text></svg>')
    return '<h4>'+e(title)+'</h4><p class="note">Dot = mean; line = empirical 2.5–97.5% interval. Valid FLUS members only.</p>'+''.join(parts)+(f'<p class="note">{omitted} additional rows in source data.</p>' if omitted else '')


def _additional_charts(d,files):
    body=''
    if 'class_groups.json' in files:
        data=json.loads((d/'class_groups.json').read_text(encoding='utf-8'))
        rows=[(f"{r['year']} / {g['group']}",g.get('delta_ha')) for r in data if r['kind']=='flus' for g in r['groups']]
        body+=_interval_chart('Group area change (ha)',rows)
    if 'zones.json' in files:
        data=json.loads((d/'zones.json').read_text(encoding='utf-8'))
        rows=[(f"{r['zone_system']} / {z['zone_code']} / {r['year']} / {g['group']}",g.get('delta_ha')) for r in data for z in r['zones'] for g in z['groups']]
        body+=_interval_chart('Zonal group area change (ha)',rows)
    if 'group_maps.json' in files:
        body+=details('Group membership uncertainty maps (valid spatial members only)',json.loads((d/'group_maps.json').read_text(encoding='utf-8')))
    return body


def _post(root,l):
    base=root/'08_Postprocessing';out=[]
    if not base.exists():return '<p>No in-run additional analyses found.</p>'
    if base.resolve()!=base:return '<p class="warn">Linked postprocessing directory ignored.</p>'
    # Only direct published output bundles. No arbitrary paths from manifests.
    for d in sorted(base.iterdir()):
        if d.name.startswith('.') or not d.is_dir() or d.resolve()!=d:continue
        try:
            mp=d/'manifest.json'
            if not _safe_file(mp):raise IntegrityError('Missing regular manifest')
            md=json.loads(mp.read_text(encoding='utf-8'))
            if md['source_run']!=l.run or md['source_manifest']!=l.manifest_digest:raise IntegrityError('Source run mismatch')
            if not md['source_versions']:raise IntegrityError('Missing source version references')
            for ref in md['source_versions']:
                t=TaskId(**ref['task']);row=l.task(t);v=l.version_metadata(ref['version'])
                if t.run!=l.run or row['state']!='TERMINAL' or row['result']!=v.id or v.task_key!=t.key or v.digest!=ref['digest']:raise IntegrityError('Source version mismatch')
            for n,f in md['files'].items():
                if Path(n).name!=n or '/' in n or '\\' in n or not _safe_file(d/n) or asdict(file_identity(d/n))!=f:raise IntegrityError('Postprocessing file identity mismatch')
            body='<h3>'+e(d.name)+'</h3><p>Phase: '+value(md['phase'])+' · Horizons: '+value(md['years'])+'</p>'+details('Group, zone and coverage metadata',{k:md.get(k) for k in ('availability','group_metadata','groups','zone_systems','zone_availability','zone_note')})
            for n in ('nominal_class_groups.csv','class_groups.csv','zone_coverage.csv','zone_quantities.csv','paired_zone_years.csv'):
                if n in md['files']:body+='<h4>'+e(n)+'</h4>'+_csv_preview(d/n)
            body+=_additional_charts(d,md['files'])
            body+='<p>'+ ' · '.join(_link(root,d/n,n) for n in sorted(md['files']))+' · '+_link(root,mp,'manifest.json')+'</p>'
            out.append(body)
        except (OSError,ValueError,TypeError,KeyError,IntegrityError) as exc:
            out.append('<p class="warn">'+e(d.name)+': excluded — '+e(exc)+'</p>')
    return ''.join(out) or '<p>No in-run additional analyses found.</p>'


def _posthoc(root, l):
    """Link only terminal, source-bound auxiliary ledger products."""
    import re, sqlite3
    from prediktor_core.storage import Ledger
    base=root/'07_Sensitivity'
    if not base.is_dir() or base.resolve()!=base:return '<p>No confirmed post-hoc sensitivity results.</p>'
    out=[]
    for d in sorted(base.iterdir()):
        if not re.fullmatch(r'(Sensitivity|Scenario)_[0-9a-f]{12}',d.name) or not d.is_dir() or d.resolve()!=d:continue
        try:
            mp=d/'manifest.json';db=d/'Internal/Database/ledger.sqlite3'
            if not _safe_file(mp) or not _safe_file(db):raise IntegrityError('Missing completed auxiliary evidence')
            md=json.loads(mp.read_text(encoding='utf-8'))
            expected='m11_posthoc_v1' if d.name.startswith('Sensitivity_') else 'scenario_v1'
            if md['protocol']!=expected or md['source_run']!=l.run or md['source_manifest']!=l.manifest_digest or md['state'] not in STATES[:2]:raise IntegrityError('Auxiliary source or state differs')
            with Ledger(db.parent) as aux:
                aux.db.execute('PRAGMA query_only=ON')
                am=aux.manifest()
                if aux.manifest_digest!=md['request_digest'] or am['source_run']!=l.run or am['source_manifest']!=l.manifest_digest:raise IntegrityError('Auxiliary ledger identity differs')
                if aux.db.execute('SELECT state FROM lifecycle').fetchone()[0]!=md['state']:raise IntegrityError('Auxiliary ledger not completed')
                for ref in am['source_versions']:
                    t=TaskId(**ref['task']);row=l.task(t);v=l.version_metadata(ref['version'])
                    if t.run!=l.run or row['state']!='TERMINAL' or row['result']!=v.id or v.task_key!=t.key or v.digest!=ref['digest']:raise IntegrityError('Source version mismatch')
                # Match every published file to its confirmed terminal export.
                from prediktor_core.sensitivity.dispatch import export_target
                confirmed={};summaries={};horizons=[]
                for ident,vid in aux.db.execute("SELECT identity,result FROM tasks WHERE state='TERMINAL'"):
                    t=TaskId(**json.loads(ident));dest=export_target(d,t) if expected=='m11_posthoc_v1' else (d/'Results'/str(t.year) if t.stage=='sensitivity_export' else None)
                    if dest is None:continue
                    v=aux.confirmed(t)
                    if v is None or v.id!=vid:raise IntegrityError("Auxiliary export pointer differs")
                    if t.stage=='sensitivity_batch_summary':summaries[t.scenario]={'status':v.metadata['status'],'reason':v.metadata.get('reason')}
                    if t.stage=='sensitivity_export':horizons.append(v.metadata)
                    for f in v.files:confirmed[(dest/f['name']).relative_to(d).as_posix()]={k:f[k] for k in ('sha256','size_bytes')}
                if confirmed!=md['products']:raise IntegrityError('Auxiliary product inventory differs')
                if expected=='m11_posthoc_v1' and summaries!=md['analyses']:raise IntegrityError('Auxiliary summary differs')
                if expected=='scenario_v1' and sorted(horizons,key=lambda x:x['year'])!=sorted(md['horizons'],key=lambda x:x['year']):raise IntegrityError('Auxiliary horizon summary differs')
            for rel,identity in confirmed.items():
                p=d/rel
                if not p.is_relative_to(d) or '..' in Path(rel).parts or not _safe_file(p) or asdict(file_identity(p))!=identity:raise IntegrityError('Auxiliary product missing or changed')
            body='<h3>'+e(d.name)+'</h3>'+details('Confirmed outcomes',md.get('analyses',md.get('horizons')))
            body+='<p>'+' · '.join(_link(root,d/rel,rel) for rel in sorted(confirmed))+' · '+_link(root,mp,'manifest.json')+'</p>'
            out.append(body)
        except (OSError,ValueError,TypeError,KeyError,IntegrityError,sqlite3.Error) as exc:out.append('<p class="warn">'+e(d.name)+': excluded — '+e(exc)+'</p>')
    return ''.join(out) or '<p>No confirmed post-hoc sensitivity results.</p>'


def render(l,root,importance_rows=None):
    root=Path(root).resolve();state=l.db.execute('SELECT state FROM lifecycle').fetchone()[0]
    if state not in STATES:raise IntegrityError('Summary requires a terminal run')
    manifest=l.manifest();plan=None
    if 'm11_plan_digest' in manifest:
        from prediktor_core.execution.plan_v2 import read_frozen_plan
        plan=read_frozen_plan(l)
    confirmed={};provenance=[];counts=Counter()
    wanted={'verify','base_ctmc','rf','npi','export','sensitivity_batch_summary','predictor_batch_export','flus_oat_export'}
    for row in l.db.execute('SELECT identity,state,outcome,valid FROM tasks ORDER BY identity'):
        t=TaskId(**json.loads(row['identity']));counts[(t.phase,row['state'],row['outcome'])]+=1
        if t.stage not in wanted or t.phase not in ('validation','final') or row['state']!='TERMINAL':continue
        v=l.confirmed(t)
        if v is None:raise IntegrityError('Terminal report source missing')
        confirmed[t]=v;provenance.append((t.phase,t.stage,t.scenario,t.year,v.id,v.digest,row['outcome'],bool(row['valid'])))
    sections=[];sections.append(('setup','Inputs and model configuration',details('Frozen run manifest and numerical profile',manifest)+ (details('Frozen M1.1 workflow and sensitivity plan',plan) if plan is not None else '')+'<p>CTMC: global quantity projection; Random Forest: spatial suitability; Modified FLUS: spatial allocation. Each horizon starts from the observed phase origin. Future results are projections, not measured accuracy.</p>'))
    if 'rf_methodology' in manifest:
        sections[0]=(sections[0][0],sections[0][1],'<p class="warn">Experimental M1.2 RF candidate. Not an unmodified M1.1 reference run. CTMC, NPI and ensemble scientific settings remain as specified in the numerical profile.</p>'+sections[0][2])
    if 'ctmc_numerical_policy' in manifest:
        sections[0]=(sections[0][0],sections[0][1],'<p class="warn">Experimental Newton CTMC numerical solver (forward with centered restart); original likelihood and convergence criterion retained. Convergence does not establish identifiability or global optimality.</p>'+sections[0][2])
    if 'allocation_methodology' in manifest:
        sections[0]=(sections[0][0],sections[0][1],'<p class="warn">Experimental endpoint-reservation allocation; not original Modified FLUS. Fixed largest-remainder margins, no quota relaxation. Temporal results on development data are not independent scientific verification.</p>'+sections[0][2])
    for phase in ('validation','final'):
        items={t:v for t,v in confirmed.items() if t.phase==phase}
        expected=next((p for p in plan['phases'] if p['phase']==phase),None) if plan else None
        if not items and expected is None:continue
        label='Independent temporal validation' if phase=='validation' else 'Future prediction'
        body=''
        for stage,title in [('verify','Verified inputs and spatial domains'),('base_ctmc','CTMC calibration and nominal projections'),('rf','Random Forest and predictor importance'),('npi','Spatial bootstrap block selection')]:
            md=next((v.metadata for t,v in items.items() if t.stage==stage),None)
            body+='<h3>'+e(title)+'</h3>'
            if md is None:body+='<p class="note">No confirmed result.</p>';continue
            if stage=='rf':
                if 'rf_strategy' in md:body+='<p>RF strategy: '+e(md['rf_strategy'])+'</p>'
                if 'screening' in md:body+=details('Multistage RF selection',{'selected':md['screening']['selected'],'stages':md['screening']['stages'],'evaluations':len(md['screening']['records'])})
                body+=details('Spatial cross-validation metrics and frozen parameters',{k:md.get(k) for k in ('metrics','parameters','n_rf','class_codes','encoded_width','future_diagnostics')})
                pi=md.get('permutation_importance',[]);body+=table(['Predictor','Mean Δ Brier','SD'],[(p['predictor'],p['mean'],p['sd']) for p in pi])+_chart('Grouped permutation importance (Δ Brier; not causal)',[(p['predictor'],p['mean']) for p in pi])
                if importance_rows is not None and pi:
                    rf=next(v for t,v in items.items() if t.stage=='rf')
                    importance_rows.extend((phase,p['predictor'],p['mean'],p['sd'],json.dumps(p['differences']),json.dumps(p['movable_fraction']),json.dumps(p['changed_fraction']),rf.id,rf.digest) for p in pi)
                    body+='<p><a href="Predictor_importance.csv">Complete predictor importance CSV</a></p>'
            elif stage=='verify':
                grid=md.get('grid') or {}
                body+=table(['Origin year','Target years','Classes','Calibration cells','Simulation cells','RF samples','Rows','Columns'],[(md.get('origin'),md.get('target_years'),md.get('class_codes'),md.get('n_cal'),md.get('n_sim'),md.get('n_rf'),grid.get('rows'),grid.get('cols'))])
                body+=table(['Historical year','Raster','Band','Valid cells'],[(r['year'],r['raster'].get('path'),r['raster'].get('band'),r['raster'].get('valid_cells')) for r in md.get('historical_lulc',[])])
                for w in md.get('warnings',[]):body+='<p class="warn">'+e(w)+'</p>'
                body+=details(title+' — technical data',md)
            elif stage=='base_ctmc':
                body+=table(['Fit status','Historical years','Interval durations (yr)'],[(md.get('status'),md.get('years'),md.get('durations'))])
                if md.get('generator') is not None:body+=table(['From / To',*md['class_codes']],[(k,*r) for k,r in zip(md['class_codes'],md['generator'])])
                body+=table(['Target year','Projection status','Nominal fractions','Target cells'],[(r['year'],r['status'],r.get('fractions'),r.get('quotas')) for r in md.get('projections',[])])+details(title+' — technical data',md)
            else:body+=details(title+' — technical data',md)
        ex=sorted(((t,v) for t,v in items.items() if t.stage=='export'),key=lambda a:a[0].year)
        for t,v in ex:
            body+='<h3>Horizon '+e(t.year)+'</h3>'+_horizon(_json(l,v,'summary.json'))
            if phase=='validation':
                body+=_validation(_json(l,v,'validation.json'))
            target=root/('05_Validation' if phase=='validation' else '06_Future_Prediction')/str(t.year)
            body+=_files(root,l,v,target)
        if not ex:body+='<p class="warn">No confirmed horizon export.</p>'
        body+='<h3>Sensitivity analyses</h3>'
        for kind in ('predictor','temporal','spatial'):
            v=next((v for t,v in items.items() if t.stage=='sensitivity_batch_summary' and t.scenario==kind),None)
            spec=next((a for a in expected['analyses'] if a['analysis']==kind),None) if expected else None
            status=v.metadata.get('status') if v else ('NOT_REQUESTED' if spec and spec['status']=='NOT_REQUESTED' else 'NO_CONFIRMED_RESULT')
            body+='<h4>'+e(kind.title())+' — '+e(status)+'</h4>'
            if v:
                from prediktor_core.sensitivity.dispatch import export_target
                t=next(t for t,x in items.items() if x is v)
                body+=details('Confirmed sensitivity summary',v.metadata)+_files(root,l,v,export_target(root,t))
                csvfile=next((f for f in v.files if f['name'].endswith('.csv')),None)
                if csvfile:body+=_csv_preview(l.root/csvfile['path'])
            elif spec:body+=details('Planned analysis',spec)
        from prediktor_core.sensitivity.dispatch import export_target
        for t,v in sorted(items.items(),key=lambda x:(x[0].scenario,x[0].year)):
            if t.stage in ('predictor_batch_export','flus_oat_export'):
                body+='<details><summary>'+e(f'{t.scenario} — {t.year} confirmed files')+'</summary>'+_files(root,l,v,export_target(root,t))+'</details>'
        sections.append((phase,label,body))
    sections.append(('extra','Additional group and zonal analyses',_post(root,l)))
    sections.append(('posthoc','Post-hoc sensitivity and future scenarios',_posthoc(root,l)))
    sections.append(('technical','Reproducibility and technical evidence','<p>Source manifest SHA-256: '+e(l.manifest_digest)+'</p><p>Reporter version: '+e(__version__)+'</p>'+table(['Phase','Task state','Outcome','Count'],[(*k,n) for k,n in sorted(counts.items(),key=lambda x:str(x[0]))])+table(['Phase','Stage','Scenario','Year','Version','SHA-256','Outcome','Valid'],provenance)+'<p class="note">This report checks the confirmed artifacts it reads and any linked public copies. It is not a full numerical audit or proof of model accuracy. Primary ledger, CSV, JSON and GeoTIFF remain authoritative.</p>'))
    nav='<nav aria-label="Report sections">'+''.join(f'<a href="#{e(i)}">{e(t)}</a>' for i,t,_ in sections)+'</nav>'
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:; base-uri \'none\'; form-action \'none\'"><title>'+TITLE+'</title><style>'+CSS+'</style></head><body><main><header><h1>'+TITLE+'</h1><p class="badge">'+e(state)+'</p><p>Run '+e(l.run)+'</p><p>95% intervals are empirical ensemble uncertainty intervals on the stated valid subsets, not confidence guarantees. N/A is unavailable, not zero.</p></header>'+nav+''.join(section(*s) for s in sections)+'<footer>Offline report • no external dependencies • see primary outputs for complete numerical precision and rows.</footer></main></body></html>'


def write_report(l,root):
    root=Path(root).resolve();folder=root/'Reports';p=folder/'Summary.html'
    if folder.resolve()!=folder or (p.exists() and not _safe_file(p)) or p.is_symlink():raise IntegrityError('Unsafe report path')
    importance=[];html=render(l,root,importance_rows=importance);folder.mkdir(exist_ok=True)
    csv_path=folder/'Predictor_importance.csv'
    if csv_path.is_symlink() or (csv_path.exists() and not _safe_file(csv_path)):raise IntegrityError('Unsafe predictor importance path')
    tmp=None
    try:
        if importance:
            with NamedTemporaryFile(mode='w',encoding='utf-8',newline='',dir=folder,prefix='.importance-',delete=False) as f:
                tmp=Path(f.name);w=csv.writer(f);w.writerow(['phase','predictor','mean_delta_brier','sd_delta_brier','differences','movable_fraction','changed_fraction','rf_version','rf_sha256']);w.writerows(importance);f.flush();os.fsync(f.fileno())
            os.replace(tmp,csv_path)
        elif csv_path.exists():csv_path.unlink()  # Derived report, not primary science output.
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode='w',encoding='utf-8',newline='\n',dir=folder,prefix='.summary-',delete=False) as f:
            tmp=Path(f.name);f.write(html);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    return {'status':'REPORT_WRITTEN','path':str(p),'sha256':file_identity(p).sha256,'predictor_importance_csv':str(csv_path) if importance else None}


def try_report(l,root):
    """Presentation failure must not change the confirmed science run state."""
    try:return write_report(l,root)
    except Exception as exc:return {'status':'REPORT_FAILED','error':str(exc),'note':'Existing HTML, if any, may be stale. Regenerate after correcting the issue.'}


def regenerate_report(workdir):
    from prediktor_core.storage import Ledger
    from prediktor_core.execution.project_snapshot import managed_writer,reject_archived
    root=Path(workdir).resolve();reject_archived(root)
    with managed_writer(root),Ledger(root/'Internal/Database') as l:
        l.db.execute('PRAGMA query_only=ON')
        return write_report(l,root)
