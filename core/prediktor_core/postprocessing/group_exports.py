"""Whole-domain nominal points, separate from sampled ensemble distributions."""
import csv
import json
import numpy as np
from prediktor_core.ensemble.quantities import fractions
from prediktor_core.flus.contracts import require_quotas
from prediktor_core.common.exceptions import IntegrityError
from .paired_quantities import class_groups


def nominal_groups(base,v,year,groups,kinds):
    m=v.domains.simulation_mask;N=int(m.sum());K=v.classes.size;area=v.domains.grid.cell_area_m2/10000
    initial=np.bincount(v.initial_lulc[m],minlength=K)
    if not np.array_equal(initial,base['origin_counts']):raise IntegrityError('Nominal origin count mismatch')
    p=next((p for p in base['projections'] if p['year']==year),{})
    rows=[]
    for kind in ('ctmc','target'):
        if kind not in kinds:continue
        raw=p.get('fractions' if kind=='ctmc' else 'quotas')
        x=None if raw is None else fractions(raw,K)*N if kind=='ctmc' else require_quotas(np.asarray(raw),N)
        if x is not None and x.shape!=(K,):raise IntegrityError('Nominal class axis mismatch')
        for name,ix in class_groups(v,groups).items():
            origin=int(initial[list(ix)].sum());n=None if x is None else float(x[list(ix)].sum())
            rows.append(dict(year=year,kind=kind,group=name,codes=[v.classes.codes[i] for i in ix],
                status='UNAVAILABLE' if n is None else 'POINT_ONLY',reason=p.get('status','CTMC_CALIBRATION_FAILURE') if n is None else None,
                domain_cells=N,initial_ha=origin*area,ha=None if n is None else n*area,
                fraction=None if n is None else n/N,delta_ha=None if n is None else (n-origin)*area,
                delta_pp=None if n is None else (n-origin)*100/N,relative_change_percent=None if n is None or not origin else (n-origin)*100/origin))
    return rows


def write_group_csvs(stage,quantities,pairs,points,phase):
    """Long-form tables; an undefined value is blank, not 0."""
    stat_fields=('n','mean','sd','minimum','maximum','median','lower','upper','width','mcse_mean')
    fields=['phase','year','year_a','year_b','kind','status','reason','domain_cells','planned','B_pair','group','codes','metric','initial_ha',*stat_fields]
    def rows(items,paired):
        for item in items:
            for g in item['groups']:
                stats={k:g[k] for k in ('ha','fraction','delta_ha','delta_pp','relative_change_percent') if k in g}
                stats.update({k:v for k,v in g.get('endpoint_membership',{}).items() if k!='per_id'})
                for metric,d in stats.items():
                    d=d or {}
                    yield {**{k:item.get(k) for k in ('year','year_a','year_b','kind','status','reason','domain_cells','planned','B_pair')},'phase':phase,
                        'group':g['group'],'codes':json.dumps(g['codes']),'metric':('difference_'+metric if paired else metric),'initial_ha':g.get('initial_ha'),**{k:d.get(k) for k in stat_fields}}
    files=[]
    for name,items,paired in [('class_groups.csv',quantities,False),('paired_year_groups.csv',pairs,True)]:
        with (stage/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows(items,paired))
        files.append(name)
    with (stage/'nominal_class_groups.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['phase','year','kind','group','codes','status','reason','domain_cells','initial_ha','ha','fraction','delta_ha','delta_pp','relative_change_percent']);w.writeheader()
        w.writerows(dict(p,phase=phase,codes=json.dumps(p['codes'])) for p in points)
    return files+['nominal_class_groups.csv']
