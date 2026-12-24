"""Durable original CTMC output when an ensemble cannot be constructed.

A point projection is not a bootstrap member, quota or spatial map. No
synthetic realization IDs or fabricated uncertainty products are produced.
"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.ctmc.report import plain
from .identity import TaskId, cache_key
from .lifecycle import Outcome


def _json(path, data):
    path.write_text(json.dumps(plain(data), ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


def _projection(v, base, year):
    if base['generator'] is None:
        return {'year':year,'horizon':float(year-v.origin),'status':'CTMC_CALIBRATION_FAILURE',
                'message':'Original CTMC calibration failed','fractions':None,
                'transition_probabilities':None,'expected_endpoint_counts':None,'quotas':None}
    return next(p for p in base['projections'] if p['year']==year)


def _validation(config, v, projection):
    # Called only after the original model and no-NBB decision are confirmed.
    from prediktor_core.inputs.verification import evaluation_inputs
    observed, mask, union = evaluation_inputs(config, v)
    n=int(mask.sum()); full=n==v.domains.n_sim
    out={'year':projection['year'],'classes':union.codes,'n_v':n,
         'coverage':n/v.domains.n_sim,'observed_identity':observed.metadata(),
         'ctmc_comparable':full and projection['fractions'] is not None,
         'base_ctmc':None,'persistence':None,'probability':None,'modal':None,
         'agreement':None,'per_id':None,'bootstrap_intervals':None,
         'status':'CTMC_ONLY_VALIDATION'}
    if not full:
        out['reason']='EMPTY_EVALUATION_DOMAIN' if not n else 'PARTIAL_EVALUATION_DOMAIN'
        return out
    if projection['fractions'] is None:
        out['reason']='CTMC_PROJECTION_UNAVAILABLE';return out
    mapping=np.searchsorted(union.codes,v.classes.codes)
    obs=np.bincount(union.encode(observed.values,mask)[mask],minlength=union.size)/n
    pred=np.zeros(union.size);pred[mapping]=projection['fractions']
    pers=np.zeros(union.size);pers[mapping]=np.bincount(v.initial_lulc[mask],minlength=v.classes.size)/n
    def compare(a):
        d=a-obs
        return {'fractions':a.tolist(),'signed_error':d.tolist(),'absolute_error':abs(d).tolist(),'QD':float(abs(d).sum()/2)}
    out.update(observed_fractions=obs.tolist(),base_ctmc=compare(pred),persistence=compare(pers))
    out['base_ctmc']['improvement_over_persistence']=out['persistence']['QD']-out['base_ctmc']['QD']
    return out


def export_ctmc_only(life, config, v, base, year, *, reason):
    l=life.ledger
    parent=TaskId(l.run,v.phase,'base_ctmc');confirmed=l.confirmed(parent)
    if confirmed is None or confirmed.metadata!=base:
        raise IntegrityError('Original CTMC report must be confirmed first')
    parents=[parent]
    if reason=='NO_NBB':
        npi=TaskId(l.run,v.phase,'npi',variant='exp0');decision=l.confirmed(npi)
        if decision is None or decision.metadata['status']!='NO_NBB' or decision.metadata['side'] is not None:
            raise IntegrityError('Missing confirmed NO_NBB decision')
        parents.append(npi)
    elif reason!='CTMC_CALIBRATION_FAILURE' or base['generator'] is not None:
        raise IntegrityError('Invalid CTMC-only reason')
    p=_projection(v,base,year);available=p['fractions'] is not None
    validation=_validation(config,v,p) if reason=='NO_NBB' and v.phase=='validation' else None
    t=TaskId(l.run,v.phase,'export',year=year)
    ck=cache_key('ctmc_only_export',inputs={'base':base,'reason':reason,'year':year,
        'observed':None if validation is None else validation['observed_identity']},parameters={},versions={'core':NUMERICAL_VERSION})
    l.register(t,ck,parents=parents)
    with TemporaryDirectory(dir=l.root,prefix='ctmc-only-') as d:
        root=Path(d)
        def work(*_):
            area=v.domains.grid.cell_area_m2/10000;N=v.domains.n_sim
            rows=[]
            for i,code in enumerate(v.classes.codes):
                f=p['fractions'][i] if available else None;initial=base['origin_counts'][i]
                rows.append({'class_code':code,'initial_count':initial,'initial_area_ha':initial*area,
                    'ctmc_fraction':f,'ctmc_area_ha':None if f is None else f*N*area,
                    'delta_area_ha':None if f is None else (f*N-initial)*area,
                    'target_count':None if p['quotas'] is None else p['quotas'][i]})
            summary={'phase':v.phase,'year':year,'status':'CTMC_ONLY' if available else 'CTMC_UNAVAILABLE',
                'reason':reason,'projection_status':p['status'],'projection_message':p['message'],
                'n_cal':v.domains.n_cal,'n_sim':N,'domain_ha':N*area,'classes':rows,
                'base_ctmc':p,'availability':{'original_generator':base['generator'] is not None,
                    'original_projection':available,'original_quota':p['quotas'] is not None,
                    'bootstrap':False,'flus':False,'uncertainty':False,'spatial_products':False},
                'validity':None,'spatial':None,'stability':None,'selection':None,'bootstrap_intervals':None,
                'note':'Original CTMC point projection only; no ensemble was planned or executed. Null denotes unavailable, not zero.'}
            _json(root/'summary.json',summary);_json(root/'ctmc_report.json',base)
            with (root/'ctmc_quantities.csv').open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
                writer.writerows({k:'N/A' if x is None else x for k,x in row.items()} for row in rows)
            if validation is not None:_json(root/'validation.json',validation)
            return Outcome('CTMC_ONLY_EXPORT_CONFIRMED' if available else 'CTMC_ONLY_PROJECTION_UNAVAILABLE',
                available,{'year':year,'reason':reason,'projection_status':p['status'],'observed_identity':None if validation is None else validation['observed_identity']},
                {path.name:path for path in root.iterdir()})
        return life.run_task(t,work)
