"""Explicit research-only entry point, not QGIS/legacy controller."""
import argparse,json
from pathlib import Path
from prediktor_core.execution.admission import load_execution_project
from prediktor_core.execution.m13_controller import Plan,run_phase,run_rolling
from prediktor_core.common.constants import ReferenceProfile
from prediktor_core.random_forest.training import RFParameters
from prediktor_core.flus.gaussian_endpoint import FieldSpec
from prediktor_core.ensemble.adaptive import PrecisionPlan
from prediktor_core.execution.regional_scope import RegionalPlan
from prediktor_core.config.project import _unique_object, _bad_constant
from prediktor_core.common.exceptions import IntegrityError


def read_plan(path):
    d=json.loads(Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=_unique_object,parse_constant=_bad_constant)
    if not isinstance(d,dict):raise IntegrityError('M1.3 plan must be a JSON object')
    if d.get('rf_parameters') is not None:d['rf_parameters']=RFParameters(**d['rf_parameters'])
    if d.get('field') is not None:d['field']=FieldSpec(**d['field'])
    for k in ('quantity_precision','spatial_precision'):
        if d.get(k) is not None:d[k]=PrecisionPlan(**dict(d[k],looks=tuple(d[k]['looks'])))
    if d.get('regional') is not None:
        r=d['regional'];d['regional']=RegionalPlan(**dict(r,scores=tuple(tuple(p) for p in r.get('scores',()))))
    if 'profile' in d:
        d['profile']=ReferenceProfile(**{k:tuple(v) if isinstance(v,list) else v for k,v in d['profile'].items()})
    return Plan(**d)


def main():
    p=argparse.ArgumentParser(description='Experimental M1.3 integrated Core; no production defaults')
    p.add_argument('project');p.add_argument('plan');p.add_argument('output');p.add_argument('--phase',required=True,choices=('validation','final','rolling'))
    a=p.parse_args();cfg=load_execution_project(a.project);plan=read_plan(a.plan);root=Path(a.output)
    report=run_rolling(cfg,root,plan) if a.phase=='rolling' else run_phase(cfg,a.phase,root,plan)
    print(json.dumps({'state':report.get('state',report.get('status')),'output':str(root.resolve()),'quantity_count':report.get('quantity_count'),'spatial_count':len(report.get('spatial_ids',[]))},indent=2))

if __name__=='__main__':main()
