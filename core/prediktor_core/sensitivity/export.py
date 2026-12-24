"""Explicit sensitivity output, never overwriting a reference or prior export."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from .products import summarize_sensitivity,paired_zones


def export_sensitivity(v,ref_rf,alt_rf,reference,alternative,year,target,*,zone_path=None,zone_band=1,include_mcse=False,validation_config=None):
    from prediktor_core.execution.controller import _tiff,_write_json
    target=Path(target)
    if target.exists():raise IntegrityError('Sensitivity export already exists')
    p=summarize_sensitivity(v,ref_rf,alt_rf,reference,alternative,year)
    if validation_config is not None:
        from .paired_validation import paired_validation
        p['paired_validation']=paired_validation(validation_config,v,reference,alternative,p)
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent,prefix='sensitivity-stage-') as d:
        root=Path(d)/'result';root.mkdir()
        maps={'RF_TV':p['RF_TV']}
        if p['B_pair']:
            maps.update({name:p[k] for name,k in [('Delta_Probability','delta_probability'),('Probability_TV','TV'),('Paired_Disagreement','paired_disagreement'),('Delta_Change','delta_change'),('Delta_Entropy','delta_entropy')]})
            if include_mcse and p['class_mcse'] is not None:maps['Class_MCSE']=p['class_mcse']
            for name,key in [('Reference_Mode','reference'),('Alternative_Mode','alternative')]:_tiff(root/(name+'.tif'),v,p[key]['mode'],categorical=True)
        for name,arr in maps.items():_tiff(root/(name+'.tif'),v,arr)
        def compact(x):
            if isinstance(x,dict):return {k:compact(y) for k,y in x.items() if not isinstance(y,np.ndarray) or k=='mean_shift'}
            return x
        _write_json(root/'sensitivity.json',compact(p))
        if zone_path is not None:_write_json(root/'paired_zones.json',paired_zones(v,reference,alternative,year,zone_path,band=zone_band))
        if target.exists():raise IntegrityError('Sensitivity export already exists')
        os.rename(root,target)
    return target
