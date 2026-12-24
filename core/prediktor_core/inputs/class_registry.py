"""Read-only project class selector registry, not a calibration class axis."""
from pathlib import Path
import json
import numpy as np
from prediktor_core.common.exceptions import ConfigurationError, InvalidClassError
from prediktor_core.config.project import _unique_object, _bad_constant
from .raster_io import read_raster


def scan_registry(path):
    p=Path(path).resolve()
    try:d=json.loads(p.read_text(encoding='utf-8-sig'),object_pairs_hook=_unique_object,parse_constant=_bad_constant)
    except (OSError,ValueError) as e:raise ConfigurationError(str(e)) from e
    if not isinstance(d,dict) or set(d)!={'historical_lulc'} or not isinstance(d['historical_lulc'],list) or not d['historical_lulc']:
        raise ConfigurationError('Select at least one historical LULC raster')
    codes=set();maps=[];seen=set()
    for i,r in enumerate(d['historical_lulc'],1):
        if not isinstance(r,dict) or set(r)-{'year','path','band','available_year'} or type(r.get('year')) is not int or not 1<=r['year']<=9999 or not isinstance(r.get('path'),str) or not r['path'].strip():
            raise ConfigurationError(f'Historical LULC row {i}: year and raster required')
        if r['year'] in seen:raise ConfigurationError('Duplicate historical year')
        seen.add(r['year'])
        a=read_raster(p.parent/r['path'],r.get('band',1),categorical=True)
        cs=[int(c) for c in np.unique(a.values[a.valid])]
        if not cs:raise InvalidClassError(f'Historical LULC row {i}: no valid classes')
        codes.update(cs);maps.append({'year':r['year'],'class_codes':cs,'raster':a.metadata()})
    return {'status':'CLASS_REGISTRY_READ','class_codes':sorted(codes),'maps':maps,'ready_for_simulation':False,'note':'Project selector registry only; not a phase training axis or input verification.'}
