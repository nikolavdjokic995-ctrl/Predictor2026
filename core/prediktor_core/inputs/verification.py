"""Module 1 phase-specific input verification; no model calibration or evaluation."""
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from prediktor_core.common.types import ClassRegistry, DomainSpec, immutable_array
from prediktor_core.common.exceptions import (InputVerificationError, MissingDataError,
    InvalidClassError, TemporalInputError, IntegrityError)
from .raster_io import read_raster, require_same_grid, RasterData
from .temporal import select_historical, select_future
from .identity import configuration_digest, file_identity

@dataclass(frozen=True, slots=True, eq=False)
class VerifiedPhase:
    phase: str
    origin: int
    targets: tuple[int,...]
    domains: DomainSpec
    classes: ClassRegistry
    historical: tuple[tuple[int,RasterData],...]
    history_predictors: tuple[tuple[int,str,RasterData],...]
    future_predictors: tuple[tuple[int,str,RasterData],...]
    rf_masks: tuple[tuple[int,np.ndarray],...]
    initial_lulc: np.ndarray
    no_change: np.ndarray
    destination_masks: tuple[tuple[int,np.ndarray],...]
    transition_allowed: np.ndarray
    metadata: dict  # exported as canonical JSON snapshot; not used as numerical input

    def manifest(self):
        return {**self.metadata, 'phase':self.phase,'origin':self.origin,'target_years':list(self.targets),
                'grid':asdict(self.domains.grid),'class_codes':list(self.classes.codes),
                'n_cal':self.domains.n_cal,'n_sim':self.domains.n_sim,
                'n_rf':sum(int(m.sum()) for _,m in self.rf_masks),
                'ready_for_simulation':False,'status':'INPUTS_VERIFIED'}


def verify_phase(config, phase, *, strict_holdout=False):
    from .portable import portable_root,bind_raster
    portable=portable_root(config)
    d=config.to_dict(); records=d['historical_lulc']; predictors=d['predictors']
    c=d['constraints']
    universal=c if d['schema_version']=='2.0' else None
    if universal is not None:c={'no_change':None,'prohibit_destination':[],'prohibit_transition':[]}
    if phase=='validation':
        if len(records)<3: raise InputVerificationError('Independent validation requires at least three historical maps')
        history=records[:-1]; targets=(records[-1]['year'],)
    elif phase=='final': history=records; targets=tuple(sorted(d['prediction']['target_years']))
    else: raise InputVerificationError(f'Unknown phase: {phase}')
    origin=history[-1]['year']; cache={}; grid=None; warnings=[]
    def load(r, categorical):
        nonlocal grid
        path=config.resolve_path(r['path']); band=r.get('band',1); key=(str(path),band,categorical)
        if key not in cache: cache[key]=bind_raster(read_raster(path,band,reference=grid,categorical=categorical),portable)
        data=cache[key]
        if grid is None: grid=data.grid
        return data
    maps=[]
    for r in history:
        if r.get('available_year',r['year'])>origin or r.get('available_year',r['year'])<r['year']:
            raise TemporalInputError(f"LULC {r['year']} has incompatible availability at origin {origin}")
        maps.append((r['year'],load(r,True)))
    cal=np.logical_and.reduce([x.valid for _,x in maps]); sim=maps[-1][1].valid.copy()
    if not cal.any() or not sim.any(): raise MissingDataError('Empty calibration or simulation domain')
    domains=DomainSpec(grid,cal,sim)
    # Only maps of this phase contribute to the model class axis.
    codes=sorted({int(k) for _,r in maps for k in np.unique(r.values[r.valid])})
    registry=ClassRegistry(tuple(codes)); initial=registry.encode(maps[-1][1].values,sim)
    cal_codes={int(k) for _,r in maps for k in np.unique(r.values[cal])}
    for k in codes:
        if k not in cal_codes: warnings.append(f'Class {k} absent from common CTMC calibration mask; identification requires later diagnostics')
    if not np.array_equal(cal,sim): warnings.append('Calibration and simulation domains differ; no automatic shrinkage')
    if len(records)<3: warnings.append('Two historical maps: no independent temporal validation')
    source_links=[]; hp=[]; fp=[]; rf_masks=[]; rf_counts=np.zeros(registry.size,dtype=np.int64)
    def predictor_data(p, r, link, year, role):
        data=load(r,p['kind']=='categorical')
        source_links.append({'predictor':p['id'],'predictor_kind':p['kind'],'units':p.get('units'), 'source':p.get('source'), 'year':year,'role':role,**link,'raster':data.metadata()})
        if link.get('availability_assumed'):
            msg=f"Static availability assumed for {p['id']}; user must confirm no temporal leakage"
            if msg not in warnings: warnings.append(msg)
        return data
    def float32_check(p,data,mask):
        if p['kind']=='continuous' and np.any(np.abs(data.values[mask].astype(np.float64))>np.finfo(np.float32).max):
            raise InputVerificationError(f"{p['id']}: valid input exceeds RF Float32 range")
    for y,lulc in maps:
        mask=lulc.valid.copy(); chosen=[]
        for p in predictors:
            r,link=select_historical(p,y,origin); data=predictor_data(p,r,link,y,'training')
            hp.append((y,p['id'],data)); chosen.append((p,data)); mask &= data.valid
        for p,data in chosen: float32_check(p,data,mask)
        idx=registry.encode(lulc.values,mask)[mask]
        rf_counts+=np.bincount(idx,minlength=registry.size)
        rf_masks.append((y,immutable_array(mask)))
        if int(mask.sum()) != int(lulc.valid.sum()): warnings.append(f'RF {y}: {int(mask.sum())} valid location-year rows of {int(lulc.valid.sum())} valid LULC cells')
    if not rf_counts.sum(): raise MissingDataError('No valid RF training samples')
    for code,n in zip(codes,rf_counts):
        if not n: warnings.append(f'Class {code} absent from RF training; later quota/support checks required')
    for year in targets:
        for p in predictors:
            r,link=select_future(p,year,origin); data=predictor_data(p,r,link,year,'prediction')
            missing=int(np.count_nonzero(sim & ~data.valid))
            if missing: raise MissingDataError(f"{p['id']} {year}: {missing} invalid cells inside fixed simulation domain")
            float32_check(p,data,sim); fp.append((year,p['id'],data))
    constraint_meta=[]
    def binary(r,label):
        data=load(r,True)
        if np.any(sim & ~data.valid): raise MissingDataError(f'{label}: invalid cells inside simulation domain')
        if np.any(~np.isin(data.values[sim],[0,1])): raise InputVerificationError(f'{label}: expected binary 0/1 on simulation domain')
        constraint_meta.append({'role':label,'raster':data.metadata()})
        return immutable_array(sim & (data.values==1))
    nc=binary(c['no_change'],'no_change') if c['no_change'] else immutable_array(np.zeros(grid.shape,dtype=bool))
    code_index={k:i for i,k in enumerate(codes)}; dest=[]; trans=np.ones((len(codes),len(codes)),dtype=bool)
    for r in c['prohibit_destination']:
        k=r['class_code']
        if k not in code_index:
            if phase=='validation': warnings.append(f'Destination restriction {k} not applicable to validation class axis'); continue
            raise InvalidClassError(f'Unknown destination restriction class {k}')
        dest.append((code_index[k],binary(r['raster'],f'prohibit_destination:{k}')))
    for r in c['prohibit_transition']:
        a,b=r['from_code'],r['to_code']
        if a not in code_index or b not in code_index:
            if phase=='validation': warnings.append(f'Transition restriction {a}->{b} not applicable to validation class axis'); continue
            raise InvalidClassError(f'Unknown restricted transition {a}->{b}')
        trans[code_index[a],code_index[b]]=False
    restriction_meta=None
    if universal is not None:
        from .restrictions import compile_restrictions
        def check_project_codes(missing):
            # Only explicit absent codes need the non-model registry check.
            # Do not add the holdout raster to the model cache or phase domain.
            if phase!='validation' or strict_holdout:return set()
            r=records[-1]
            hold=read_raster(config.resolve_path(r['path']),r.get('band',1),reference=grid,categorical=True)
            return missing.intersection(int(x) for x in np.unique(hold.values[hold.valid]))
        dest,restriction_meta=compile_restrictions(universal,codes,initial,sim,binary,check_project_codes,warnings)
    # Phase-specific identity excludes unused holdout contents and unused observations.
    # Verify that files selected earlier in this phase still have identical bytes.
    # This does not replace a run-time recheck before later modules use them.
    identities={}
    for raster in cache.values():
        for path,h,n in raster.files:
            if path in identities and identities[path]!=(h,n): raise IntegrityError(f'Input changed within phase: {path}')
            identities[path]=(h,n)
    for path,(h,n) in identities.items():
        f=file_identity(path)
        if (f.sha256,f.size_bytes)!=(h,n): raise IntegrityError(f'Input changed within phase: {path}')
    import rasterio, pyproj
    from prediktor_core import NUMERICAL_VERSION
    meta={'core_version':NUMERICAL_VERSION, 'backend':{'rasterio':rasterio.__version__,'gdal':rasterio.__gdal_version__,'pyproj':pyproj.__version__},
          'model_profile':config.reference_profile.to_dict(),
          'methodology_version':d['methodology_version'],'schema_version':d['schema_version'],
          'historical_lulc':[{'year':y,'available_year':r.get('available_year',y),'availability_assumed':'available_year' not in r,'raster':x.metadata()} for (y,x),r in zip(maps,history)],
          'predictor_links':source_links,'constraints':constraint_meta,
          'prohibit_transition':[{'from_code':a,'to_code':b} for i,a in enumerate(codes) for j,b in enumerate(codes) if not trans[i,j]],
          'rf_sample_counts_by_class':dict(zip(map(str,codes),map(int,rf_counts))),
          'rf_samples_by_year':{str(y):int(m.sum()) for y,m in rf_masks},
          'warnings':warnings,'holdout_year':targets[0] if phase=='validation' else None,
          'evaluation_mask':'NOT_COMPUTED','semantic_class_compatibility':'USER_RESPONSIBILITY',
          'domain_rule':'calibration=intersection of phase historical LULC valid masks; simulation=valid origin LULC; RF=per-year complete cases'}
    if restriction_meta is not None:
        if portable is not None:
            from copy import deepcopy
            restriction_meta=deepcopy(restriction_meta)
            for a in restriction_meta['configuration']['restriction_areas']:
                if a['scope']=='raster':a['raster']['path']=config.resolve_path(a['raster']['path']).relative_to(portable).as_posix()
        meta['universal_restrictions']=restriction_meta
    if portable is not None:meta['input_identity_contract']='managed_bundle_v1'
    meta['phase_input_digest']=configuration_digest({'phase':phase,'origin':origin,'targets':targets,'grid':asdict(grid),'classes':codes,**meta})
    return VerifiedPhase(phase,origin,targets,domains,registry,tuple(maps),tuple(hp),tuple(fp),tuple(rf_masks),immutable_array(initial),nc,tuple(dest),immutable_array(trans),meta)


def evaluation_inputs(config, verified):
    """Explicit post-prediction evaluator input, not called by verify_phase or CLI verify."""
    if verified.phase!='validation': raise InputVerificationError('No holdout for final phase')
    r=config.to_dict()['historical_lulc'][-1]
    if r['year']!=verified.targets[0]: raise IntegrityError('Holdout year does not match verified phase')
    observed=read_raster(config.resolve_path(r['path']),r.get('band',1),reference=verified.domains.grid,categorical=True)
    from .portable import portable_root,bind_raster
    observed=bind_raster(observed,portable_root(config))
    mask=verified.domains.evaluation_mask(observed.valid)
    union=ClassRegistry(tuple(sorted(set(verified.classes.codes)|set(map(int,np.unique(observed.values[mask]))))))
    return observed,mask,union
