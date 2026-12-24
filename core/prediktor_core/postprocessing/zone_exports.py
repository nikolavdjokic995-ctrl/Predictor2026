"""Multi-system request validation and long-form zonal CSV exports."""
from pathlib import Path
import csv,json
import numpy as np
from prediktor_core.common.exceptions import ConfigurationError
from prediktor_core.inputs.raster_io import read_raster
from prediktor_core.inputs.identity import file_identity


def zone_requests(zone_systems=None,zone_path=None,zone_band=1,zone_codes=None):
    """Named independent zone systems; legacy single-raster options remain valid."""
    if zone_systems is not None:
        if zone_path is not None or zone_codes is not None or zone_band!=1:raise ConfigurationError('Choose zone systems OR legacy single-zone options')
        if not isinstance(zone_systems,dict) or not zone_systems:raise ConfigurationError('Expected nonempty named zone systems')
    elif zone_path is not None:zone_systems={'Zones':{'path':zone_path,'band':zone_band,'codes':zone_codes}}
    elif zone_codes is not None or zone_band!=1:raise ConfigurationError('Zone raster required for zone options')
    else:return {}
    out={}
    for name,d in zone_systems.items():
        if not isinstance(name,str) or not name.strip() or name.strip() in out:raise ConfigurationError('Zone system names must be unique and nonempty')
        if not isinstance(d,dict) or not {'path'}<=d.keys() or not d.keys()<={'path','band','codes'}:raise ConfigurationError('Expected zone system path, optional band and codes')
        path=d['path'];band=d.get('band',1);codes=d.get('codes')
        if not isinstance(path,(str,Path)) or not str(path).strip():raise ConfigurationError('Zone system path required')
        if type(band) is not int or band<1:raise ConfigurationError('Invalid zone band')
        if codes is not None:
            if not isinstance(codes,(list,tuple)) or not codes or any(type(c) is not int or not np.iinfo(np.int64).min<=c<=np.iinfo(np.int64).max for c in codes) or len(set(codes))!=len(codes):raise ConfigurationError('Invalid selected zone codes')
            codes=sorted(codes)
        out[name.strip()]={'path':str(path),'band':band,'codes':codes}
    return out


def load_zone_snapshot(config,v,spec):
    return read_raster(config.resolve_path(spec['path']),spec['band'],reference=v.domains.grid,categorical=True)


def verify_zone_files(raster):
    from prediktor_core.common.exceptions import IntegrityError
    for path,h,n in raster.files:
        f=file_identity(path)
        if (f.sha256,f.size_bytes)!=(h,n):raise IntegrityError('Zone raster or sidecar changed during postprocessing')


STATS=('n','mean','sd','minimum','maximum','median','lower','upper','width','mcse_mean')
METRICS=('ha','fraction','delta_ha','delta_pp','relative_change_percent')


def write_zone_csvs(stage,zones,pairs,phase):
    def write(name,fields,rows):
        with (stage/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        return name
    def common(z):return {'phase':phase,'zone_system':z['zone_system'],'kind':'flus'}
    def coverage():
        for z in zones:
            yield {**common(z),**{k:z[k] for k in ('year','simulation_cells','covered_simulation_cells','valid_zone_cells_in_simulation','nodata_simulation_cells','unselected_simulation_cells','coverage','cell_area_ha','planned')},'B_L':len(z['valid_flus_ids'])}
    def quantities():
        for z in zones:
            for row in z['zones']:
                for kind,entries in [('class',row['classes']),('group',row['groups'])]:
                    for g in entries:
                        metrics={k:g[k] for k in METRICS if k in g}
                        metrics.update({k:x for k,x in g.get('endpoint_membership',{}).items() if k!='per_id'})
                        for metric,d in metrics.items():
                            yield {**common(z),'year':z['year'],**{k:row[k] for k in ('zone_code','zone_cells','simulation_cells','status','reason','planned','B_L','domain_ha','coverage')},'entity_type':kind,'entity':g.get('group',g.get('code')),'codes':json.dumps(g.get('codes',[g.get('code')])),'initial_ha':g.get('initial_ha'),'metric':metric,**{k:(d or {}).get(k) for k in STATS}}
    def paired():
        for z in pairs:
            for row in z['zones']:
                for kind,entries in [('class',row['classes']),('group',row['groups'])]:
                    for g in entries:
                        for metric in ('delta_ha','delta_pp'):
                            d=g[metric]
                            yield {**common(z),'year_a':z['year_a'],'year_b':z['year_b'],**{k:row[k] for k in ('zone_code','simulation_cells','status','reason','B_pair')},'entity_type':kind,'entity':g.get('group',g.get('code')),'codes':json.dumps(g.get('codes',[g.get('code')])),'metric':metric,**{k:d.get(k) for k in STATS}}
    def transitions():
        for z in zones:
            for row in z['zones']:
                for member in row['per_id']:
                    for i,j,n in member['transitions']:
                        yield {**common(z),'year':z['year'],'zone_code':row['zone_code'],'realization':member['realization'],'from_code':i,'to_code':j,'count':n,'ha':n*z['cell_area_ha']}
    base=['phase','zone_system','kind']
    return [write('zone_coverage.csv',base+['year','simulation_cells','covered_simulation_cells','valid_zone_cells_in_simulation','nodata_simulation_cells','unselected_simulation_cells','coverage','cell_area_ha','planned','B_L'],coverage()),
            write('zone_quantities.csv',base+['year','zone_code','zone_cells','simulation_cells','domain_ha','coverage','status','reason','planned','B_L','entity_type','entity','codes','initial_ha','metric',*STATS],quantities()),
            write('paired_zone_years.csv',base+['year_a','year_b','zone_code','simulation_cells','status','reason','B_pair','entity_type','entity','codes','metric',*STATS],paired()),
            write('zone_transitions.csv',base+['year','zone_code','realization','from_code','to_code','count','ha'],transitions())]


def scan_zone_codes(path,band=1):
    """Exact scan, not estimated histogram. Grid compatibility checked at analysis."""
    r=read_raster(path,band,categorical=True)
    codes,counts=np.unique(r.values[r.valid],return_counts=True)
    return {'status':'ZONE_REGISTRY','raster':r.metadata(),'codes':[int(c) for c in codes],
            'counts':[int(n) for n in counts], 'note':'Whole raster; simulation-domain alignment and coverage checked at analysis.'}
