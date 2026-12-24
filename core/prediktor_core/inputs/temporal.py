"""Explicit temporal selection. Never select an observed predictor after origin."""
from prediktor_core.common.exceptions import TemporalInputError

def known_observations(p, year):
    return {r['year']:r for r in p['observations'] if r['year']<=year and r.get('available_year',r['year'])<=year}

def select_historical(p, year, origin):
    if year>origin: raise TemporalInputError('Historical sample after forecast origin')
    if p['temporal']=='static': return select_static(p,origin)
    known=known_observations(p,year)
    links={r['lulc_year']:r['observation_year'] for r in p.get('historical_links',[])}
    chosen=links.get(year,year)
    if chosen not in known:
        raise TemporalInputError(f"{p['id']}: no available exact-year observation or explicit earlier link for {year}")
    return known[chosen], {'kind':'historical_observation','observation_year':chosen,'available_year':known[chosen].get('available_year',chosen)}

def select_static(p, origin):
    if p.get('available_year',origin)>origin: raise TemporalInputError(f"{p['id']}: static predictor unavailable at origin {origin}")
    return p['raster'], {'kind':'static','available_year':p.get('available_year'),'availability_assumed': 'available_year' not in p}

def select_future(p, target, origin):
    if target<=origin: raise TemporalInputError('Target must follow forecast origin')
    if p['temporal']=='static': return select_static(p,origin)
    projections=[r for r in p.get('future_projections',[]) if r['target_year']==target]
    if projections:
        r=projections[0]
        if r['available_year']>origin: raise TemporalInputError(f"{p['id']}: projection unavailable at origin")
        return r['raster'], {'kind':'projection','target_year':target,'available_year':r['available_year']}
    known=known_observations(p,origin)
    if not known: raise TemporalInputError(f"{p['id']}: no observation available at origin {origin}")
    y=max(known); r=known[y]
    return r, {'kind':'last_known','observation_year':y,'available_year':r.get('available_year',y)}
