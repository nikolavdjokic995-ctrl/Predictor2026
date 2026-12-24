from collections import Counter
from types import SimpleNamespace
from prediktor_core.common.types import integer
from prediktor_core.common.exceptions import IntegrityError,InvariantViolationError
import numpy as np
from prediktor_core.common.constants import REFERENCE_PROFILE
from prediktor_core.rng.streams import Phase
from prediktor_core.ctmc.report import plain
from .blocks import from_verified
from .refit import BootstrapRunner
from .npi import pilot_plan,stability


def compact_pilot_record(r):
    """Only retain fields consumed by NPI; full durable evidence is unchanged.

    A pilot sample can contain hundreds of thousands of block weights. Keep
    those in the original durable record, not in the in-memory NPI prefix.
    Preserve all fields used by identity and status checks.
    """
    return SimpleNamespace(
        realization=r.realization, side=r.side, phase=r.phase, pilot=r.pilot,
        experiment=r.experiment, fit=SimpleNamespace(valid=r.fit.valid,status=r.fit.status),
        horizons=tuple(SimpleNamespace(horizon=h.horizon,status=h.status,
            projection=None if h.projection is None else SimpleNamespace(
                horizon=h.projection.horizon,fractions=h.projection.fractions))
            for h in r.horizons))


def from_verified_pilots(v,*,profile=REFERENCE_PROFILE,experiment=0,on_record=None,record_provider=None,batch_provider=None,on_level_plan=None,aggregation_backend="numpy"):
    if record_provider is not None and batch_provider is not None:raise IntegrityError("Choose one pilot provider")
    plan=pilot_plan(v.domains.calibration_mask,[y for y,_ in v.historical]);origin=np.bincount(v.initial_lulc[v.domains.simulation_mask],minlength=v.classes.size)
    if not plan.feasible:return {'status':'NO_NBB','side':None,'levels':[]}
    if plan.roles[1]==plan.roles[2]:return {'status':'FALLBACK','side':plan.roles[0],'levels':[],'reason':'equal bias sides'}
    sizes=tuple(integer(n,'pilot size') for n in profile.pilot_sizes)
    if not sizes or sizes[0]<1 or any(b<=a for a,b in zip(sizes,sizes[1:])):raise InvariantViolationError('Pilot sizes must strictly increase')
    runners={l:BootstrapRunner(from_verified(v,l),origin,Phase[v.phase.upper()],profile=profile,aggregation_backend=aggregation_backend) for l in plan.sides};records={l:[] for l in plan.sides};levels=[];prev=0
    for n in sizes:
        if on_level_plan is not None:on_level_plan(len(plan.sides)*n)
        for l in plan.sides:
            ids=tuple(range(prev+1,n+1))
            batch=None if batch_provider is None else tuple(batch_provider(runners[l],ids,plan.horizons,pilot=True,experiment=experiment))
            if batch is not None and len(batch)!=len(ids):raise IntegrityError('Incomplete pilot batch')
            for i,b in enumerate(ids):
                r=batch[i] if batch is not None else (runners[l].realization(b,plan.horizons,pilot=True,experiment=experiment) if record_provider is None else record_provider(runners[l],b,plan.horizons,pilot=True,experiment=experiment))
                if (r.realization!=b or r.side!=l or r.phase!=runners[l].phase or not r.pilot or r.experiment!=experiment or tuple(h.horizon for h in r.horizons)!=plan.horizons or any((h.projection is not None)!=(h.status=='VALID_PROJECTION') or (h.projection is not None and (not r.fit.valid or h.projection.horizon!=h.horizon)) for h in r.horizons)):raise IntegrityError('Pilot result identity or status mismatch')
                if on_record:on_record(r)
                records[l].append(compact_pilot_record(r))
        arrays={};membership={}
        for l in plan.sides:
            good=[[r for r in records[l] if r.horizons[j].projection is not None] for j in range(len(plan.horizons))];membership[l]=[[r.realization for r in rows] for rows in good];arrays[l]=[np.asarray([r.horizons[j].projection.fractions for r in rows]).reshape(-1,v.classes.size) for j,rows in enumerate(good)]
        result=stability(plan,arrays,profile,memberships=membership)
        level={**plain(result),'planned':n,'valid_ids':{str(l):ids for l,ids in membership.items()},'fit_statuses':{str(l):dict(Counter(r.fit.status for r in records[l])) for l in plan.sides},'projection_statuses':{str(l):[dict(Counter(r.horizons[j].status for r in records[l])) for j in range(len(plan.horizons))] for l in plan.sides}}
        level['change_from_previous']=None if not levels else {'previous_side':levels[-1]['side'],'side_changed':levels[-1]['side']!=level['side'],'delta_l_opt':None if 'l_opt' not in level or 'l_opt' not in levels[-1] else level['l_opt']-levels[-1]['l_opt']}
        levels.append(level);prev=n
        if result['stable']:break
    status='NPI' if result['stable'] else ('NPI_WITH_WARNING' if result.get('defined') else 'FALLBACK')
    return {'status':status,'side':result['side'],'roles':plan.roles,'horizons':plan.horizons,'levels':levels,'block_tables':{str(l):runners[l].table.diagnostics() for l in plan.sides}}
