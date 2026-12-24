"""Exact CTMC fit cache across statistical IDs, within a single local ledger.
A cache task is distinct from the statistical ID and stores only the fit,
not projections, horizon or bootstrap weights.
"""
import numpy as np,scipy
from dataclasses import asdict
from prediktor_core import NUMERICAL_VERSION
from prediktor_core.ctmc import fit_ctmc
from prediktor_core.ctmc.optimization import CTMCFitResult,StartResult
from prediktor_core.ctmc.report import plain
from prediktor_core.common.types import immutable_array
from .durable import array_identity
from .identity import TaskId,cache_key
from .lifecycle import Outcome


def fit_identity(run,counts,durations,profile,solver="reference"):
    from .ctmc_policy import solver_parameters
    parameters={k:v for k,v in profile.to_dict().items() if k.startswith('ctmc_') or k.startswith('probability_')}
    parameters.update(solver_parameters(solver))
    key=cache_key('ctmc_fit',inputs={'counts':array_identity(counts),'durations':list(map(float,durations))},parameters=parameters,versions={'core':NUMERICAL_VERSION,'numpy':np.__version__,'scipy':scipy.__version__})
    return TaskId(run,'shared','ctmc_fit',variant=key),key


def register_fit(life,counts,durations,profile):
    from .ctmc_policy import solver_from_manifest
    l=life.ledger;t,key=fit_identity(l.run,counts,durations,profile,solver_from_manifest(l.manifest()));l.register(t,key)
    return t


def decode_fit(md):
    def arr(x):return None if x is None else immutable_array(np.asarray(x,float))
    starts=tuple(StartResult(**{**s,'initial_rates':arr(s['initial_rates']),'generator':arr(s['generator'])}) for s in md['starts'])
    return CTMCFitResult(arr(md['generator']),md['log_likelihood'],md['selected_start'],starts,md['status'],tuple(md['warnings']))


def fit_cached(life,counts,durations,profile):
    l=life.ledger;t=register_fit(life,counts,durations,profile);hit=l.confirmed(t) is not None
    def work(*_):
        from .ctmc_policy import solver_from_manifest
        f=fit_ctmc(counts,durations,profile,solver=solver_from_manifest(l.manifest()));return Outcome(f.status,f.valid,plain(asdict(f)),{})
    return decode_fit(life.run_task(t,work).metadata),hit
