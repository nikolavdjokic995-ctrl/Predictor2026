"""Reference parallel CTMC and FLUS batch interfaces; no SQLite in workers."""
from .parallel import run_pool
from .shared import share_array
from tempfile import TemporaryDirectory
from prediktor_core.flus import simulate
from prediktor_core.common.exceptions import IntegrityError


def _bootstrap(data,b,stop):
    runner,horizons,pilot,experiment=data
    return runner.realization(b,horizons,pilot=pilot,experiment=experiment)


def parallel_bootstrap(runner,ids,horizons,budget,*,pilot=False,experiment=0,poll=lambda:False,on_record=None):
    ids=tuple(sorted(ids));out=[]
    if len(set(ids))!=len(ids):raise IntegrityError('Duplicate bootstrap IDs')
    def commit(b,r):
        out.append(r)
        if on_record:on_record(r)
    report=run_pool(ids,_bootstrap,(runner,tuple(horizons),pilot,experiment),budget,commit=commit,poll=poll)
    return tuple(out),report


def _flus(data,job,stop):
    initial,mask,suits,allowed,phase,profile,experiment=data;b,year,q=job
    return simulate(initial,mask,suits[year],allowed,q,phase=phase,year=year,realization=b,experiment=experiment,profile=profile,should_stop=stop.is_set)


def parallel_flus(jobs,initial,mask,suits,allowed,budget,*,phase,profile,experiment=0,poll=lambda:False,on_record=None):
    jobs=tuple(sorted(jobs,key=lambda x:(x[0],x[1])));out=[]
    if len({(b,y) for b,y,q in jobs})!=len(jobs):raise IntegrityError('Duplicate FLUS IDs')
    def commit(job,r):
        out.append((job[0],job[1],r))
        if on_record:on_record(job,r)
    with TemporaryDirectory(prefix='prediktor-shared-') as directory:
        data=(share_array(initial,directory),share_array(mask,directory),{y:share_array(a,directory) for y,a in suits.items()},share_array(allowed,directory),phase,profile,experiment)
        report=run_pool(jobs,_flus,data,budget,commit=commit,poll=poll)
    return tuple(out),report
