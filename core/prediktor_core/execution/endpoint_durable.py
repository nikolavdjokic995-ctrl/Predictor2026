"""Experimental ledger route, separate from reference and production controller.
Persist immutable quota matrix identity and checkpoint at each iteration.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import scipy
from prediktor_core.flus.endpoint import allocate,PROTOCOL,validate
from prediktor_core.common.exceptions import IntegrityError
from .identity import TaskId,cache_key
from .durable import array_identity,compact_flus_map
from .lifecycle import Outcome,SafeInterruption,artifact_path

def endpoint_key(t,static,Q,*,phase,profile,experiment=0):
    return cache_key('flus',inputs={**static,'Q':array_identity(Q)},parameters={'profile':profile.to_dict(),'phase':int(phase),'year':t.year,'realization':t.realization,'experiment':experiment},versions={'endpoint':PROTOCOL,'numpy':np.__version__,'scipy':scipy.__version__})

def durable_endpoint(life,t,initial,mask,S,allowed,Q,*,phase,profile,experiment=0,parents=(),poll=None):
    if t.stage!='flus' or t.scenario!=PROTOCOL or t.phase!=phase.name.lower():raise IntegrityError('Endpoint route requires separate scenario identity')
    a,m,A,S,Q=validate(initial,mask,allowed,S,Q);l=life.ledger
    ck=endpoint_key(t,{k:array_identity(x) for k,x in [('origin',a),('mask',m),('support',A),('S',S)]},Q,phase=phase,profile=profile,experiment=experiment)
    l.register(t,ck,parents=parents)
    with TemporaryDirectory(dir=l.root,prefix='endpoint-stage-') as d:
        root=Path(d)
        def work(cp,publish,stop):
            state=None if cp is None else {**cp.metadata,'map':np.load(artifact_path(l,cp,'map.npy'),allow_pickle=False)}
            def checkpoint(s):
                p=root/'checkpoint.npy';np.save(p,compact_flus_map(s['map'],m,len(Q)),allow_pickle=False);publish({k:v for k,v in s.items() if k!='map'},{'map.npy':p})
            def stopped():
                if poll and not stop():poll()
                return stop()
            r=allocate(a,m,A,S,Q,phase=phase,year=t.year,realization=t.realization,experiment=experiment,profile=profile,resume=state,checkpoint=checkpoint,should_stop=stopped)
            if r.status=='TECHNICAL_INTERRUPTION':raise SafeInterruption('Endpoint allocation interrupted')
            sources={}
            if r.map is not None:
                p=root/'result.npy';np.save(p,compact_flus_map(r.map,m,len(Q)),allow_pickle=False);sources={'map.npy':p}
            return Outcome(r.status,r.map is not None,r.metadata,sources)
        return life.run_task(t,work)
