"""Isolated I1 durable route. No controller/UI default changes.
Interruption restarts one member from the beginning, not the full ensemble.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import scipy
from prediktor_core.flus.endpoint_lp import PROTOCOL, EPS, allocate, validate
from prediktor_core.common.exceptions import IntegrityError
from .identity import cache_key
from .durable import array_identity, compact_flus_map
from .lifecycle import Outcome, SafeInterruption


def durable_endpoint_lp(life,t,initial,mask,suitability,allowed,quotas,*,parents=(),epsilon=EPS,reduce=True,time_limit=None,poll=None,prepared=None):
    if t.stage!='flus' or t.scenario!=PROTOCOL:
        raise IntegrityError('M1.3 LP requires isolated protocol task identity')
    a,m,A,S,Q=validate(initial,mask,allowed,suitability,quotas)
    l=life.ledger
    ck=cache_key('flus',inputs={k:array_identity(x) for k,x in [('origin',a),('mask',m),('support',A),('S',S),('Q',Q)]},parameters={'epsilon':epsilon,'reduce':reduce,'time_limit':time_limit,'year':t.year,'realization':t.realization,'phase':t.phase},versions={'endpoint':PROTOCOL,'numpy':np.__version__,'scipy':scipy.__version__})
    l.register(t,ck,parents=parents)
    def stopped():
        if poll and not life.should_stop():poll()
        return life.should_stop()
    with TemporaryDirectory(dir=l.root,prefix='m13-lp-') as d:
        def work(cp,publish,stop):
            if cp is not None:raise IntegrityError('Unexpected partial LP checkpoint')
            if prepared is not None:
                from .m13_parallel import checked_spatial_outcome
                return checked_spatial_outcome(prepared,t,a,m,A,S,Q)
            r=allocate(a,m,A,S,Q,epsilon=epsilon,reduce=reduce,time_limit=time_limit,should_stop=stopped)
            if r.status=='TECHNICAL_INTERRUPTION':raise SafeInterruption('M1.3 LP interrupted; rerun same member')
            src={}
            if r.map is not None:
                p=Path(d)/'map.npy';np.save(p,compact_flus_map(r.map,m,len(Q)),allow_pickle=False);src['map.npy']=p
            return Outcome(r.status,r.map is not None,r.metadata,src)
        return life.run_task(t,work)
