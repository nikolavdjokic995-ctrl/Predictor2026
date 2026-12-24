"""Isolated I5 route built on I4 frozen selection and I1 LP.
No production controller/default changes.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import scipy
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.flus.gaussian_endpoint import PROTOCOL,FieldSpec,allocate
from prediktor_core.flus.endpoint_lp import PROTOCOL as LP
from .split_durable import SplitRun
from .identity import TaskId,cache_key
from .durable import array_identity,compact_flus_map
from .lifecycle import Outcome,SafeInterruption

class GaussianSplitRun(SplitRun):
    def __init__(self,*args,field,max_bytes=512*1024**2,**kwargs):
        if not isinstance(field,FieldSpec) or type(max_bytes)!=int or max_bytes<=0:raise IntegrityError('Invalid Gaussian plan')
        self.field=field;self.max_bytes=max_bytes
        super().__init__(*args,**kwargs)
        self.field_plan=TaskId(self.life.ledger.run,self.runner.phase.name.lower(),'split_field_plan',scenario=PROTOCOL,variant=f'exp{self.exp}')
        self.field_spec={'field':field.to_dict(),'max_bytes':max_bytes,'protocol':PROTOCOL,'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'lp':LP}}
        l=self.life.ledger
        l.register(self.field_plan,cache_key('split_field_plan',inputs={'split':self.spec},parameters=self.field_spec,versions=self.field_spec['versions']),parents=(self.plan,))
        self.life.run_task(self.field_plan,lambda cp,pub,stop:Outcome('FIELD_PLAN_FROZEN',True,self.field_spec,{}))
    def spatial_task(self,b,y):return TaskId(self.life.ledger.run,self.runner.phase.name.lower(),'flus',b,y,scenario=PROTOCOL,variant=f'split-exp{self.exp}')
    def spatial(self,b,y,*,prepared=None):
        l=self.life.ledger; frozen=l.confirmed(self.field_plan)
        if frozen is None or frozen.metadata!=self.field_spec or self.field.to_dict()!=frozen.metadata['field'] or self.max_bytes!=frozen.metadata['max_bytes']:
            raise IntegrityError('Changed frozen Gaussian field plan')
        sel=l.confirmed(self.task('split_selection'))
        if sel is None or b not in sel.metadata['selected'] or y not in self.years:raise IntegrityError('Unselected spatial member')
        v=l.confirmed(self.task('split_quantity',b));q=np.asarray(v.metadata['horizons'][str(y)]['quotas'],np.int64);d=self.domains[y];t=self.spatial_task(b,y)
        l.register(t,cache_key('flus',inputs={'split':self.spec,'Q':array_identity(q)},parameters={'field':self.field_spec,'b':b,'y':y},versions=self.field_spec['versions']),parents=(self.field_plan,self.task('split_selection'),self.task('split_quantity',b)))
        with TemporaryDirectory(dir=l.root,prefix='m13-gaussian-') as tmp:
            def work(cp,pub,stop):
                if cp is not None:raise IntegrityError('Unexpected partial Gaussian checkpoint')
                if prepared is not None:
                    from .m13_parallel import checked_spatial_outcome
                    return checked_spatial_outcome(prepared,t,d.initial,d.mask,d.allowed,d.suitability,q,field=self.field,experiment=self.exp)
                r=allocate(d.initial,d.mask,d.allowed,d.suitability,q,d.registry,self.field,phase=t.phase,realization=b,year=y,experiment=self.exp,should_stop=stop,max_bytes=self.max_bytes)
                if r.status=='TECHNICAL_INTERRUPTION':raise SafeInterruption('Gaussian allocation interrupted; replay same member')
                src={}
                if r.map is not None:
                    p=Path(tmp)/'map.npy';np.save(p,compact_flus_map(r.map,d.mask,len(q)),allow_pickle=False);src['map.npy']=p
                return Outcome(r.status,r.map is not None,r.metadata,src)
            return self.life.run_task(t,work)
