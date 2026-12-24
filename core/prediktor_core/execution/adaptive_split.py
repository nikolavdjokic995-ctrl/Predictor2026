"""I6 adapter for frozen I4/I5 pools. Quantity looks are diagnostic;
I4 registers all quantity draws, so only spatial work stops early here.
"""
import numpy as np
import scipy
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution.identity import TaskId,cache_key
from prediktor_core.execution.lifecycle import Outcome,artifact_path,SafeInterruption
from prediktor_core.ensemble.adaptive import PROTOCOL,PrecisionPlan,SpatialCounter,quantity_precision

class AdaptiveSpatialRun:
    def __init__(self,split,plan,order_seed,*,regional=None):
        if not isinstance(plan,PrecisionPlan) or type(order_seed)!=int or order_seed<0:raise IntegrityError('Invalid adaptive plan')
        self.split=split;self.life=split.life;self.l=self.life.ledger;self.plan=plan
        sel=self.l.confirmed(split.task('split_selection'))
        if sel is None:raise IntegrityError('Freeze selection first')
        pool=sel.metadata['eligible'];selected=sel.metadata['selected'];self.N=len(pool)
        if len(selected)>self.N or len(set(selected))!=len(selected) or not set(selected)<=set(pool):raise IntegrityError('Invalid selection')
        # Random order, independently seeded from the subset selection; never
        # sort by member ID, quality or completion time. Freeze before maps.
        rng=np.random.default_rng(np.random.SeedSequence(order_seed,spawn_key=(0x4D313306,split.exp)))
        order=list(map(int,rng.permutation(selected)));cap=len(order)
        if plan.looks[-1]!=split.spatial_B:raise IntegrityError('Last look must equal spatial cap')
        self.looks=tuple(n for n in plan.looks if n<cap)+((cap,) if cap else ())
        self.spec={'plan':plan.to_dict(),'pool':pool,'order':order,'order_seed':order_seed,'actual_looks':list(self.looks),'scope':'finite common-feasible pool of potential maps; not predictive coverage','field':getattr(split,'field_spec',None)}
        self.regional=regional
        if regional is not None:
            from .durable import array_identity
            self.region_positions={b:i for i,b in enumerate(pool)}
            records=split.records();bounds=[]
            for b in pool:
                pairs=[regional.bounds(np.asarray(records[b]['horizons'][str(y)]['quotas'],np.int64)) for y in split.years]
                bounds.append((np.concatenate([p[0] for p in pairs]),np.concatenate([p[1] for p in pairs])))
            d=len(regional.columns(split.years))
            self.L=np.array([p[0] for p in bounds]).reshape(self.N,d);self.U=np.array([p[1] for p in bounds]).reshape(self.N,d)
            self.spec['regional']={'scope':regional.metadata,'columns':regional.columns(split.years),'alpha':plan.alpha,'lower':array_identity(self.L),'upper':array_identity(self.U)}
            # JSON-native shapes to support equality on terminal replay.
            from prediktor_core.ctmc.report import plain
            self.spec=plain(self.spec)
        self.t=self.task('adaptive_plan');parents=[split.task('split_selection')]
        if hasattr(split,'field_plan'):parents.append(split.field_plan)
        self._register(self.t,parents);self.life.run_task(self.t,lambda cp,pub,stop:Outcome('ADAPTIVE_PLAN_FROZEN',True,self.spec,{}))
    def task(self,stage,n=0):return TaskId(self.l.run,self.split.runner.phase.name.lower(),stage,n,scenario=PROTOCOL,variant=f'exp{self.split.exp}')
    def _register(self,t,parents):self.l.register(t,cache_key(t.stage,inputs={'split':self.split.spec},parameters={'adaptive':self.spec,'n':t.realization},versions={'protocol':PROTOCOL,'numpy':np.__version__,'scipy':scipy.__version__}),parents=tuple(parents))
    def _get(self,t):
        # Ledger.confirmed returns None for missing/unconfirmed tasks.
        return self.l.confirmed(t) if self.l.db.execute('SELECT 1 FROM tasks WHERE key=?',(t.key,)).fetchone() else None
    def quantity_report(self,plan):
        records=self.split.records();out=[];ref=self.split.domains[self.split.years[0]]
        for n in plan.looks:
            if n>len(self.split.ids) or not all(b in records for b in self.split.ids[:n]):break
            rows=[]
            for b in self.split.ids[:n]:
                rows.append(self.split.quantity_vector(records[b]['horizons']))
            out.append(quantity_precision(rows,plan))
        return out
    def advance(self,execute_batch=None):
        execute_batch=execute_batch or self.split.spatial_batch
        if self._get(self.t).metadata!=self.spec:raise IntegrityError('Changed adaptive plan')
        order=self.spec['order'];looks=self.looks or (0,);prev=self.t
        for n in looks:
            t=self.task('adaptive_look',n);old=self._get(t)
            if old is not None:
                if old.metadata['status']!='CONTINUE':return old
                prev=t;continue
            ids=order[:n];parents=[prev]
            execute_batch([(b,y) for b in ids for y in self.split.years])
            for b in ids:
                for y in self.split.years:
                    v=self._get(self.split.spatial_task(b,y))
                    if v is None:raise IntegrityError('Missing selected map')
                    if v.metadata['status']!='EXACT_CONVERGENCE':raise IntegrityError('No replacement of failed selected map')
                    parents.append(self.split.spatial_task(b,y))
            self._register(t,parents)
            def work(cp,pub,stop):
                if not n:
                    md={'status':'NO_ELIGIBLE','n':0,'pool':0,'ids':[]}
                    if self.regional is not None:md.update(regional={'status':'NO_ELIGIBLE','passed':False},regional_columns=self.spec['regional']['columns'])
                    return Outcome('NO_ELIGIBLE',False,md,{})
                # Process one horizon at a time, replay only confirmed maps.
                dims=0;features=0
                for y in self.split.years:
                    d=self.split.domains[y];m=d.mask
                    dims+=(d.registry.size+1)*d.n
                    features+=2*int((m[1:]&m[:-1]).any())+2*int((m[:,1:]&m[:,:-1]).any())
                alpha=self.plan.alpha/(len(self.plan.looks)*dims*(2 if features else 1));fa=self.plan.alpha/(2*len(self.plan.looks)*features) if features else None;r={}
                rv=[]
                for y in self.split.years:
                    values=[]
                    d=self.split.domains[y];c=SpatialCounter(d.initial,d.mask,d.registry.size)
                    for b in ids:
                        if stop():raise SafeInterruption('Adaptive diagnostics stopped')
                        v=self._get(self.split.spatial_task(b,y));m=np.load(artifact_path(self.l,v,'map.npy'),allow_pickle=False);c.add(m)
                        if self.regional is not None:values.append(self.regional.values(m))
                    r[str(y)]=c.report(self.N,alpha,self.plan,fa);del c
                    if self.regional is not None:rv.append(np.asarray(values))
                passed=all(v['passed'] for v in r.values());reg=None
                if self.regional is not None:
                    from prediktor_core.ensemble.regional_precision import regional_mean_precision
                    from prediktor_core.ctmc.report import plain
                    tol=self.regional.plan.tolerance
                    reg=regional_mean_precision(self.L,self.U,[self.region_positions[b] for b in ids],np.concatenate(rv,axis=1),alpha=self.plan.alpha,looks=self.looks,tolerance=tol)
                    if 'sample_mean_max_error' in reg:
                        ok=reg['sample_mean_max_error']<=tol
                        reg.update(midpoint_passed=reg['passed'],passed=ok,status='PRECISION_MET' if ok else 'BUDGET_EXHAUSTED' if n==looks[-1] else 'CONTINUE')
                    reg=plain(reg);passed=passed and reg['passed']
                status='PRECISION_MET' if passed else 'BUDGET_EXHAUSTED' if n==looks[-1] else 'CONTINUE'
                md={'status':status,'n':n,'pool':self.N,'ids':ids,'years':r,'alpha_per_map_statistic':alpha,'alpha_per_feature_statistic':fa,'scope':self.spec['scope']}
                if reg is not None:md['regional']=reg;md['regional_columns']=self.spec['regional']['columns']
                return Outcome(status,status!='BUDGET_EXHAUSTED',md,{})
            return self.life.run_task(t,work)
        raise IntegrityError('No adaptive decision')
    def finish(self):
        for n in self.looks or (0,):
            v=self._get(self.task('adaptive_look',n))
            if v is None:raise IntegrityError('Adaptive look unfinished')
            if v.metadata['status']!='CONTINUE':self.life.finish();return v
        raise IntegrityError('Adaptive stop not recorded')
