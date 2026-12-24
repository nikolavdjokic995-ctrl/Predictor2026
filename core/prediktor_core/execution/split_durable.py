"""Isolated durable split route; no changes to legacy controller or defaults."""
import numpy as np
import scipy
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.common.constants import MASTER_SEED
from prediktor_core.execution.identity import TaskId, cache_key
from prediktor_core.execution.durable import array_identity
from prediktor_core.execution.lifecycle import Outcome, SafeInterruption
from prediktor_core.execution.endpoint_lp_durable import durable_endpoint_lp
from prediktor_core.flus.endpoint_lp import PROTOCOL as LP
from prediktor_core.ensemble.split import PROTOCOL, summarize

class SplitRun:
    def __init__(self,life,runner,domains,base_year,B,spatial_B,*,experiment=0,selection_seed=MASTER_SEED,quantity_plan=None,prepare_parents=(),quantity_transitions=False,quantity_precision_method="fixed_look"):
        if any(type(x)!=int for x in (base_year,B,spatial_B,experiment,selection_seed)) or not 1<=spatial_B<=B or not domains or min(domains)<=base_year or min(experiment,selection_seed)<0:raise IntegrityError('Invalid split plan')
        self.life=life;self.runner=runner;self.domains=dict(domains);self.years=tuple(sorted(domains));self.ids=tuple(range(1,B+1));self.base=base_year;self.spatial_B=spatial_B;self.exp=experiment;self.seed=selection_seed
        ref=domains[self.years[0]]
        for d in domains.values():
            if not np.array_equal(d.initial,ref.initial) or not np.array_equal(d.mask,ref.mask) or d.registry!=ref.registry or not np.array_equal(d.rows,runner.origin_counts):raise IntegrityError('Split requires shared origin and registry')
        self.spec={'protocol':PROTOCOL,'bootstrap':runner.protocol,'table':runner.table.digest,'profile':runner.profile.to_dict(),'solver':runner.solver,'phase':runner.phase.name.lower(),'experiment':experiment,'base_year':base_year,'years':list(self.years),'B':B,'spatial_B':spatial_B,'selection_seed':selection_seed,'master_seed':MASTER_SEED,'registry':list(ref.registry.codes),'domains':{str(y):{k:array_identity(getattr(d,k)) for k in ('initial','mask','allowed','suitability')} for y,d in domains.items()},'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'lp':LP}}
        from prediktor_core.ensemble.adaptive import PrecisionPlan
        from prediktor_core.ctmc.projection_diagnostics import PROTOCOL as SUPPORT_PROTOCOL
        self.spec['projection_support_protocol']=SUPPORT_PROTOCOL
        if type(quantity_transitions)!=bool or (quantity_transitions and quantity_plan is None):raise IntegrityError('Invalid quantity precision scope')
        if quantity_precision_method not in ("fixed_look","betting_v20") or (quantity_precision_method=="betting_v20" and not quantity_transitions):raise IntegrityError("Invalid quantity precision method/scope")
        self.quantity_precision_method=quantity_precision_method
        self.quantity_upper=None
        self.quantity_transitions=quantity_transitions
        self.quantity_plan=quantity_plan;self.quantity_cap=B
        if quantity_plan is not None:
            if not isinstance(quantity_plan,PrecisionPlan) or quantity_plan.looks[-1]!=B:raise IntegrityError('Invalid quantity precision plan')
            self.spec['quantity_precision']=quantity_plan.to_dict()
            self.spec['quantity_precision_columns']=self.quantity_columns()
            self.spec['quantity_precision_method']=quantity_precision_method
            if quantity_precision_method=='betting_v20':
                from prediktor_core.ensemble.betting_precision import endpoint_upper_bounds,PROTOCOL as BETTING_PROTOCOL
                self.quantity_upper=endpoint_upper_bounds(ref.rows,len(self.years))
                self.spec['quantity_precision_protocol']=BETTING_PROTOCOL
                self.spec['quantity_precision_upper']=self.quantity_upper.tolist()
        self.plan=self.task('split_plan'); self._register(self.plan,self.spec,prepare_parents)
        life.run_task(self.plan,lambda cp,pub,stop:Outcome('SPLIT_PLAN_FROZEN',True,self.spec,{}))
        if quantity_plan is None:
            self._register_quantities(self.ids)
            self._register_selection()
        else:
            self._restore_quantity_prefix()
    def _exists(self,t):
        return self.life.ledger.db.execute('SELECT 1 FROM tasks WHERE key=?',(t.key,)).fetchone() is not None
    def _register_quantities(self,ids):
        self.life.ledger.register_many([(self.task('split_quantity',b),cache_key('split_quantity',inputs={'spec':self.spec},parameters={'id':b},versions=self.spec['versions']),(self.plan,)) for b in ids])
    def _register_selection(self,extra=()):
        self._register(self.task('split_selection'),{'policy':'uniform-common-feasible'},tuple(self.task('split_quantity',b) for b in self.ids)+tuple(extra))
    def _restore_quantity_prefix(self):
        self.quantity_decision=None
        for n in self.quantity_plan.looks:
            t=self.task('quantity_look',n)
            v=self.life.ledger.confirmed(t) if self._exists(t) else None
            if v is None:break
            if v.metadata['decision']!='CONTINUE':
                self.ids=tuple(range(1,n+1));self.quantity_decision=v;return
    def quantity_columns(self):
        codes=self.domains[self.years[0]].registry.codes
        columns=[]
        for y in self.years:
            columns.extend({'year':y,'kind':'global_class_fraction','destination':int(j)} for j in codes)
            if self.quantity_transitions:
                columns.extend({'year':y,'kind':'global_endpoint_fraction','origin':int(i),'destination':int(j)} for i in codes for j in codes)
                columns.append({'year':y,'kind':'global_change_fraction'})
        return columns
    def quantity_vector(self,rec):
        ref=self.domains[self.years[0]];row=[];k=ref.registry.size
        for y in self.years:
            v=rec[str(y)]['expected'];width=k+(k*k+1 if self.quantity_transitions else 0)
            if v is None:row.extend(np.full(width,np.nan));continue
            mat=np.asarray(v,float)/ref.n
            row.extend(np.asarray(v,float).sum(0)/ref.n)
            if self.quantity_transitions:
                row.extend(mat.ravel());row.append(mat[~np.eye(k,dtype=bool)].sum())
        if self.quantity_transitions:
            # Fractions are bounded theoretically. Allow only floating-point
            # roundoff at the endpoints; never alter counts or quotas.
            a=np.asarray(row,float); finite=np.isfinite(a)
            if np.isinf(a).any() or np.any((a[finite]<-1e-12)|(a[finite]>1+1e-12)):raise IntegrityError('Invalid projected fraction')
            row=np.clip(a,0.,1.).tolist()
        return row
    def run_quantities(self,execute_batch=None):
        execute_batch=execute_batch or self.quantity_batch
        if self.quantity_plan is None:
            execute_batch(self.ids)
            return None
        from prediktor_core.ensemble.adaptive import quantity_precision
        if self.quantity_decision is not None:
            self._register_selection((self.task('quantity_look',len(self.ids)),));return self.quantity_decision
        previous=self.plan;added=0;ref=self.domains[self.years[0]]
        for n in self.quantity_plan.looks:
            batch=tuple(range(added+1,n+1));self._register_quantities(batch)
            execute_batch(batch)
            t=self.task('quantity_look',n);self._register(t,{'n':n},(previous,)+tuple(self.task('split_quantity',b) for b in batch))
            def work(cp,pub,stop):
                records=self.records();rows=[];eligible=0
                for b in range(1,n+1):
                    if stop():raise SafeInterruption('Quantity precision interrupted')
                    rec=records[b]['horizons'];rows.append(self.quantity_vector(rec));eligible+=all(rec[str(y)]['status']=='FEASIBLE' for y in self.years)
                if self.quantity_precision_method=="betting_v20":
                    from prediktor_core.ensemble.betting_precision import betting_quantity_precision
                    r=betting_quantity_precision(rows,self.quantity_plan,self.quantity_upper)
                else:r=quantity_precision(rows,self.quantity_plan)
                met=r['passed'] and eligible>=self.spatial_B
                decision='PRECISION_MET' if met else 'BUDGET_EXHAUSTED' if n==self.quantity_cap else 'CONTINUE'
                return Outcome(decision,decision!='BUDGET_EXHAUSTED',{'decision':decision,'precision':r,'eligible':eligible,'cap':self.quantity_cap},{})
            v=self.life.run_task(t,work)
            if v.metadata['decision']!='CONTINUE':
                self.ids=tuple(range(1,n+1));self.quantity_decision=v;self._register_selection((t,));return v
            added=n;previous=t
        raise IntegrityError('No terminal quantity decision')
    def task(self,stage,b=0):return TaskId(self.life.ledger.run,self.runner.phase.name.lower(),stage,b,scenario=PROTOCOL,variant=f'exp{self.exp}')
    def _register(self,t,params,parents=()):
        self.life.ledger.register(t,cache_key(t.stage,inputs={'spec':self.spec},parameters=params,versions=self.spec['versions']),parents=parents)
    def quantity_batch(self,ids):
        for b in ids:self.quantity(b)
    def spatial_batch(self,jobs):
        for b,y in jobs:self.spatial(b,y)
    def quantity(self,b,*,prepared=None):
        if b not in self.ids:raise IntegrityError('Unplanned member')
        def work(cp,pub,stop):
            if cp is not None:raise IntegrityError('Unexpected split checkpoint')
            r=self.runner.realization(b,[y-self.base for y in self.years],experiment=self.exp) if prepared is None else prepared
            if r.realization!=b or r.phase!=self.runner.phase or r.experiment!=self.exp or r.table_digest!=self.runner.table.digest or r.solver!=self.runner.solver or r.protocol!=self.runner.protocol or len(r.horizons)!=len(self.years):raise IntegrityError('Draw identity mismatch')
            if prepared is not None:
                from prediktor_core.ctmc import project
                if not np.array_equal(r.sample.weights,self.runner.weights(b,experiment=self.exp)):raise IntegrityError('Worker weights differ from expected RNG stream')
                # Independently project the returned generator in the parent.
                # Numeric comparisons tolerate BLAS last-bit differences, while
                # worker projections remain the ones used for exact quotas.
                for y,h in zip(self.years,r.horizons):
                    if h.status=='VALID_PROJECTION':
                        if not r.fit.valid:raise IntegrityError('Worker projection from invalid generator')
                        p=project(r.fit.generator,self.runner.origin_counts,y-self.base,profile=self.runner.profile)
                        if not np.allclose(p.transition_probabilities,h.projection.transition_probabilities,rtol=1e-12,atol=1e-14) or not np.allclose(p.expected_endpoint_counts,h.projection.expected_endpoint_counts,rtol=1e-12,atol=1e-10) or not np.allclose(p.fractions,h.projection.fractions,rtol=1e-12,atol=1e-14):raise IntegrityError('Worker projection inconsistent with generator')
            out={}
            for y,h in zip(self.years,r.horizons):
                if stop():raise SafeInterruption('Split interrupted after fit')
                if h.horizon!=y-self.base:raise IntegrityError('Horizon identity mismatch')
                out[str(y)]=self.domains[y].assess(h.projection,stop) if h.status=='VALID_PROJECTION' else {'expected':None,'quotas':None,'status':h.status,'message':h.message}
            md={'realization':b,'fit_status':str(r.fit.status),'generator':None if not r.fit.valid else r.fit.generator.tolist(),'weights_identity':array_identity(r.sample.weights),'horizons':out}
            from prediktor_core.ctmc.projection_diagnostics import projection_support_report
            md['projection_support']=projection_support_report(r.sample.counts,r.fit,self.runner.origin_counts,self.domains[self.years[0]].registry.codes)
            if self.runner.solver=='newton_staged_v14':
                md['fit_diagnostics']={'warnings':list(r.fit.warnings),'selected_start':r.fit.selected_start,'log_likelihood':r.fit.log_likelihood,'starts':[{'start':s.start,'status':s.status,'projected_gradient':s.projected_gradient,'log_likelihood':s.log_likelihood,'message':s.message,'iterations':s.iterations,'evaluations':s.evaluations} for s in r.fit.starts]}
                # Compare local accepted candidates at the actual projection horizons.
                # These differences are diagnostic, not a global error certificate.
                from prediktor_core.ctmc.generator import probability_matrix
                from prediktor_core.common.exceptions import NumericalError
                diffs=[]
                if r.fit.valid:
                    for candidate in r.fit.starts:
                        if candidate.status not in ('PRELIMINARY','VALID'):continue
                        row={'start':candidate.start,'horizons':{}}
                        for y,h in zip(self.years,r.horizons):
                            if h.status!='VALID_PROJECTION':continue
                            try:
                                p=probability_matrix(candidate.generator,y-self.base,correct=True,profile=self.runner.profile)
                                row['horizons'][str(y)]={'max_abs_P_difference':float(np.max(abs(p-h.projection.transition_probabilities)))}
                            except NumericalError as exc:row['horizons'][str(y)]={'status':'UNAVAILABLE','message':str(exc)}
                        diffs.append(row)
                md['fit_diagnostics']['local_projection_differences']=diffs
            return Outcome('SPLIT_QUANTITY_RECORDED',all(h['status']=='FEASIBLE' for h in out.values()),md,{})
        return self.life.run_task(self.task('split_quantity',b),work)
    def records(self):
        l=self.life.ledger; result={}
        for b in self.ids:
            t=self.task('split_quantity',b);v=l.confirmed(t) if self._exists(t) else None
            if v is not None:result[b]=v.metadata
        return result
    def report(self):return summarize(self.records(),self.ids,self.years)
    def freeze_selection(self):
        if self.quantity_plan is not None and self.quantity_decision is None:raise IntegrityError('Quantity precision not settled')
        rep=self.report()
        if not rep['complete'] or any(not y['feasibility_complete_for_valid_projections'] for y in rep['years'].values()):raise IntegrityError('Selection requires completed feasibility of all valid projections')
        eligible=rep['common_feasible_ids']; n=min(self.spatial_B,len(eligible))
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(self.seed,spawn_key=(self.exp,))))
        selected=sorted(map(int,rng.choice(eligible,n,replace=False))) if n else []
        md={'eligible':eligible,'selected':selected,'requested':self.spatial_B,'seed':self.seed,'rule':'uniform without replacement from intersection of feasible IDs across all horizons','complete_budget':n==self.spatial_B}
        t=self.task('split_selection')
        return self.life.run_task(t,lambda cp,pub,stop:Outcome('SPLIT_SELECTION_FROZEN',n==self.spatial_B,md,{}))
    def spatial_task(self,b,y):
        return TaskId(self.life.ledger.run,self.runner.phase.name.lower(),'flus',b,y,scenario=LP,variant=f'split-exp{self.exp}')
    def spatial(self,b,y,*,prepared=None):
        l=self.life.ledger; sel=l.confirmed(self.task('split_selection'))
        if sel is None or b not in sel.metadata['selected'] or y not in self.years:raise IntegrityError('Unselected spatial member')
        v=l.confirmed(self.task('split_quantity',b)); q=np.asarray(v.metadata['horizons'][str(y)]['quotas'],np.int64); d=self.domains[y]
        t=self.spatial_task(b,y)
        return durable_endpoint_lp(self.life,t,d.initial,d.mask,d.suitability,d.allowed,q,parents=(self.task('split_selection'),self.task('split_quantity',b)),prepared=prepared)

    def finish(self):
        """Use this gate, not bare Lifecycle.finish, for the isolated route."""
        l=self.life.ledger; sel=l.confirmed(self.task('split_selection'))
        if sel is None:raise IntegrityError('Selection not confirmed')
        for b in sel.metadata['selected']:
            for y in self.years:
                v=l.confirmed(self.spatial_task(b,y))
                if v is None:raise IntegrityError('Spatial member not confirmed')
                if v.metadata['status']!='EXACT_CONVERGENCE':raise IntegrityError('Selected feasible member did not yield exact map; do not replace')
        self.life.finish()
