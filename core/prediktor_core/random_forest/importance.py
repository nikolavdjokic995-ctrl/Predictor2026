"""Grouped permutation importance on original (not encoded) predictors."""
import numpy as np
from prediktor_core.rng.streams import StreamKey,Mechanism
from .training import probabilities,brier


def permuted_column(s,j,indices,rng):
    x=s.columns[j][indices];cells=s.cell[indices];years=s.years[indices];z=x.copy();movable=np.zeros(len(x),bool)
    if s.temporal[j]=='dynamic':
        for year in np.unique(years):
            p=np.flatnonzero(years==year)
            if len(p)>1:movable[p]=True;z[p]=x[rng.permutation(p)]
    else:
        # Static values permuted by location within identical availability signatures.
        groups={};loc={}
        for p,cell in enumerate(cells):loc.setdefault(int(cell),[]).append(p)
        for cell,rows in sorted(loc.items()):
            signature=tuple(sorted(map(int,years[rows])));groups.setdefault(signature,[]).append(cell)
        for signature,ls in sorted(groups.items()):
            if len(ls)<2:continue
            for a,b in zip(ls,rng.permutation(ls)):
                pa=loc[a];pb=loc[int(b)];by_year={int(years[p]):p for p in pb}
                for p in pa:z[p]=x[by_year[int(years[p])]];movable[p]=True
    return z,movable,z!=x


class PermutationPlan:
    """Fold-local immutable grouping, reused for every predictor/repeat.

    Preserve the reference sorted signature/location order and RNG calls.
    Row matrices align the same years across locations; incomplete histories
    remain separate groups. Duplicate location/year pairs use the legacy path.
    """
    def __init__(self, s, indices):
        self.cells=s.cell[indices]; self.years=s.years[indices]
        self.dynamic=tuple(np.flatnonzero(self.years==y) for y in np.unique(self.years))
        order=np.lexsort((self.years,self.cells))
        cells=self.cells[order]; years=self.years[order]
        self.static=None
        if len(order)>1 and np.any((cells[1:]==cells[:-1])&(years[1:]==years[:-1])):return
        starts=np.r_[0,np.flatnonzero(cells[1:]!=cells[:-1])+1,len(cells)] if len(cells) else np.array([0])
        lengths=np.diff(starts)
        if len(lengths) and np.all(lengths==lengths[0]):
            row_grid=order.reshape(-1,lengths[0]); year_grid=years.reshape(row_grid.shape)
            if np.all(year_grid==year_grid[0]):
                self.static=(row_grid,) if len(row_grid)>1 else ();return
        groups={}
        for lo,hi in zip(starts[:-1],starts[1:]):
            signature=tuple(map(int,years[lo:hi]))
            groups.setdefault(signature,[]).append(order[lo:hi])
        self.static=tuple(np.stack(rows) for _,rows in sorted(groups.items()) if len(rows)>1)
    def apply(self,s,j,indices,rng):
        if s.temporal[j]!='dynamic' and self.static is None:return permuted_column(s,j,indices,rng)
        x=s.columns[j][indices];z=x.copy();movable=np.zeros(len(x),bool)
        if s.temporal[j]=='dynamic':
            for p in self.dynamic:
                if len(p)>1:movable[p]=True;z[p]=x[rng.permutation(p)]
        else:
            for rows in self.static:
                # Reference shuffles the sorted location list; shuffling its
                # positional axis consumes the identical PCG64 stream.
                z[rows]=x[rows[rng.permutation(len(rows))]];movable[rows]=True
        return z,movable,z!=x


def permutation_importance(s,prepared,models,baseline,profile,*,fold_callback=None):
    results=[];K=len(s.class_codes)
    plans=[PermutationPlan(s,f.test) for f in prepared]
    for j,id in enumerate(s.ids):
        values=[];movement=[];changes=[]
        for r in range(profile.permutation_repeats):
            total=0.;move=changed=0;locations=0
            for fidx,(f,model) in enumerate(zip(prepared,models)):
                def compute():
                    rng=StreamKey(s.phase,Mechanism.PERMUTATION,extra=(j,fidx,r)).generator();cols=[x[f.test] for x in s.columns];cols[j],mov,chg=plans[fidx].apply(s,j,f.test,rng)
                    p=probabilities(model,f.encoder.transform(cols),K)
                    return (brier(s.y[f.test],p)*len(f.test),len(np.unique(s.cell[f.test])),len(np.unique(s.cell[f.test][mov])),len(np.unique(s.cell[f.test][chg])))
                t,n,a,b=compute() if fold_callback is None else fold_callback(j,r,fidx,compute)
                total+=t;locations+=n;move+=a;changed+=b
            values.append(total/len(s.y)-baseline);movement.append(move/locations);changes.append(changed/locations)
        results.append({'predictor':id,'mean':float(np.mean(values)) if any(movement) else None,'sd':float(np.std(values,ddof=1)) if any(movement) and len(values)>1 else None,'differences':values if any(movement) else [],'movable_fraction':movement,'changed_fraction':changes})
    return results


def permutation_importance_sequential(s,prepared,load_model,baseline,profile,*,fold_callback=None,grouped_callback=None):
    """Visit folds first, retaining exactly one forest. For each predictor/repeat
    retain the reference fold addition order and RNG key, independent of task
    visitation order. Only scalar accumulators survive a fold boundary.
    """
    K=len(s.class_codes);R=profile.permutation_repeats
    accum=[[[0.,0,0,0] for _ in range(R)] for _ in s.ids]
    for fidx,f in enumerate(prepared):
        model=load_model(fidx);plan=None
        def prepare(j,r):
            nonlocal plan
            if plan is None:plan=PermutationPlan(s,f.test)
            rng=StreamKey(s.phase,Mechanism.PERMUTATION,extra=(j,fidx,r)).generator()
            cols=[x[f.test] for x in s.columns];cols[j],mov,chg=plan.apply(s,j,f.test,rng)
            return f.encoder.transform(cols), (len(np.unique(s.cell[f.test])),len(np.unique(s.cell[f.test][mov])),len(np.unique(s.cell[f.test][chg])))
        if grouped_callback is not None:
            # Bounded extra working set (engineering estimate, not a hard cap).
            # Sparse encoded rows have at most one nonzero per predictor.
            per_input=max(1,len(f.test)*(64*len(s.ids)+32*K+32))
            size=max(1,min(4,(32*1024**2)//per_input))
            keys=[(j,r) for j in range(len(s.ids)) for r in range(R)]
            for start in range(0,len(keys),size):
                batch=keys[start:start+size]
                values=grouped_callback(fidx,model,batch,prepare,s.y[f.test],K)
                for (j,r),(t,n,a,b) in zip(batch,values,strict=True):
                    row=accum[j][r];row[0]+=t;row[1]+=n;row[2]+=a;row[3]+=b
        else:
            for j in range(len(s.ids)):
                for r in range(R):
                    def compute():
                        X,counts=prepare(j,r)
                        p=probabilities(model,X,K)
                        return (brier(s.y[f.test],p)*len(f.test),*counts)
                    t,n,a,b=compute() if fold_callback is None else fold_callback(j,r,fidx,compute)
                    row=accum[j][r];row[0]+=t;row[1]+=n;row[2]+=a;row[3]+=b
                    del compute
        del prepare
        del model,f,plan
    results=[]
    for j,id in enumerate(s.ids):
        values=[t/len(s.y)-baseline for t,n,a,b in accum[j]]
        movement=[a/n for t,n,a,b in accum[j]];changes=[b/n for t,n,a,b in accum[j]]
        results.append({'predictor':id,'mean':float(np.mean(values)) if any(movement) else None,'sd':float(np.std(values,ddof=1)) if any(movement) and len(values)>1 else None,'differences':values if any(movement) else [],'movable_fraction':movement,'changed_fraction':changes})
    return results
