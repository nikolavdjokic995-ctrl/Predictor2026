import numpy as np

def sample_order(cell, year, y, group, seed, min_class=20, min_transition=10):
    cell, year, y, group = map(np.asarray,(cell,year,y,group))
    if any(a.ndim!=1 or a.dtype.kind not in 'iu' or len(a)!=len(y) for a in (cell,year,y,group)) or not len(y) or np.any(y<0):
        raise ValueError('Invalid location-year sample axes')
    if len(np.unique(np.column_stack((cell,year)),axis=0))!=len(y):
        raise ValueError('Duplicate location-year')
    cells, inv = np.unique(cell, return_inverse=True); years = np.unique(year); k = int(y.max())+1
    mat = np.full((len(cells),len(years)),-1,dtype=np.int64); mat[inv,np.searchsorted(years,year)] = y
    groups = np.empty(len(cells),dtype=np.int64); groups[inv]=group
    if not np.array_equal(groups[inv],group): raise ValueError("Location assigned to multiple spatial groups")
    rng=np.random.default_rng(seed); rank=np.empty(len(cells),dtype=np.int64);rank[rng.permutation(len(cells))]=np.arange(len(cells))
    forced=np.zeros(len(cells),bool); supports=[]
    for c in range(k):
        ids=np.flatnonzero(np.any(mat==c,axis=1))
        if len(ids):supports.append(('class',str(c),ids,min_class))
    for i in range(k):
        for j in range(k):
            if i==j:continue
            ids=np.flatnonzero(np.any((mat[:,:-1]==i)&(mat[:,1:]==j),axis=1))
            if len(ids):supports.append(('transition',f'{i}->{j}',ids,min_transition))
    for kind,key,ids,target in sorted(supports,key=lambda z:(len(z[2]),z[0],z[1])):
        need=min(target,len(ids))-int(forced[ids].sum())
        if need>0:
            pool=ids[~forced[ids]];forced[pool[np.argsort(rank[pool])[:need]]]=True
    blocks=[]
    for g in np.unique(groups):
        ids=np.flatnonzero(groups==g);blocks.append(ids[np.argsort(rank[ids])])
    def draw(frac):
        if not 0<frac<=1: raise ValueError("Invalid sample fraction")
        chosen=forced.copy()
        for ids in blocks:chosen[ids[:int(np.ceil(frac*len(ids)))]]=True
        stats=[{'kind':kind,'key':key,'available':len(ids),'selected':int(chosen[ids].sum()),'target':min(target,len(ids))} for kind,key,ids,target in supports]
        assert all(r['selected']>=r['target'] for r in stats)  # nosec
        return np.flatnonzero(chosen[inv]),{'locations':int(chosen.sum()),'total_locations':len(cells),'forced_locations':int(forced.sum()),'supports':stats}
    return draw

if __name__=='__main__':
    cell=np.tile(np.arange(100),3);year=np.repeat([2000,2007,2014],100);group=cell//10;y=np.zeros(300,int)
    y[100+13]=1;y[200+13]=2;y[200+97]=2
    d=sample_order(cell,year,y,group,123);a,sa=d(.05);b,sb=d(.20);c,sc=d(1)
    assert set(a)<=set(b)<=set(c) and len(c)==300 and set(cell[a])>={13,97}  # nosec
    assert all((cell[a]==x).sum()==3 for x in set(cell[a]))  # nosec
    print('PASS rare class/transition, nested location-year sample',sa)
