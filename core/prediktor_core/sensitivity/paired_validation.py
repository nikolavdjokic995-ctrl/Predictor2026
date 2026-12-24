"""Score paired terminal members on the independent holdout mask only."""
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.inputs.verification import evaluation_inputs
from prediktor_core.validation.ensemble import _verify
from prediktor_core.validation.metrics import map_metrics
from prediktor_core.ensemble.products import distribution


def paired_validation(config,v,reference,alternative,products):
    year=_verify(v,reference)
    if _verify(v,alternative)!=year:raise IntegrityError('Validation horizons differ')
    observed,m,union=evaluation_inputs(config,v);K=union.size
    axis=np.searchsorted(union.codes,v.classes.codes)
    def encode(a):
        x=np.full(m.shape,-1,np.int64);x[m]=axis[a[m]];return x
    initial=encode(v.initial_lulc);o=union.encode(observed.values,m)
    def metrics(a):
        q,_=map_metrics(initial,encode(a),o,m,K)
        return {k:q[k] for k in ('OA','kappa','macro_F1')}|{'FoM':q['change']['FoM']}
    def comparison(a,b):
        x,y=metrics(a),metrics(b)
        return {'reference':x,'alternative':y,'delta':{k:None if x[k] is None or y[k] is None else y[k]-x[k] for k in x}}
    rr={r.realization:r for r in reference.members if r.status.valid_map};aa={r.realization:r for r in alternative.members if r.status.valid_map}
    ids=sorted(rr.keys()&aa.keys())
    if products['B_pair']!=len(ids) or (ids and list(products['ids'])!=ids):raise IntegrityError('Paired validation IDs differ')
    rows=[{'realization':i,**comparison(rr[i].map,aa[i].map)} for i in ids] if m.any() else []
    summary={k:distribution([r['delta'][k] for r in rows if r['delta'][k] is not None]) for k in ('OA','kappa','macro_F1','FoM')}
    return {'year':year,'n_v':int(m.sum()),'observed_identity':observed.metadata(),'class_codes':union.codes,'B_pair':len(ids),
            'status':'EMPTY_EVALUATION_DOMAIN' if not m.any() else ('AVAILABLE' if ids else 'NO_VALID_PAIRS'),
            'per_id':rows,'delta_summary':summary,
            'modal':comparison(products['reference']['mode'],products['alternative']['mode']) if ids and m.any() else None}
