"""Opt-in durable fold-prefix checkpoints for an RF objective.

Only the pending trial owns OOF scratch. The terminal result continues to
contain the reference pooled Float64 Brier and ordered probability hashes.
"""
import numpy as np
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.execution.lifecycle import artifact_path
from prediktor_core.execution.resources import check_disk_space
from prediktor_core.storage.rf_scratch import owned_rf_stage
from .training import brier, _bytes_digest

SCHEMA='rf-objective-fold-prefix-v1'
NAME='oof.npy'


def checkpointed_objective(store, task, key, s, p, prepared, callback, prior, publish):
    K=len(s.class_codes)
    shape=(len(s.y),K)
    hashes=[]
    if prior is None:
        oof=np.full(shape,np.nan,dtype=np.float64)
    else:
        md=prior.metadata
        try:
            if (set(md)!={'schema','key','fold_hashes'} or md['schema']!=SCHEMA or md['key']!=key
                    or not isinstance(md['fold_hashes'],list) or not 1<=len(md['fold_hashes'])<=len(prepared)
                    or [f['name'] for f in prior.files]!=[NAME]):raise ValueError('checkpoint contract')
            hashes=list(md['fold_hashes'])
            oof=np.load(artifact_path(store.l,prior,NAME),allow_pickle=False)
            if oof.shape!=shape or oof.dtype!=np.float64 or not oof.flags.c_contiguous:
                raise ValueError('checkpoint array')
        except (OSError,ValueError,TypeError,KeyError) as exc:
            raise IntegrityError('Invalid RF objective fold checkpoint') from exc
    restored=len(hashes)
    covered=np.zeros(shape[0],dtype=bool)
    for i,f in enumerate(prepared):
        store.boundary()
        if i==restored and not np.isnan(oof[~covered]).all():
            raise IntegrityError('Unexpected RF objective checkpoint rows')
        if covered[f.test].any():raise IntegrityError('Overlapping RF objective folds')
        covered[f.test]=True
        if i<restored:
            values=oof[f.test]
            if _bytes_digest(values)[2]!=hashes[i] or not np.isfinite(values).all():
                raise IntegrityError('RF objective restored fold differs from checkpoint')
            del values,f
            continue
        model,values=callback(i,f,p)
        oof[f.test]=values
        hashes.append(_bytes_digest(values)[2])
        del model,values,f
        # Staging plus immutable publication; reserve checked before either copy.
        with owned_rf_stage(store.l) as folder:
            check_disk_space(folder,{'total_payload_estimate':2*(oof.nbytes+4096)},
                             reserve_bytes=store._group_disk_reserve or 0)
            path=folder/NAME
            np.save(path,oof,allow_pickle=False)
            publish({'schema':SCHEMA,'key':key,'fold_hashes':list(hashes)},{NAME:path})
        store.boundary()
    if not covered.all() or not np.isfinite(oof).all():raise IntegrityError('Incomplete checkpointed RF objective')
    return brier(s.y,oof),hashes
