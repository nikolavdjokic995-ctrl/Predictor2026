"""Research-only support diagnostics for equal-probability NBB.
No independence of observed spatial blocks is assumed by the draw formula.
Effective concentration is not a count of independent observations.
"""
import numpy as np


def support_diagnostics(counts):
    """Counts by block and event (any pooled or interval-specific category).
    For M draws with replacement, return exact omission probabilities, expected
    number of omitted observed events and bounds for probability of any omission.
    Bounds apply conditional on the fixed table, not on the population process.
    """
    x=np.asarray(counts,dtype=float)
    if x.ndim!=2 or x.shape[0]<2 or x.shape[1]<1 or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('Expected finite nonnegative M by E counts, M>=2')
    M=x.shape[0]; total=x.sum(0); k=(x>0).sum(0); present=k>0
    prob=(1-k/M)**M
    norm=np.divide(x,total,out=np.zeros_like(x),where=total>0)
    eff=np.divide(1,(norm**2).sum(0),out=np.zeros_like(total),where=present)
    observed=prob[present];expected=float(observed.sum())
    return dict(blocks=M,counts=total,presence=k,omission=prob,effective_support=eff,
                expected_omitted=expected,any_omission_lower=float(observed.max(initial=0)),
                any_omission_upper=min(1.,expected))
