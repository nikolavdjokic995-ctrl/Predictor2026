"""Research-only sufficient nonattainment witness, including unequal durations.
Exact rational arithmetic on represented counts; no tolerance-based proof.
"""
from fractions import Fraction
from dataclasses import dataclass
import math
import numpy as np
from .generator import validate_history
from .weighted import validate_weighted

@dataclass(frozen=True)
class LimitDiagnostic:
    status: str
    saturated_ll: float | None = None
    limit_matrix: tuple | None = None


def diagnose_idempotent_limit(counts, durations, *, weighted=False):
    """If each duration's fully observed empirical transition matrix is the
    same nonidentity idempotent E, Q=c(E-I) approaches E at all durations.
    The rowwise saturated LL is a supremum unattainable by finite Q because
    E is singular. Otherwise return NO_WITNESS (not evidence of existence).
    Weighted counts treated as exact represented binary64 numbers.
    """
    C,t=(validate_weighted if weighted else validate_history)(counts,durations)
    K=C.shape[1]; conv=(lambda v: Fraction(float(v))) if weighted else (lambda v: Fraction(int(v)))
    E=None; ll=0.
    for dt in np.unique(t):
        table=[[sum((conv(v) for v in C[t==dt,i,j]),Fraction(0)) for j in range(K)] for i in range(K)]
        n=[sum(row) for row in table]
        if not all(n): return LimitDiagnostic('MISSING_SOURCE_ROW')
        P=tuple(tuple(v/n[i] for v in row) for i,row in enumerate(table))
        if E is not None and P!=E: return LimitDiagnostic('NO_WITNESS')
        E=P
        for i,row in enumerate(table):
            for j,v in enumerate(row):
                if v:
                    p=P[i][j]; fp=float(p)
                    ll+=float(v)*(math.log(fp) if fp>0 else math.log(p.numerator)-math.log(p.denominator))
    if all(E[i][j]==(i==j) for i in range(K) for j in range(K)): return LimitDiagnostic('IDENTITY_FINITE_MAXIMUM',0.,tuple(tuple(float(v) for v in row) for row in E))
    if any(sum(E[i][k]*E[k][j] for k in range(K))!=E[i][j] for i in range(K) for j in range(K)):
        return LimitDiagnostic('NO_WITNESS')
    return LimitDiagnostic('NONATTAINED_SUPREMUM',ll,tuple(tuple(float(v) for v in row) for row in E))
