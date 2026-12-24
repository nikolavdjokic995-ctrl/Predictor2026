"""Research-only exact likelihood existence diagnostic for two states, one distinct duration.
Does not change solver acceptance, constrain rates, or generalize to K>2.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from .generator import validate_history
from .weighted import validate_weighted

@dataclass(frozen=True)
class TwoStateDiagnostic:
    status: str
    empirical_switch_sum: float | None = None
    gap_to_saturation: float | None = None
    generator: tuple | None = None
    log_likelihood_supremum: float | None = None


def diagnose_two_state(counts, durations, *, weighted=False):
    """Exact finite MLE or supremum for the represented counts when applicable.

    The weighted case interprets each binary64 count exactly, including its rounding;
    near saturation a separate status is returned rather than an unstable declaration.
    Neither a near-boundary status nor a finite MLE asserts statistical identification
    or predictive validity. No result for unequal durations or missing source rows.
    """
    C,t=(validate_weighted if weighted else validate_history)(counts,durations)
    if C.shape[1]!=2 or not np.all(t==t[0]):
        return TwoStateDiagnostic('OUT_OF_SCOPE')
    conv=(lambda x:Fraction(float(x))) if weighted else (lambda x:Fraction(int(x)))
    a,b,c,d=(sum((conv(x) for x in C[:,i,j]),Fraction(0)) for i,j in ((0,0),(0,1),(1,0),(1,1)))
    n0,n1=a+b,c+d
    if not n0 or not n1:return TwoStateDiagnostic('MISSING_SOURCE_ROW')
    p,q=b/n0,c/n1;s=p+q;gap=1-s
    if weighted and abs(gap)<=Fraction(1,10**12):
        return TwoStateDiagnostic('NEAR_SATURATION_WEIGHTED',float(s),float(gap))
    def logterm(n,prob):
        if not n:return 0.
        x=float(prob)
        lp=math.log(x) if x>0 else math.log(prob.numerator)-math.log(prob.denominator)
        return float(n)*lp
    if s>=1:
        x=(b+d)/(n0+n1)
        sup=logterm(a+c,1-x)+logterm(b+d,x)
        return TwoStateDiagnostic('NONATTAINED_SUPREMUM',float(s),float(gap),None,sup)
    if not s:
        return TwoStateDiagnostic('FINITE_MLE',0.,1.,((0.,0.),(0.,0.)),0.)
    # log(gap) is stable for gap close to zero; log1p is stable for small s.
    v=(-math.log1p(-float(s)) if s<Fraction(1,2) else -math.log(float(gap)))/float(t[0])
    aa=v*float(p/s);bb=v*float(q/s)
    if not math.isfinite(aa+bb) or (p and not aa) or (q and not bb):return TwoStateDiagnostic('FINITE_MLE_NUMERIC_RANGE',float(s),float(gap))
    ll=logterm(a,1-p)+logterm(b,p)+logterm(c,q)+logterm(d,1-q)
    return TwoStateDiagnostic('FINITE_MLE',float(s),float(gap),((-aa,aa),(bb,-bb)),ll)
