"""Opt-in experimental CTMC solver, Gate 30.6. Same exact likelihood and acceptance limit.
Not enabled by controller; no change to reference fit path.
"""
import numpy as np
from scipy.optimize import minimize
from prediktor_core.common.exceptions import NumericalError


def refine(objective, initial_z, exposure, *, centered=False):
    from .optimization import projected_gradient
    E=np.asarray(exposure,dtype=float)
    scale=np.broadcast_to((.02*np.clip(np.sqrt(E.max()/np.maximum(E,1)),1,30))[:,None],(len(E),len(E)))[objective.off]
    x=np.asarray(initial_z,dtype=float).copy()/scale
    evaluations=0
    def evaluate(z):
        nonlocal evaluations
        evaluations+=1
        return objective(z)
    f,g0=evaluate(x*scale);g=g0*scale
    status='ITERATION_LIMIT'
    for it in range(1,31):
        if not np.isfinite(f) or not np.isfinite(g0).all():
            status='INVALID_EVALUATION';break
        if np.max(np.abs(projected_gradient(x*scale,g0)))<=objective.profile.ctmc_projected_gradient_limit:
            status='STATIONARY_THRESHOLD';break
        free=np.flatnonzero((x>0)|(g<0));gf=g[free]
        H=np.empty((len(free),len(free)))
        for j,k in enumerate(free):
            h=1e-5*max(1.,abs(x[k]));y=x.copy();y[k]+=h
            _,gp=evaluate(y*scale)
            if centered and x[k]>=h:
                y[k]=x[k]-h;_,gm=evaluate(y*scale);H[:,j]=((gp-gm)*scale)[free]/(2*h)
            else:H[:,j]=(gp*scale-g)[free]/h
        if not np.isfinite(H).all():status='INVALID_HESSIAN';break
        H=(H+H.T)/2
        ds=1/np.sqrt(np.maximum(np.abs(H.diagonal()),1e-8));A=ds[:,None]*H*ds[None,:]
        A+=max(1e-5,-np.linalg.eigvalsh(A)[0]+1e-4)*np.eye(len(free));b=gf*ds
        lo=np.maximum(-x[free]/ds,-2.);hi=np.full(len(free),2.)
        r=minimize(lambda p:(float(b@p+.5*p@(A@p)),b+A@p),np.zeros(len(free)),jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi)),options=dict(maxiter=1000,gtol=1e-11,ftol=1e-15,maxcor=30))
        d=np.zeros_like(x);d[free]=r.x*ds
        ok=False
        for j in range(45):
            y=np.maximum(x+2.**(-j)*d,0);gd=g@(y-x)
            if not np.isfinite(gd) or gd>=0:continue
            fy,gy0=evaluate(y*scale)
            if np.isfinite(fy) and np.isfinite(gy0).all() and fy<=f+1e-4*gd:
                ok=True;break
        if not ok:status='LINE_SEARCH_FAILURE';break
        x,f,g0=y,fy,gy0;g=g0*scale
    return x*scale,status,it,evaluations


def fit_start(objective, initial_z, exposure):
    """Restart from identical initial rates on failed forward attempt; no extra random start."""
    from .optimization import projected_gradient
    total_it=total_eval=0;messages=[]
    for centered in (False,True):
        name='centered' if centered else 'forward'
        try:
            z,status,it,ev=refine(objective,initial_z,exposure,centered=centered)
            total_it+=it;total_eval+=ev
            f,g=objective.evaluate(z);total_eval+=1
            pg=float(np.max(np.abs(projected_gradient(z,g))))
            messages.append(f'{name}: {status}; pg={pg:.9g}')
            if status=='STATIONARY_THRESHOLD' and pg<=objective.profile.ctmc_projected_gradient_limit:
                return z,True,total_it,total_eval,'; '.join(messages)
        except (NumericalError,ValueError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as exc:
            messages.append(f'{name}: {type(exc).__name__}: {exc}')
    return np.asarray(initial_z).copy(),False,total_it,total_eval,'; '.join(messages)
