"""Explicit, domain-independent experimental numerical policy."""
from prediktor_core.common.exceptions import InputVerificationError, IntegrityError

EXPERIMENTAL = "newton_experimental"

def solver_identity(solver):
    if solver == "reference": return None
    if solver == EXPERIMENTAL: return {"solver": EXPERIMENTAL, "protocol": "forward-centered-newton-v1"}
    raise InputVerificationError("Unknown CTMC solver")

def admit_ctmc_solver(solver, rf_strategy, *, reuse=False, sensitivity=False):
    identity = solver_identity(solver)
    if identity and (rf_strategy != "m12-ledger" or reuse or sensitivity):
        raise InputVerificationError("Experimental CTMC solver requires M1.2 RF without sensitivity or cross-run reuse")
    return identity

def solver_from_manifest(manifest):
    identity = manifest.get("ctmc_numerical_policy")
    if identity is None: return "reference"
    if identity == solver_identity(EXPERIMENTAL): return EXPERIMENTAL
    raise IntegrityError("Unknown saved CTMC numerical policy")

def solver_parameters(solver):
    identity = solver_identity(solver)
    return {} if identity is None else {"ctmc_numerical_policy": identity}
