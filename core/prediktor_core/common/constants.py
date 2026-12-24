from dataclasses import dataclass, asdict

SCHEMA_VERSION = "1.0"
METHODOLOGY_VERSION = "1.0"
MASTER_SEED = 42
RNG_SCHEMA_VERSION = 1

@dataclass(frozen=True, slots=True)
class ReferenceProfile:
    name: str = "reference_v1"
    master_seed: int = MASTER_SEED
    ctmc_starts: int = 3
    ctmc_maxiter: int = 2000
    ctmc_maxfun: int = 100001
    ctmc_maxls: int = 50
    ctmc_maxcor: int = 10
    ctmc_ftol: float = 1e-14
    ctmc_gtol: float = 1e-8
    ctmc_projected_gradient_limit: float = 1e-6
    rf_folds: int = 5
    rf_block_m: int = 5000
    tpe_trials: int = 200
    tpe_startup: int = 30
    tpe_ei_candidates: int = 24
    permutation_repeats: int = 10
    flus_neighborhood: int = 3
    flus_weight: float = 1.0
    cars_mu: float = 0.1
    threshold_delta: float = 0.9
    threshold_sigma: float = 0.5
    flus_maxiter: int = 500
    ensemble_size: int = 1000
    stability_prefixes: tuple[int, ...] = (100, 200, 400, 800, 1000)
    pilot_sizes: tuple[int, ...] = (800, 1600, 3200, 6400)
    pilot_relative_mcse: float = 0.05
    pilot_length_absolute_mcse: float = 0.5
    pilot_horizon_factors: tuple[float, ...] = (0.5, 1., 2.)
    checkpoint_iterations: int = 10
    tile_size: int = 512
    probability_bound_tol: float = 1e-12
    probability_sum_tol: float = 1e-10

    def to_dict(self) -> dict:
        return asdict(self)

REFERENCE_PROFILE = ReferenceProfile()
