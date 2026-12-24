# Changelog

## 2.0 (December 2026)
Complete rewrite; old projects of 1.0.0 / 10.7 cannot be opened.
- Amount of change: continuous-time Markov chain (any horizon, unequal map intervals) whose exit rates depend on the predictors
  (proportional intensities with a softplus link, maximum likelihood).
- Location: conditional random forest (one forest per origin class, predictors plus 3×3 neighbourhood).
- Allocation: endpoint linear program with the class quotas, transition rules and restriction areas.
- Built-in model check: rolling-origin hindcast with frozen predictions, three null models (no change, random location, distance),
  criteria K1–K4, plus overall accuracy, kappa, Kappa Simulation, Figure of Merit components, producer's/user's accuracy of change
  and quantity/allocation disagreement for comparison with other studies.
- Empirical 50% / 90% uncertainty bands for class areas and total change.
- Optional sensitivity analysis (leave one predictor / one calibration map out).
- Outputs: projection and change-suitability maps, from–to change maps, transition matrices, class-area tables with bands,
  quantity-model coefficients, HTML reports, run configuration with SHA-256 of every input.
- Validated portable Windows runtime (Python 3.13.17 + pinned packages): installed once from Setup or included in the full package.
- New: standalone Windows program (no QGIS needed) with the same interface and results.
- Every methodological change was adopted only after a pre-registered test on data not used in development.

## 10.7 / 1.0.0 (April 2026)
Earlier CA-Markov / random-forest plugin (scenario multipliers, neighbourhood allocation). Superseded by 2.0.
