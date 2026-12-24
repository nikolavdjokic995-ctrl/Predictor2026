# Predictor2026 — Methodology (version 2.0, December 2026)

The methodology was frozen in version 1.5 (23 Dec 2026). Versions 1.6–2.0 changed only the runtime, the interface and additional outputs; the computation core is byte-identical to 1.5.0.

## 1. Model structure
| Component | Method | Implementation |
|---|---|---|
| Baseline transition rates | Continuous-time Markov chain, P(t) = exp(tQ); generator fitted to observed transition counts (`newton_staged_v14`), quotas by largest remainder plus fixed rounding | `prediktor_core.ctmc`, `prediktor_core.flus.endpoint_lp.quotas_from_generator` |
| Location of change | Conditional random forest: one forest per origin class. Predictors are the user's, plus 3×3 neighbourhood class shares; all observed changes are used plus at most 1,250 persistence samples per class and interval, with inverse-inclusion weights | `prediktor_core.random_forest.conditional` |
| Quantity of change | CTMC with covariates: predictors change the exit rates of each class (section 1a); baseline CTMC optional | `prediktor_m14.covariate_ctmc` |
| Allocation | Endpoint linear program that maximises total suitability subject to class quotas, the user's transition rules and restriction areas | `prediktor_core.flus.endpoint_lp.allocate` |
| Numerical safeguard | Suitability backstop S = (1−δ)·RF + δ·distance, δ = 10⁻⁶. It guarantees feasibility and breaks ties | `prediktor_diagnostics.policy` |

## 1a. Quantities: CTMC with covariates (version 1.4, default)
- **Model:** proportional exit intensities (Kalbfleisch and Lawless 1985). For a cell of class i with covariates z, the intensity of leaving i is
  λ_i(z) = (−q_ii) · exp(β_i'z) / m_i, and the destination split π_ij = q_ij / Σ_k≠i q_ik comes from the baseline CTMC. m_i keeps the average intensity at the
  calibration composition equal to the baseline CTMC.
- **Estimation:** β_i by penalised maximum likelihood (L2 = 1 on standardised covariates) of the grouped continuous-time exit model
  P(leave i within Δ | z) = 1 − exp(−Δ·exp(α_i + β_i'z)) (complementary log-log link with offset log Δ; Prentice and Gloeckler 1978) on the calibration map pairs,
  so unequal gaps are handled. Classes with fewer than 50 exits keep the baseline rate.
- **Covariates:** the user's continuous predictors (static, and dynamic ones in the year of each interval start), plus two start-state covariates from the map:
  share of the same class within 1 km and log(1 + distance to another class). Categorical predictors are used only by the random forest.
- **Projection:** cells of each class are split into 10 quantile groups of β_i'z and projected with the group's intensities; the expected class areas are the sum.
  Cells prone to change leave first, so total change slows over time instead of continuing at the average historical rate. With dynamic predictor projections,
  the second half of the horizon uses the target-year values.
- **Validation (pre-registered, MDR-VER61):** 21 areas never used in development, 105 folds: median change-count error 0.249 vs 0.281 for the baseline CTMC, better
  in 93/105 folds, K4 68 vs 61, quantity disagreement 0.0088 vs 0.0089, 90% class-band coverage 0.96. 12-year horizon (descriptive): predicted/observed 1.47 vs 1.54.
  Internal basins (development): 0.310 vs 0.320, better in 21/30.
- **Intensity link (version 1.4.2):** softplus, λ_i(z) = (−q_ii)·softplus(α_i + β_i's)/mean_cal softplus(·) with α_i, β_i fitted by maximum likelihood
  (Wiemann et al. 2024). On 105 independent folds it is non-inferior to the exponential link (change-count error 0.249 for both), so it is the default.
  For rare land-cover transitions α_i is strongly negative and softplus behaves almost like the exponential link; it does not by itself prevent extreme
  extrapolation. Clamping of dynamic predictors is off by default (user decision) and available only as an option for sensitivity analysis.
- **Extrapolation guard (version 1.4.1, now optional):** in projections, dynamic predictors are limited to the range seen in calibration for each class (clamping);
  the report lists the share of cells outside that range. The random forest never extrapolates (values beyond the training range act like the edge value).
- **Dynamic predictors tested on Toplica (MDR-VER62/63, descriptive, 2 historical folds):**
  - ClimateEU normals (P and T May–Sept, BIO17, FAI): the historical check got worse (2016→2022 predicted/observed changes 1.53–1.56 vs 1.04 with spatial
    predictors only). The covariates mostly carry spatial (elevation) contrasts; warming between calibration years was read as "more change", while observed change
    slowed. Climate variants are therefore reported only as sensitivity scenarios (space-for-time assumption). Without clamping, built-up area collapsed in 2085 in that
    experiment; the cause was the spurious built-up loss in GLC_FCS30D after 2016, and it is resolved by the irreversibility rule (section 1b)
    and the map cleaning described in section 1c, not by clamping.
  - GHSL population (log density, as-of series): neutral in the historical check; depopulation lowers projected change by 2–4% (2085: 26,068 vs 27,049 cells).
- The baseline CTMC remains available (Setup → Quantities → Baseline CTMC).

## 1b. Transition rules in the quantities (version 1.5)
- Transition rules whose restriction area covers the whole study area (scope "domain"), including the Inputs option *Classes that cannot change
  into other classes*, now constrain the quantities as well as the allocation: prohibited CTMC rates are structural zeros (q_ij = 0, diagonal
  re-balanced) in the baseline and covariate models, in the configuration choice and in the model check. Rules limited to a restriction raster
  affect only the allocation (reported as a warning). The option is generic: it is empty by default and the plugin never selects classes itself.
- Typical use: built-up land, which does not physically revert; in products with classification noise at settlement edges or later
  inconsistencies (e.g. GLC_FCS30D built-up after 2016) the rule also removes spurious losses.

## 2. Calibration rules
- **Map intervals:** maps do not need equal time gaps; the CTMC is fitted on the actual intervals and projects to any target year.
- **Evaluation horizon (equal gaps):** h = the smallest multiple of the native map step that is ≥ 6 years.
- **Unequal gaps:** the model check uses the last (up to 4) consecutive map pairs whose origin has at least one earlier map; CTMC candidate configurations are all maps up to the origin, or the last 4 or 3 maps; the random forest trains on all consecutive map pairs up to the origin. Results for equally spaced series are unchanged by this rule.
- **CTMC configuration:** step s ∈ {d, 3d, 6d} with h/2 ≤ s ≤ h, and window W ∈ {all, 2h, h}. For annual maps (h = 6) the candidate steps are 3 and 6 years: a 1-year step carries year-to-year classification flicker into the rates and over-predicts change (pre-registered test MDR-VER59, see section 5).
- **Configuration choice (projection):** the configuration with the lowest mean (quantity disagreement + change-count error) over up to 4 rolling development folds of the user's own history. Ties go to the longer step, then the longer window. If the chosen configuration's fit fails, the next valid one is used.
- **Nested choice in the model check:** for each check fold the configuration is chosen again, using only development folds that end at or before that fold's origin. No map after the origin influences the quantities predicted for that fold. The **independent validation** is, by default, the check fold that ends at the newest map; the user may instead choose any pair (from, to) of maps where *from* has at least one earlier map. Maps after *from* are hidden from the CTMC calibration, the configuration choice and the random-forest training of that run. The projection uses the configuration chosen on all maps.
- **Rare classes:** a class with a mean of fewer than 20 cells in the calibration maps is excluded from rate estimation and held persistent.
- **Unexposed classes:** a class that first appears in the last calibration map is censored as absorbing.
- **Random-forest training pairs:** map pairs h years apart going back from the origin. The validated fixed parameters are n_estimators 100, max_depth 10, max_features fraction 1.0, min_samples_split 10, min_samples_leaf 5. TPE tuning with spatial cross-validation is optional.
- **Runtime:** CPython 3.13 with the reference scientific stack and **scikit-learn 1.9.1**. scikit-learn 1.9 draws bootstrap samples in proportion to sample weights, which matches the Core's inverse-inclusion weighting. With 1.8 the location skill is lower, while quantities are identical.

## 3. Built-in model check
- **Design:** rolling-origin hindcast on the user's history. Predictions are frozen and hashed before the target map is read.
- **Isolation of each check fold:** the CTMC calibration, its configuration choice and the random-forest training use only maps up to the fold's origin. Dynamic predictors enter the prediction with their **origin-year** values (training also uses start-of-interval values). The common domain mask (cells valid in all maps) and the class list are shared by all folds; if any map has missing cells, the report says how many cells this removes.
- **Null models:** no change (persistence), CTMC quantities with random location, CTMC quantities with distance-based location.
- **Criteria:**
  - K1: change AUC ≥ 0.70;
  - K2: Figure of Merit above CTMC + random location;
  - K3: quantity disagreement ≤ 1.5 × that of persistence;
  - K4: predicted change count within ±30% of observed.

- **Known limits of the location model:** the random-forest output is a *relative change suitability* (a ranking of cells), not a calibrated probability of change; the CTMC sets how many cells change. With unequal map gaps the random forest pools map pairs of different lengths without a duration term; the CTMC handles the actual gaps.

## 4. Uncertainty of quantities (envelope_v1)
- **Error measure:** for each class, z = (observed − expected) / g, where g is the expected turnover (gains plus losses) over the horizon, with g ≥ 1.
- **Bands:** the 50% and 90% bands are conformal quantiles of z from 30 hindcast folds on 6 river basins (GLC_FCS30D, 100 m, 6-year horizon). The resulting z intervals are [−0.30, 0.41] for 50% and [−1.05, 1.13] for 90%.
- **Validation:** leave-one-basin-out tests on 3 basins not used for development gave 84% coverage of the 90% band.
- **Limits:** for other horizons the bands are an extrapolation. The bands do not include input-map errors.

## 5. Validation summary (internal, 6 basins, 30 folds)
- **Location:** median FoM 0.078, about 5 times the random-location FoM (0.016). Better than random in 30/30 folds. Median change AUC 0.78.
- **Comparison on the same folds:** better than a CA-Markov/MOLUSCE-type reimplementation (logistic regression with a 5×5 neighbourhood filter) in 24/30 folds.
- **Quantities:** median quantity disagreement about 1% of the domain. CTMC and a discrete Markov chain give equivalent quotas when the horizon equals the calibration interval. CTMC is used because it handles any horizon and unequal intervals.
- **Candidates not adopted:** these did not pass the pre-registered criteria and are not part of the method:
  - tuned random-forest parameters;
  - extra shifted training pairs;
  - an ensemble of CTMC configurations;
  - a "built-up cannot disappear" rule as a fixed built-in rule. Since version 1.5 the same idea is a user option
    (*Classes that cannot change into other classes*, empty by default, section 1b); it is used for Toplica on physical grounds;
  - GHSL population and built-up predictors.
- **Re-check with nested configuration choice (version 1.1+, quantities only, same 30 folds):** the 90% class bands still contain the observed class area in 92% of 213 checks (50% band: 62%); median quantity disagreement 0.0098 (0.0101 before). The total number of changes, however, is over-predicted: median predicted/observed 1.47 (1.06 when the configuration was chosen on all folds), within ±30% in 8/30 folds (23/30 before), and the 90% band of total change covers 83% of folds (97% before). With few earlier folds the choice mostly falls on the annual step (25/30 folds), which carries year-to-year map noise into the rates. Projections choose the configuration on the full history and are not affected by this re-check; report change counts with their bands.
- **Minimum step (MDR-VER59, version 1.3):** pre-registered test on 21 new 30 × 30 km areas (105 folds, quantities only, nested choice) that were never used in development. Requiring s ≥ h/2 reduced the median change-count error from 0.44 to 0.28 (predicted/observed 1.44 → 1.27), was better in 81 of the 84 folds where the choice differed, raised K4 from 33 to 61 of 105 folds and the 90% total-change band coverage from 0.90 to 0.98, with unchanged quantity disagreement (0.0089) and 96% class-band coverage. All four pre-registered criteria were met, so the rule was adopted. Change counts are still over-predicted on average; report them with their bands. Toplica projections are unchanged (the full-history choice is s6_Wall under both rules).
- **Cross-platform reproducibility:** Windows/QGIS (portable runtime) and Linux runs are bit-identical (same quotas, metrics and maps; checked for versions 1.0, 1.8.1 and 1.9 with `tools/regression_check.py`).

## 6. Sensitivity analysis (optional)
- **Leave one predictor out:** the random forest is refitted without each predictor, with the same quotas.
- **Leave one calibration map out:** the CTMC is refitted without each calibration map, with the same suitability.
- **Outputs:**
  - an agreement map (share of variants that give the nominal class);
  - a change-frequency map;
  - the share of nominal changes reproduced by every variant;
  - Δ Brier (CV) per predictor.

## 7. Common accuracy measures (version 1.9.1)
For comparison with other studies the model check also reports, for the model and every null model, overall accuracy, Cohen's kappa,
Kappa Simulation (van Vliet et al. 2011), Figure of Merit with hits, misses, wrong hits and false alarms, producer's and user's accuracy of
change (Pontius et al. 2008), and quantity and allocation disagreement (Pontius & Millones 2011) (`accuracy_metrics.csv`). Overall accuracy and
kappa are dominated by unchanged cells: on Toplica (validation 2016→2022) the no-change model scores 98.1% / 0.954 against 96.4% / 0.915 for the
model, while Kappa Simulation (0.116 vs 0.000–0.035) and Figure of Merit (0.085 vs 0.000–0.044) separate the model from the null models.

## 8. Input maps used for the Toplica case study (outside the plugin)
- GLC_FCS30D annual maps 2000–2022 were aggregated from 30 m to 100 m by the modal rule and cleaned with two pre-registered rules (MDR-VER67):
  (1) one-year A–B–A flicker → A; (2) built-up (class 190) is irreversible. Built-up then grows monotonically (1,399 → 1,835 cells, 2000–2022).
- Temporal independence (VER68): cleaning every fold's maps only with maps up to its origin gave the same pass/fail for all 16 criteria,
  validation Figure of Merit 0.0855 vs 0.0852, and predictions identical whichever reference map they are compared with.
