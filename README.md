# Predictor2026

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19696667.svg)](https://doi.org/10.5281/zenodo.19696667)

**Land-use and land-cover change prediction with a built-in model check** — a QGIS plugin (QGIS 3.28 – 4.x) and a standalone Windows program.

Predictor2026 projects land-use / land-cover (LULC) change from a series of historical maps and tells you how far the projection can be trusted:

- **How much changes:** a continuous-time Markov chain (any horizon, equal or unequal map intervals) whose exit rates depend on your predictors and on the land-cover pattern.
- **Where it changes:** a conditional random forest (one forest per origin class, your predictors plus the 3×3 neighbourhood).
- **Allocation:** a linear program that places the expected change on the most suitable cells, respecting transition rules and restriction areas.
- **Model check on your own history:** rolling-origin hindcast with frozen predictions, compared with three null models (no change, random location, distance). Reported: Figure of Merit and its components, change AUC, quantity and allocation disagreement, predicted/observed change, and — for comparison with other studies — overall accuracy, kappa and Kappa Simulation.
- **Uncertainty:** empirical 50 % and 90 % bands for every class area and for the total change.
- **Sensitivity analysis (optional):** leave one predictor or one calibration map out.

Version 2.0 is a complete rewrite of the earlier CA-Markov plugin (1.0.0 / 10.7).

## Download

| What | File (GitHub release v2.0) | Use |
|---|---|---|
| QGIS plugin | install from QGIS: *Plugins → Manage and Install Plugins → Predictor2026* | On Windows, tab *1 · Setup* installs the computation runtime once (≈98 MB). |
| QGIS plugin, offline | `Predictor2026_2.0_full_windows.zip` | *Plugins → Install from ZIP*; the runtime is included. |
| Standalone program (Windows) | `Predictor2026_2.0_windows.zip` | Unpack and start `Predictor2026.exe`; no QGIS, no installation. |
| Standalone program (Microsoft Store) | [apps.microsoft.com/detail/9NG2Q7QVRGC1](https://apps.microsoft.com/detail/9NG2Q7QVRGC1) | Same program, signed by Microsoft; installs and updates through the Store, without the SmartScreen warning. |
| Runtime only | `Predictor2026_runtime_win64_2.0.zip` | For *Setup → Install from downloaded file…* without internet in QGIS. |

**Standalone program:** unpack into a short folder (for example `C:\Predictor2026`); Windows limits path length. The program is not code-signed, so Windows SmartScreen may warn on first start: choose *More info → Run anyway* (or *Properties → Unblock* on the zip before unpacking). The [Microsoft Store version](https://apps.microsoft.com/detail/9NG2Q7QVRGC1) is signed by Microsoft and avoids this warning.

SHA-256 checksums: `SHA256SUMS.txt` in the release. Linux / macOS: create a Python 3.13 environment from `runtime/requirements-m14-sk191.txt` and select its python in *1 · Setup*.

## Documentation

- [User guide](USER_GUIDE.md) — workflow and how to read the results
- [Methodology](METHODOLOGY.md) — model, calibration rules, model check, uncertainty bands, validation summary

## Reproducibility

All computation runs outside QGIS in a validated Python 3.13.17 runtime with pinned packages (NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.9.1, rasterio 1.5.0 / GDAL 3.12.1). Windows and Linux runs are bit-identical; `tools/regression_check.py` (`tools/Proveri_reprodukciju.bat` on Windows) compares a run of the Toplica example with the validated reference. Every run writes `run_configuration.json` with the versions, constants and the SHA-256 of every input.

## Repository layout

- plugin source at the top level (identical to the QGIS repository package); computation core in `core/`
- `standalone/` — starter and window code of the standalone Windows program
- `dev/` — scripts that build the portable runtime and the release files

## Citation

See [CITATION.cff](CITATION.cff). Releases are archived on Zenodo: [10.5281/zenodo.19696667](https://doi.org/10.5281/zenodo.19696667) (all versions, resolves to the latest); version 2.0: [10.5281/zenodo.25750533](https://doi.org/10.5281/zenodo.25750533).

## Licence

MIT (see [LICENSE](LICENSE)). The Windows runtime and the standalone program include third-party components under their own licences (listed in the packages).

Contact: Nikola V. Djokic — nikolavdjokic995@gmail.com — issues: https://github.com/nikolavdjokic995-ctrl/Predictor2026/issues
