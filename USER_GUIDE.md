# Predictor2026 — User guide (version 2.0)

Predictor2026 projects land-use / land-cover (LULC) change from a series of historical maps and tells you how much the projection can be trusted.

## 1. What you need
- **QGIS 3.28 or newer, including QGIS 4.x** (Qt5 and Qt6 builds).
- **Historical LULC maps**: at least 3 maps. They **do not need equal time gaps** (e.g. 1990, 2000, 2006, 2012, 2018 is fine); an annual series such as GLC_FCS30D 2000–2022 gives the most thorough model check. All maps need integer class codes, the same grid (CRS, extent, square pixels) and NoData outside your study area.
- **Predictors**: rasters on the same grid (e.g. elevation, slope, distance to rivers or roads). Use only predictors whose values were known at the start of each calibration interval: a road map from today, for example, contains roads built because of the changes you want to explain. Static or dynamic (one raster per year).
- **Target years**: the years to project.
- **Computation runtime (Windows).** All computation runs in a portable, validated Python 3.13.17 (the official python.org build) with fixed package versions (NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.9.1, rasterio 1.5.0 with its own GDAL and PROJ, …). It needs no administrator rights, writes nothing to the registry or PATH, ignores any other Python (including the one of QGIS), works offline and runs without console windows. Two ways to get it:
  - **Plugin from the QGIS plugin repository** (Plugins → Manage and Install Plugins): the repository does not allow binaries, so the runtime is installed once from *1 · Setup* → **Download runtime (≈98 MB)**, or download `Predictor2026_runtime_win64_2.0.zip` from the GitHub release yourself and use **Install from downloaded file…**. The file is checked against its SHA-256 and installed for your user only in `%LOCALAPPDATA%\Predictor2026\runtime`, so it is kept when the plugin is updated.
  - **Full offline package** (`Predictor2026_2.0_full_windows.zip` from GitHub or Zenodo, installed with *Install from ZIP*): the runtime is already inside the plugin folder.
  Either way *1 · Setup* then shows **✔ Built-in runtime ready**.
  - Check that a computer reproduces the validated results: run Model check and Projection on `Toplica_FINAL/project.json`, then drag the results folder onto `tools\Proveri_reprodukciju.bat` (status **IDENTICAL**).
  - Linux and macOS: create a Python 3.13 environment from `runtime/requirements-m14-sk191.txt` (e.g. `python3.13 -m venv p2026 && p2026/bin/pip install -r runtime/requirements-m14-sk191.txt`) and select its python in *1 · Setup*.

## 2. Workflow in QGIS (Plugins → Predictor2026)
**1 · Setup**
- On Windows the portable runtime is used automatically once it is installed (see section 1). Choose the output folder and the options. All settings are kept when QGIS is closed.
- *Quantities*: **CTMC with predictors** (default) lets your continuous predictors and the land-cover pattern change how much each class changes; **Baseline CTMC** uses one historical rate per transition.

**2 · Inputs**
- Click **New project…** (enter a name and choose where to save the project file, ideally near your rasters) or **Open…** an existing project. Then fill in:
  - In every section, click **Add row**, then choose the raster in the row: pick a raster layer already loaded in QGIS from the drop-down list, or click **Browse…** to choose a file. *Add several files…* adds many rasters at once. The year or ID is filled in from the layer or file name when possible and can be edited.
  - **A** – historical LULC maps (year + map). Maps may have unequal time gaps. The text below the table shows how the maps are used: all maps calibrate the projection; in the model check the **newest map is the independent validation** (predicted only from earlier maps); the projection starts from the newest map;
  - **Validation period** (below table A): *Suggested* predicts the newest map over the standard check horizon (6 years for annual or 6-year maps; with unequal gaps, the last gap). With *Choose* you set **from** (the last map used for calibration) and **to** (the map to predict), e.g. a longer period such as 2010 → 2022. Choose the period before you look at the results. The choice is saved next to the project as `<project>.m14.json`;
  - **B** – static predictors (ID, kind, raster);
  - **C** – dynamic predictors: *observed* rasters for past years and optional *projection* rasters for target years (e.g. population projections), with the year each projection became available. Use the same ID for all years of one predictor;
  - **D** – target years;
  - **E** – optional constraints: *Classes that cannot change into other classes* (e.g. built-up land, decided on physical grounds) applies to the whole area and to both the amount and the location of change; other restriction areas and transition rules can be added in JSON (rules limited to a restriction raster affect only the location).
- Click **Save**, then **Check inputs**. A green tick confirms that maps and predictors are consistent and shows how many check folds your history allows.

**3 · Model check**
- Runs the model as if standing in earlier years and compares its predictions with maps you already have, with predictions frozen before the later map is read.
- It reports:
  - whether **location** is better than chance (Figure of Merit compared with the same quantities placed at random);
  - how far **quantities** can be off;
  - how often the **uncertainty band** contained the real class area.
- `validation_metrics.csv` holds every check metric per fold (ready for tables); `run_configuration.json` and `execution_log.txt` record the run.
- `accuracy_metrics.csv` (1.9.1) gives, for the model and each null model in every fold, the measures most often reported in other land-change studies, so your results can be compared with published ones: overall accuracy, Kappa, Kappa Simulation (van Vliet et al. 2011), Figure of Merit with its components (hits, misses, wrong hits, false alarms), producer's and user's accuracy of change (Pontius et al. 2008), and quantity and allocation disagreement (Pontius & Millones 2011). The validation fold is also shown in the HTML report. Note that overall accuracy and Kappa are dominated by unchanged cells: the no-change model usually scores highest on them.
- Typical run time: 5–20 minutes.

**4 · Projection**
- For each target year you get:
  - `M14_projection_YYYY.tif`: the most likely arrangement of the expected change (styled automatically);
  - `M14_change_suitability_YYYY.tif`: relative change suitability – where change is most likely according to the random forest. It is a ranking, not a calibrated probability;
  - `M14_quantities_YYYY.csv`: expected area of every class with **50% and 90% uncertainty bands**;
  - `M14_project_report.html`: charts, tables, warnings; at its end versions, predictors, class areas, transitions, map previews and the CTMC ranking;
  - `class_area_summary.csv`: every class in the origin year and each target year, in cells, km² and %, with the change and the 50% and 90% bands;
  - `transition_matrix_YYYY.csv`: the map's transition matrix origin year → target year (cells; rows = from, columns = to);
  - `change_from_to_YYYY.tif`: every changed cell coded as from×1000+to (e.g. 62010 = class 62 → class 10), 0 = no change; styled with a legend;
  - `quantity_coefficients.csv`: standardised coefficients β of the predictors in the quantities (CTMC with predictors), per class;
  - `run_configuration.json`: everything needed to repeat the run (project, settings, plugin and core versions, SHA-256 of every input);
  - `execution_log.txt`: all messages of the step.
- Click **Add maps to QGIS** to load the maps.

**Running a step.** Model check, Projection and Sensitivity show a moving progress bar and the latest stage while they run. **Stop** ends the step at once (no process is left running); the results in that folder are then incomplete, so run the step again. Results of an earlier run in the same folder are replaced when the step is started again. A running step is also stopped when QGIS is closed.

**5 · Sensitivity (optional)**
- Repeats the projection leaving out one predictor or one calibration map at a time.
- `M14_agreement_YYYY.tif` shows where the projected change is robust. The table shows which predictors matter: Δ Brier > 0 means the predictor helps.
- `feature_importance.csv` ranks the predictors by Δ Brier (importance for the location of change). Correlated predictors share importance; it is importance for prediction, not proof of cause. For the effect of predictors on the quantities see `quantity_coefficients.csv` of the projection.

## 3. How to read the results
- **The map is one plausible outcome, the bands are the honest range.** Exact class areas cannot be predicted reliably, because rates of change shift over time. In independent tests on basins not used for development, the 90% band contained the observed class area in 84% of cases.
- **Location** is the strong part of the model. Changes are placed about 4–5 times better than at random.
- **Warnings** in the report:
  - *horizon extrapolation*: the bands are calibrated for 6-year horizons, so for longer horizons they are wider in reality;
  - *small turnover*: for classes that barely change the band may be too narrow;
  - *rare classes*: classes with fewer than 20 cells are kept unchanged.

## 4. Class names and colours
GLC_FCS30D codes get names and colours automatically. For other legends, place `class_legend.csv` next to `project.json`:
```
code,name,r,g,b
1,Forest,0,120,0
2,Cropland,240,220,80
```

## 5. Troubleshooting
- *"pixels are not square"*: rasters with a numerically off pixel size (e.g. 99.99999999999993 m) can be fixed without resampling:
  ```
  python -m prediktor_m14.gridfix IN1.tif IN2.tif … OUT_FOLDER
  ```
  Run it with the runtime Python, from the plugin's `core` folder.
- **Paths**: quotes around pasted paths are removed automatically.
- **6 · Diagnostics**: *Check runtime* confirms that the built-in runtime and every scientific package are the validated versions. *Copy diagnostics* copies the versions and all messages of the last step to the clipboard, for an error report.

## 6. Method in one paragraph
Quantities of change come from a continuous-time Markov chain (CTMC). Its calibration window and step are chosen by rolling-origin tests on your own history, with rules for rare and newly appearing classes and an automatic fallback. Locations come from a conditional random forest (one forest per origin class), trained on your predictors plus the 3×3 neighbourhood composition. A linear program allocates the expected quantities to the most suitable cells, respecting your transition rules and restriction areas. Uncertainty bands for quantities are empirical: they are derived from errors in independent hindcasts, scaled by each class's expected turnover. See `METHODOLOGY.md` for details.
