Predictor2026 2.0 - standalone program for Windows (no QGIS needed)

Start:   unpack the whole zip to a SHORT path you can write to, e.g. C:\Predictor2026 or Documents\Predictor2026 (Windows limits
         paths to 260 characters; deep folders make the unpacking fail with "Path too long"), then double-click Predictor2026.exe.
         Nothing is installed: no administrator rights, nothing in the registry or PATH. Settings are kept in
         %APPDATA%\Predictor2026. To remove the program, delete the folder.
Use:     the same six tabs as the QGIS plugin (Setup, Inputs, Model check, Projection, Sensitivity, Diagnostics); maps are chosen
         as files. Results are GeoTIFF maps with QGIS styles (.qml), CSV tables and HTML reports; open the maps in QGIS or any GIS.
         Guide: Predictor2026\USER_GUIDE.md   Method: Predictor2026\METHODOLOGY.md
Same results as the plugin: the computation is the same code in the same validated runtime (py313).
         Check: run Model check and Projection on the Toplica example and drag the results folder onto
         Predictor2026\tools\Proveri_reprodukciju.bat (status IDENTICAL).

Contents
  Predictor2026.exe          starter (opens the program with the bundled runtime, no console window)
  start.py                   opens the window
  Predictor2026\             program code (identical to the QGIS plugin 2.0)
  py313\                     validated runtime (Python 3.13.17 + pinned packages; the same files as the plugin's runtime\python313)
  gui\                       PyQt6 6.8.1 / Qt 6.8.2 for the window (not used by the computation)

Licences
  Predictor2026: MIT (LICENSE). Runtime components: py313\THIRD_PARTY_LICENSES.txt.
  Window toolkit: PyQt6 (GPL v3, Riverbank Computing) and Qt 6 (LGPL v3, The Qt Company), unmodified, see gui\LICENSES_GUI.txt.
  Because the window uses PyQt6, this standalone distribution as a whole is distributed under the GPL v3; the Predictor2026 source
  code itself remains MIT and is available at https://github.com/nikolavdjokic995-ctrl/Predictor2026

Source, issues, releases: https://github.com/nikolavdjokic995-ctrl/Predictor2026
