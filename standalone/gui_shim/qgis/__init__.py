"""Predictor2026 standalone program: minimal stand-in for the 'qgis' package.

The interface code of the QGIS plugin imports Qt through qgis.PyQt. In the standalone program these modules simply re-export PyQt6;
qgis.core is empty, so every QGIS-only feature (layer list, map canvas) is switched off. No QGIS code is included."""
