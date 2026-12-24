"""Predictor2026 diagnostic tools (VER45).

Separate package next to prediktor_core: it uses the Core but does not change
its numerical code or its source identity. Everything here only checks and
reports; it never edits inputs, quotas, classes or the methodology.

Modules:
  series   - screening diagnostics of a historical LULC series
  features - predictors derived from a single LULC map (no external data)
  leakage  - temporal information-leakage check of a v2 project document
  hindcast - frozen historical hindcast with null models and multi-scale metrics
  cli      - command line report for a v2 project
"""
__version__ = "0.5.0"
DIAGNOSTICS_PROTOCOL = "m13-diagnostics-ver49-v1"
