Predictor2026 portable runtime (Windows x64)

The runtime is the official python.org embeddable CPython 3.13.17 (SHA-256 of the package checked against the value published by python.org)
with the validated scientific packages listed in requirements-m14-sk191.txt, installed from PyPI for win_amd64 / cp313.
python313._pth limits the search path to the runtime folder: the Windows registry, PYTHONHOME, PYTHONPATH, QGIS's Python and any other
Python are ignored. No administrator rights; nothing is written to the registry or PATH.

Where it is looked for (first found wins):
  1. runtime/python313 inside the plugin folder (full offline package);
  2. %LOCALAPPDATA%/Predictor2026/runtime/py31317-sk191-2.0/python313 (installed from tab 1 Setup: Download runtime, or Install from
     downloaded file with Predictor2026_runtime_win64_2.0.zip from the GitHub release). The zip must match the SHA-256 in runtime_manager.py.

Check it: tab 6 Diagnostics -> Check runtime (runs provera_runtime_m14.py). File hashes: python313/PORTABLE_RUNTIME_SHA256.txt.
Linux/macOS: create a Python 3.13 environment from requirements-m14-sk191.txt and select its python in tab 1 Setup.
