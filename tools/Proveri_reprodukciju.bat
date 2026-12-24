@echo off
rem Predictor2026: provera da runtime daje iste rezultate kao validirana referenca.
rem Upotreba: prevuci folder sa rezultatima (u kome su model_check i projection) na ovaj fajl.
set "PY=%~dp0..\runtime\python313\python.exe"
if not exist "%PY%" set "PY=%~dp0..\..\py313\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Predictor2026\runtime\py31317-sk191-2.0\python313\python.exe"
if not exist "%PY%" (echo Runtime not found. Install it in Predictor2026, tab 1 Setup. & pause & exit /b 1)
"%PY%" "%~dp0regression_check.py" "%~1"
pause
