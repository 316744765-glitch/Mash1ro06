@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "BLOODCELL_BACKEND=real"
set "BLOODCELL_ENGINE="
set "BLOODCELL_WORKDIR="
set "BLOODCELL_RUNS_DIR="
set "BLOODCELL_DATA="
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "OMP_NUM_THREADS=3"
set "WEBPY=python"
if exist ".venv311\Scripts\python.exe" (
    set "WEBPY=%~dp0.venv311\Scripts\python.exe"
    goto single
)
if exist ".venv\Scripts\python.exe" (
    set "WEBPY=%~dp0.venv\Scripts\python.exe"
    goto single
)
:single
echo [REAL] Single Python environment
"%WEBPY%" -c "import streamlit,altair,pandas,matplotlib,torch,torchvision,sklearn,psutil,numpy,PIL"
if errorlevel 1 goto failed
"%WEBPY%" -m streamlit run app.py --server.address 127.0.0.1 --server.fileWatcherType none %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo [ERROR] Check the log above. For a new Windows PC, use Python 3.11 and run:
echo py -3.11 -m venv .venv311
echo .venv311\Scripts\python.exe -m pip install -r requirements.txt
pause
exit /b 1
