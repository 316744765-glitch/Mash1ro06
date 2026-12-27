@echo off
setlocal
cd /d "%~dp0"
set "BLOODCELL_BACKEND=mock"
set "PY=.venv311\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] .venv not found. Create it with Python 3.11 and install requirements.txt ^(see README^).
  exit /b 1
)
"%PY%" -m streamlit run app.py %*
endlocal
