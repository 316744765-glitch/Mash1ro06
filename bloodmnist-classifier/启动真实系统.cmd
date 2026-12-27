@echo off
setlocal
call "%~dp0start_real.bat" %*
exit /b %errorlevel%
