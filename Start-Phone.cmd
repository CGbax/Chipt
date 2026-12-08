@echo off
setlocal
cd /d "%~dp0" || goto failed
set "STUDIO_PY=.venv\Scripts\python.exe"
set "STUDIO_PYW=.venv\Scripts\pythonw.exe"
set "STUDIO_CHECK=import sys, tkinter; sys.exit(sys.version_info < (3, 11))"
if not exist "%STUDIO_PYW%" goto setup
"%STUDIO_PY%" -c "%STUDIO_CHECK%" >nul 2>&1
if not errorlevel 1 goto dependencies

:setup
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -c "%STUDIO_CHECK%" >nul 2>&1
    if not errorlevel 1 (
        py -3 -m venv .venv
        if not errorlevel 1 goto dependencies
    )
)
python -c "%STUDIO_CHECK%" >nul 2>&1
if errorlevel 1 goto failed
python -m venv .venv
if errorlevel 1 goto failed

:dependencies
if not exist "%STUDIO_PYW%" goto failed
"%STUDIO_PY%" -c "import tkinter, chess, qrcode" >nul 2>&1
if errorlevel 1 (
    "%STUDIO_PY%" -m pip --disable-pip-version-check install --no-cache-dir -r requirements.txt
    if errorlevel 1 goto failed
    "%STUDIO_PY%" -c "import tkinter, chess, qrcode"
    if errorlevel 1 goto failed
)
start "" "%STUDIO_PYW%" "%~dp0main.py" --phone-only
if errorlevel 1 goto failed
exit /b 0

:failed
echo Setup failed. Install Python 3.11 or newer with Tcl/Tk and run Start-Phone.cmd again.
pause
exit /b 1
