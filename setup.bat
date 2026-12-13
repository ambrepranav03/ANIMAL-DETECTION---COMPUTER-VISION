@echo off
setlocal
title Animal Detection AI - Setup
cd /d "%~dp0"
echo ============================================================
echo   Animal Detection AI - Setup
echo ============================================================

set "PYCMD="
py -3.11 --version >nul 2>nul && set "PYCMD=py -3.11" && goto :found
py -3.12 --version >nul 2>nul && set "PYCMD=py -3.12" && goto :found
py -3.10 --version >nul 2>nul && set "PYCMD=py -3.10" && goto :found
python --version >nul 2>nul && set "PYCMD=python" && goto :found
echo [ERROR] Python was not found.
echo Install Python 3.11 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
pause
exit /b 1

:found
echo [1/5] Using: %PYCMD%
%PYCMD% --version

if exist ".venv\Scripts\python.exe" (
  echo [2/5] Virtual environment already exists - reusing it.
) else (
  echo [2/5] Creating virtual environment in .venv ...
  %PYCMD% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Could not create the virtual environment.
    pause
    exit /b 1
  )
)

echo [3/5] Installing dependencies. This downloads about 1 GB and can take 5-15 minutes ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Dependency installation failed. Check your internet connection and read the messages above.
  pause
  exit /b 1
)

echo [4/5] Creating folders ...
for %%D in (data output\images output\videos output\reports models\weights) do if not exist "%%D" mkdir "%%D"

echo [5/5] Downloading the FALLBACK baseline model (not custom trained) ...
".venv\Scripts\python.exe" -c "from models.detector import ensure_fallback_weights; print('Fallback model ready:', ensure_fallback_weights())"
if errorlevel 1 echo [WARNING] Fallback model download failed. The app will retry on first start.

echo.
echo ============================================================
echo   Setup finished. Start the app by double-clicking run.bat
echo   To train your own model, read README.md - "Model training".
echo ============================================================
pause
