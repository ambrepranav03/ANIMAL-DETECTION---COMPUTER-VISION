@echo off
setlocal
title Animal Detection AI
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] The virtual environment was not found. Run setup.bat first.
  pause
  exit /b 1
)
echo Starting Animal Detection AI ... your browser will open at http://localhost:8501
echo Close this window (or press Ctrl+C) to stop the app.
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 (
  echo.
  echo [ERROR] The app stopped with an error. Read the messages above.
  echo Common fixes: run setup.bat again; make sure port 8501 is free.
  pause
)
