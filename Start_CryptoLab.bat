@echo off
title CryptoLab V4.1 Launcher
cd /d "%~dp0"

set "PYTHON=%~dp0venv\Scripts\python.exe"

echo =====================================
echo       CRYPTOLAB V4.1 STARTING
echo =====================================

if not exist "%PYTHON%" (
    echo ERROR: Python environment not found!
    pause
    exit /b 1
)

echo [1/4] Collecting ETH prices...
"%PYTHON%" services\price_collector.py
if errorlevel 1 goto error

echo [2/4] Generating AI predictions...
"%PYTHON%" training\ai_predictor.py
if errorlevel 1 goto error

echo [3/4] Starting FastAPI...
start "CryptoLab Backend" cmd /k ""%PYTHON%" -m uvicorn app:app --host 0.0.0.0 --port 8000"

timeout /t 3 /nobreak >nul

echo [4/4] Starting Streamlit...
start "CryptoLab Dashboard" cmd /k ""%PYTHON%" -m streamlit run dashboard\dashboard.py --server.port 8501"

timeout /t 5 /nobreak >nul

start http://localhost:8501

echo CRYPTOLAB STARTED!
exit /b 0

:error
echo ERROR: Startup failed. Check the messages above.
pause
exit /b 1
