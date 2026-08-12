@echo off
title GAN-Based Water Disease Early Warning System – Coimbatore

:: ─────────────────────────────────────────────
::  Change to the project directory
:: ─────────────────────────────────────────────
cd /d "%~dp0"

echo.
echo =====================================================
echo  GAN-Based Early Warning System for Water Diseases
echo  Coimbatore District, Tamil Nadu
echo =====================================================
echo.

:: ─────────────────────────────────────────────
::  Step 1 – Create virtual environment if missing
:: ─────────────────────────────────────────────
IF NOT EXIST "venv\Scripts\activate.bat" (
    echo [SETUP] Creating Python virtual environment...
    python -m venv venv
    IF ERRORLEVEL 1 (
        echo [ERROR] Failed to create venv. Make sure Python 3.8+ is installed.
        pause
        exit /b 1
    )
    echo [SETUP] Virtual environment created.
) ELSE (
    echo [INFO]  Virtual environment already exists, skipping creation.
)

:: ─────────────────────────────────────────────
::  Step 2 – Activate venv and install requirements
:: ─────────────────────────────────────────────
echo.
echo [SETUP] Activating virtual environment...
call venv\Scripts\activate.bat

echo [SETUP] Installing / verifying dependencies...
pip install -r requirements.txt --quiet
IF ERRORLEVEL 1 (
    echo [ERROR] pip install failed. Check your internet connection and requirements.txt.
    pause
    exit /b 1
)
echo [SETUP] Dependencies ready.

:: ─────────────────────────────────────────────
::  Step 3 – Launch FastAPI backend in new window
::  IMPORTANT: must cd to project root so that
::  `backend.*` and `utils.*` imports work correctly
:: ─────────────────────────────────────────────
echo.
echo [START] Launching FastAPI backend on http://localhost:8000 ...
start "FastAPI Backend" cmd /k "cd /d "%~dp0" && call venv\Scripts\activate.bat && uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000"

:: Wait for backend to initialise before starting dashboard
timeout /t 5 /nobreak > nul

:: ─────────────────────────────────────────────
::  Step 4 – Launch Streamlit dashboard in new window
:: ─────────────────────────────────────────────
echo [START] Launching Streamlit dashboard on http://localhost:8501 ...
start "Streamlit Dashboard" cmd /k "cd /d "%~dp0" && call venv\Scripts\activate.bat && streamlit run frontend/streamlit_app.py"

:: ─────────────────────────────────────────────
::  Done
:: ─────────────────────────────────────────────
echo.
echo =====================================================
echo  Both services starting in separate windows.
echo.
echo  FastAPI backend : http://localhost:8000
echo  API docs        : http://localhost:8000/docs
echo  Dashboard       : http://localhost:8501
echo =====================================================
echo.
echo  Press any key to open the dashboard in your browser...
pause > nul

start http://localhost:8501
