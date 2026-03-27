@echo off
title Vehicle Classification System
color 0A

echo ============================================================
echo   VEHICLE CLASSIFICATION SYSTEM - LAUNCHER
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

:: Install dependencies if needed
echo [1/3] Checking dependencies...
pip install -r requirements.txt -q --no-warn-script-location

echo [2/3] Checking for trained model...
if not exist "vehicle_model.pth" (
    echo.
    echo [WARNING] No trained model found!
    echo.
    set /p choice="Would you like to train the model now? (y/n): "
    if /i "%choice%"=="y" (
        echo.
        echo [3/3] Starting training... This may take several minutes.
        python train.py
    ) else (
        echo.
        echo Launching UI without a model. Please train first.
    )
) else (
    echo [OK] Model found: vehicle_model.pth
)

echo [3/3] Launching application...
echo.
python app.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application exited with error code %errorlevel%
    pause
)
