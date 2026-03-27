@echo off
title Training Vehicle Classifier
color 09

echo ============================================================
echo   VEHICLE CLASSIFIER - TRAINING
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found.
    pause
    exit /b 1
)

echo Installing / checking dependencies...
pip install -r requirements.txt -q --no-warn-script-location

echo.
echo Starting training...
echo (Training results will be saved in the "results" folder)
echo.

python train.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Training failed with error code %errorlevel%
) else (
    echo.
    echo [SUCCESS] Training complete!
    echo Model saved: vehicle_model.pth
    echo Results in: results\
)

echo.
pause
