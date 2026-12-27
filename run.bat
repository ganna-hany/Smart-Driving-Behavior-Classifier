@echo off
cd /d "%~dp0"
echo Installing requirements (first run only takes a while)...
python -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo.
    echo Could not install the requirements. Make sure Python is installed and added to PATH.
    pause
    exit /b 1
)
python GUI.py
if errorlevel 1 pause
