@echo off
REM =========================================================
REM  Singer Shanu - One-click Windows setup
REM  Requires: Python 3.12  (py launcher)
REM            ffmpeg on PATH  (choco install ffmpeg)
REM =========================================================

cd /d "%~dp0"

echo.
echo  =========================================================
echo    Singer Shanu  Vocal Coach  --  Setup
echo  =========================================================
echo.

REM Check Python 3.12
py -3.12 --version
if errorlevel 1 (
    echo [ERROR] Python 3.12 not found. Install from https://python.org
    pause
    exit /b 1
)

REM Create virtual environment
if not exist ".venv" (
    echo [1/3] Creating virtual environment with Python 3.12...
    py -3.12 -m venv .venv
) else (
    echo [1/3] Virtual environment already exists.
)

REM Upgrade pip
echo [2/3] Upgrading pip, setuptools, wheel...
".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel

REM PyTorch CPU  (swap the two lines below for CUDA 12.1 GPU build)
echo [3/3] Installing PyTorch CPU and all dependencies...
".venv\Scripts\pip.exe" install torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu
REM .venv\Scripts\pip.exe install torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121

".venv\Scripts\pip.exe" install -r requirements.txt

echo.
echo  =========================================================
echo   Setup complete!  Double-click run.bat to launch the app.
echo  =========================================================
echo.
pause

