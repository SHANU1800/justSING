@echo off
REM =========================================================
REM  Singer Shanu - Launch App
REM =========================================================

cd /d "%~dp0"

echo.
echo  =================================================
echo    Singer Shanu  Vocal Coach
echo  =================================================
echo.

if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment not found.
    echo         Please run setup.bat first, then try again.
    echo.
    pause
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] app.py not found in current directory.
    echo         Make sure you run this from the Singer Shanu folder.
    echo.
    pause
    exit /b 1
)

echo [*] Launching app  --  http://localhost:8501
echo [*] Press Ctrl+C in this window to stop the server.
echo.

".venv\Scripts\streamlit.exe" run "%~dp0app.py"

echo.
if errorlevel 1 (
    echo [ERROR] Streamlit exited with an error. See above for details.
) else (
    echo  Server stopped.
)

echo.
pause

