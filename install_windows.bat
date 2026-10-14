@echo off
setlocal EnableExtensions
cd /d %~dp0

echo ========================================
echo AIClipAgent - Windows installer
echo ========================================
where py >nul 2>nul
if errorlevel 1 (echo ERROR: Python Launcher not found. Install Python 3.11 x64 and retry. & pause & exit /b 1)
py -3.11 --version >nul 2>nul
if errorlevel 1 (echo ERROR: Python 3.11 is required/recommended. Install Python 3.11 x64 and retry. & pause & exit /b 1)
if not exist .venv py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
where ffmpeg >nul 2>nul
if errorlevel 1 echo WARNING: FFmpeg is missing from PATH. Install FFmpeg and reopen PowerShell.
where ffprobe >nul 2>nul
if errorlevel 1 echo WARNING: FFprobe is missing from PATH.
where ollama >nul 2>nul
if errorlevel 1 echo WARNING: Ollama is missing. Install Ollama first.
if not exist .env copy .env.example .env >nul
if not exist outputs mkdir outputs
if not exist downloads mkdir downloads
if not exist work mkdir work

echo.
echo Running local core tests...
python tests\test_core.py
if errorlevel 1 (echo ERROR: Core tests failed. See output above. & pause & exit /b 1)

echo.
echo Installation and tests completed successfully.
echo.
echo If Ollama is installed, run these once:
echo   ollama pull qwen3:4b
echo   ollama pull qwen3-vl:4b
echo.
echo Then double-click run.bat and open http://127.0.0.1:8000
pause
