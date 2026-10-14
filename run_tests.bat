@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
set PYTHONPATH=.
python tests\test_core.py
if errorlevel 1 (echo TESTS FAILED & pause & exit /b 1)
echo ALL TESTS PASSED
pause
