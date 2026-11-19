@echo off
REM Runs the NovaMotion test suite and the exercise config check (no MySQL or camera needed).
cd /d "%~dp0"
if exist venv\Scripts\python.exe (set PY=venv\Scripts\python.exe) else (set PY=python)
%PY% -m unittest discover -s tests -t .
if errorlevel 1 goto end
%PY% -m exercises.validate
:end
pause
