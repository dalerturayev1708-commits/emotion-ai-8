@echo off
REM Starts the EMOTION AI 8 backend on http://127.0.0.1:8000
cd /d "%~dp0backend"
"%~dp0.venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000
