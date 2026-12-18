@echo off
REM Starts the dashboard dev server on http://localhost:5173 (backend must be running)
cd /d "%~dp0frontend"
npm run dev
