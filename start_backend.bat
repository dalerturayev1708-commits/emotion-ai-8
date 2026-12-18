@echo off
REM EMOTION AI 8 - one-click start. First run: creates .venv and installs the
REM Python packages (5-15 min, once). Then starts http://localhost:%EMOTION_PORT% and opens it.
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title EMOTION AI 8
if not defined EMOTION_PORT set "EMOTION_PORT=8000"
echo.
echo  ==============================
echo     EMOTION AI 8
echo  ==============================
echo.

REM --- already running? just open it --------------------------------------------
netstat -ano | findstr /R /C:"127.0.0.1:%EMOTION_PORT% .*LISTENING" /C:"0.0.0.0:%EMOTION_PORT% .*LISTENING" >nul
if not errorlevel 1 (
  echo  Sayt allaqachon ishlayapti: http://localhost:%EMOTION_PORT%
  if not defined EMOTION_NO_BROWSER start "" http://localhost:%EMOTION_PORT%
  timeout /t 5 >nul
  exit /b 0
)

set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto :packages

REM --- 1. find Python 3.10-3.13 (64-bit) ---------------------------------------
set "BASE="
set "CHECK=import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32 else 1)"
for %%V in (3.13 3.12 3.11 3.10) do (
  if not defined BASE (
    py -%%V -c "%CHECK%" >nul 2>nul && set "BASE=py -%%V"
  )
)
if not defined BASE (
  python -c "%CHECK%" >nul 2>nul && set "BASE=python"
)
if not defined BASE (
  echo  [XATO] Python 3.10 - 3.13 ^(64-bit^) topilmadi.
  echo  https://www.python.org/downloads/ dan o'rnating, o'rnatishda
  echo  "Add python.exe to PATH" belgisini qo'ying, keyin shu faylni qayta oching.
  goto :fail
)
echo  [1/3] Virtual muhit yaratilmoqda ^(%BASE%^)...
%BASE% -m venv .venv || goto :fail

:packages
if exist ".venv\.emotion_ready" goto :frontend
echo  [2/3] Python paketlari o'rnatilmoqda ^(bir marta, 5-15 daqiqa^)...
"%PY%" -m pip install --disable-pip-version-check --upgrade pip >nul
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt || goto :fail
echo ok> ".venv\.emotion_ready"

:frontend
if exist "frontend\dist\index.html" goto :run
echo  [3/3] Sayt fayllari yig'ilmoqda...
where npm >nul 2>nul || (
  echo  [XATO] frontend\dist topilmadi va Node.js o'rnatilmagan: https://nodejs.org
  goto :fail
)
pushd frontend
call npm install || (popd & goto :fail)
call npm run build || (popd & goto :fail)
popd

:run
echo.
echo  Model yuklanmoqda... Brauzer o'zi ochiladi: http://localhost:%EMOTION_PORT%
echo  To'xtatish uchun shu oynani yoping.
echo.
if not defined EMOTION_NO_BROWSER start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 180;$i++){try{$h=Invoke-RestMethod http://127.0.0.1:%EMOTION_PORT%/api/health -TimeoutSec 2; if($h.model_loaded -or $i -gt 60){Start-Process 'http://localhost:%EMOTION_PORT%'; break}}catch{}; Start-Sleep 1}"
cd backend
"..\%PY%" -m uvicorn main:app --host 127.0.0.1 --port %EMOTION_PORT%
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo  Ishga tushmadi. Yuqoridagi xabarni o'qing.
pause
exit /b 1
