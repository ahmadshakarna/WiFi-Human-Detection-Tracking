@echo off
setlocal
cd /d "%~dp0"
title Build WiFiSense AI for Windows

echo ==========================================
echo        WiFiSense AI - Windows Builder
echo ==========================================
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo Python 3 is required only on the developer PC to BUILD the EXE.
  echo The finished EXE does not require Python on the target PC.
  pause
  exit /b 1
)

echo [1/3] Installing application dependencies...
py -m pip install --upgrade pip
if errorlevel 1 goto failed
py -m pip install -r requirements-windows.txt
if errorlevel 1 goto failed

echo.
echo [2/3] Installing PyInstaller...
py -m pip install pyinstaller
if errorlevel 1 goto failed

echo.
echo [3/3] Building standalone executable...
py -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name WiFiSenseAI ^
  --add-data "static;static" ^
  --collect-all numpy ^
  --exclude-module torch ^
  launcher.py
if errorlevel 1 goto failed

echo.
echo BUILD COMPLETE.
echo Your application is here:
echo %CD%\dist\WiFiSenseAI.exe
echo.
echo Copy WiFiSenseAI.exe to another Windows PC and run it.
echo Make sure the ESP32 devices and PC are on the same LAN.
pause
exit /b 0

:failed
echo.
echo BUILD FAILED. Copy the error above and send it for fixing.
pause
exit /b 1
