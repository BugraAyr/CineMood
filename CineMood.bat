@echo off
chcp 65001 >nul
title CineMood
cd /d "%~dp0"
echo.
echo   CineMood baslatiliyor... Tarayici hazir olunca kendiliginden acilacak.
echo   Kapatmak icin bu pencereyi kapat.
echo.
"%~dp0venv\Scripts\python.exe" --version >nul 2>nul
if %errorlevel%==0 (
  "%~dp0venv\Scripts\python.exe" run.py --open
) else (
  where python >nul 2>nul
  if %errorlevel%==0 (
    python run.py --open
  ) else (
    py run.py --open
  )
)
if errorlevel 1 (
  echo.
  echo   Bir hata olustu. Yukaridaki hata mesajini kontrol edin.
  pause
)
