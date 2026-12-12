@echo off
chcp 65001 >nul
title CineMood
cd /d "%~dp0"
echo.
echo   CineMood baslatiliyor... Tarayici hazir olunca kendiliginden acilacak.
echo   Kapatmak icin bu pencereyi kapat.
echo.
where python >nul 2>nul
if %errorlevel%==0 (
  python run.py --open
) else (
  py run.py --open
)
if errorlevel 1 (
  echo.
  echo   Bir hata olustu. Yukaridaki mesaji Claude a gonderebilirsin.
  pause
)
