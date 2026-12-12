@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\CineMood.lnk');" ^
  "$s.TargetPath='%~dp0CineMood.bat'; $s.WorkingDirectory='%~dp0'; $s.WindowStyle=7;" ^
  "if (Test-Path '%~dp0frontend\assets\cinemood.ico') { $s.IconLocation='%~dp0frontend\assets\cinemood.ico' };" ^
  "$s.Description='CineMood film ve dizi onerileri'; $s.Save()"
echo.
echo   Masaustune "CineMood" kisayolu eklendi. Artik ona cift tiklaman yeterli.
echo.
pause
