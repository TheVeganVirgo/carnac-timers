@echo off
if not exist "%~dp0env\Scripts\python.exe" (
  echo Run Install.bat first.
  pause
  exit /b 1
)
"%~dp0env\Scripts\python.exe" "%~dp0check_sound.py" %*
pause
