@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python is missing. Get Python 3.12 from python.org, then run this again.
  pause
  exit /b 1
)
if not exist env py -3.12 -m venv env || goto bad
env\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt || goto bad
echo Downloading the speech model, about 480 MB...
env\Scripts\python.exe check_sound.py --setup || goto bad
echo Finished. Drag a video onto "Check sound.bat".
pause
exit /b 0
:bad
echo Something went wrong. Send a picture of this window to the Claude Code Agent.
pause
exit /b 1
