@echo off
cd /d "%~dp0"
set "PYV="
for %%v in (3.12 3.13 3.14) do if not defined PYV py -%%v -c "" >nul 2>nul && set "PYV=%%v"
if exist env goto packages
if not defined PYV (
  echo Python 3.12, 3.13 or 3.14 is missing. Get it from python.org, then run this again.
  goto bad
)
py -%PYV% -m venv env || goto bad
:packages
env\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt || goto bad
echo Downloading the speech model, about 480 MB...
env\Scripts\python.exe check_sound.py --setup || goto bad
echo Finished. Drag a video onto "Check sound.bat".
if not "%~1"=="/quiet" pause
exit /b 0
:bad
echo The install did not finish. Nothing outside this folder was changed.
if not "%~1"=="/quiet" pause
exit /b 1
