@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined ROBODK_HOME set "ROBODK_HOME=C:\RoboDK"
set "PYTHONPATH=%ROBODK_HOME%\Python;%PYTHONPATH%"
"%ROBODK_HOME%\Python-Embedded\python.exe" -B -m palletizer --mode simulation --station desktop %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
popd
exit /b %RESULT%
