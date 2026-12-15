@echo off
setlocal DisableDelayedExpansion
set "PYTHON_CMD="
set "PYTHON_OPTS="
set "INSTALLED="
where py.exe >nul 2>&1
if errorlevel 1 goto python_path
py -3 -I -c "import sys, venv; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 goto python_path
set "PYTHON_CMD=py"
set "PYTHON_OPTS=-3"
goto ffmpeg

:python_path
for /f "delims=" %%P in ('where python.exe 2^>nul ^| findstr /i /v "WindowsApps"') do (
    "%%P" -I -c "import sys, venv; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_CMD=%%P"
        goto ffmpeg
    )
)

call :install Python.Python.3.13
if errorlevel 1 goto failed

:ffmpeg
where ffmpeg.exe >nul 2>&1
if errorlevel 1 goto need_ffmpeg
where ffprobe.exe >nul 2>&1
if not errorlevel 1 goto run
:need_ffmpeg
call :install Gyan.FFmpeg
if errorlevel 1 goto failed

:run
if defined INSTALLED goto reopen
"%PYTHON_CMD%" %PYTHON_OPTS% -I -B "%~dp0launch.py" %*
if errorlevel 1 goto failed
if "%~1"=="" pause
exit /b 0

:install
where winget.exe >nul 2>&1
if errorlevel 1 (
    echo Install %1 manually. See README.md for the download links.
    exit /b 1
)
choice /M "Install %1 with Windows Package Manager"
if errorlevel 2 exit /b 1
winget install --exact --source winget --id %1
if errorlevel 1 exit /b 1
set "INSTALLED=1"
exit /b 0

:reopen
echo Setup finished. Double-click this file again to start.
pause
exit /b 0

:failed
echo Video Edge Out stopped. Check the message above and README.md.
if "%~1"=="" pause
exit /b 1
