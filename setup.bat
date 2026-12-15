@echo off
rem ===========================================================================
rem  setup.bat - one-time setup of the ROP prediction app (Windows)
rem
rem  1. Checks that Python is installed and shows its version (3.13 expected).
rem  2. Creates the virtual environment .venv in this folder, if it is missing.
rem  3. Installs the exact library versions of requirements.txt into .venv.
rem
rem  Double-click it, or run it from any folder: it always works in the folder
rem  that contains this file, never in the current directory.
rem  Running it again is safe: an existing .venv is reused, not replaced.
rem  Option /nopause: do not wait for a key at the end (used by run_app.bat
rem  and run_tests.bat).
rem ===========================================================================
setlocal EnableExtensions
set "ROOT=%~dp0"
set "VENV_DIR=%ROOT%.venv"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
set "PAUSE_AT_END=1"
if /i "%~1"=="/nopause" set "PAUSE_AT_END="

echo.
echo === ROP prediction app - setup ===
echo Project folder: %ROOT%
echo.

rem --- 1. Find Python: the Windows launcher with 3.13 first, then "python" ---
set "PY_EXE="
set "PY_ARGS="
py -3.13 --version >nul 2>&1
if not errorlevel 1 (
    set "PY_EXE=py"
    set "PY_ARGS=-3.13"
    goto :found_python
)
python --version >nul 2>&1
if not errorlevel 1 (
    set "PY_EXE=python"
    goto :found_python
)
py -3 --version >nul 2>&1
if not errorlevel 1 (
    set "PY_EXE=py"
    set "PY_ARGS=-3"
    goto :found_python
)
echo ERROR: Python was not found on this computer.
echo Install Python 3.13 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during the installation.
echo Then run setup.bat again.
goto :fail

:found_python
set "PY_VER=unknown"
for /f "tokens=2" %%v in ('%PY_EXE% %PY_ARGS% --version 2^>^&1') do set "PY_VER=%%v"
echo Python found: %PY_EXE% %PY_ARGS%   version %PY_VER%
if not "%PY_VER:~0,5%"=="3.13." (
    echo WARNING: this project was built and tested with Python 3.13.
    echo          With version %PY_VER% the exact library versions may not install.
)

rem --- 2. Create the virtual environment, unless it already exists ---
rem (paths are quoted inside the ( ) blocks, so a folder name with brackets is safe)
if exist "%VENV_PY%" (
    echo Virtual environment found: "%VENV_DIR%" - it is reused.
) else (
    echo Creating the virtual environment "%VENV_DIR%" ...
    %PY_EXE% %PY_ARGS% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: the virtual environment could not be created.
        goto :fail
    )
)

rem --- 3. Install the libraries of requirements.txt into .venv ---
echo.
echo Installing the libraries of requirements.txt into .venv.
echo The first time this needs the internet and takes a few minutes.
"%VENV_PY%" -m pip install --disable-pip-version-check -r "%ROOT%requirements.txt"
if errorlevel 1 (
    echo ERROR: installing the libraries failed. Check the internet connection
    echo        and the messages above, then run setup.bat again.
    goto :fail
)

echo.
echo Setup finished. Start the app with run_app.bat; run the tests with run_tests.bat.
if defined PAUSE_AT_END pause
exit /b 0

:fail
echo.
echo Setup did NOT finish.
if defined PAUSE_AT_END pause
exit /b 1
