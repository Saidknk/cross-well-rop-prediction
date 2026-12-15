@echo off
rem ===========================================================================
rem  run_tests.bat - run the unit tests of the ROP prediction app (Windows)
rem
rem  Runs setup.bat first if the virtual environment .venv is missing, then
rem  runs the 93 unit tests in app\tests (all nine test_*.py files; their
rem  shared set-up is app\tests\helpers.py) with the Python of .venv and ends with
rem  a clear PASSED or FAILED line. The tests use a temporary history database;
rem  app\data\history.db is not changed.
rem
rem  Works when double-clicked or started from any folder: it always uses the
rem  folder that contains this file, never the current directory.
rem  Option /nopause: do not wait for a key at the end.
rem ===========================================================================
setlocal EnableExtensions
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
set "PAUSE_AT_END=1"
if /i "%~1"=="/nopause" set "PAUSE_AT_END="
set "RESULT=1"

if not exist "%VENV_PY%" (
    echo The virtual environment .venv is missing - running setup.bat first.
    call "%ROOT%setup.bat" /nopause
    if errorlevel 1 (
        echo.
        echo ===== FAILED: setup did not finish, the tests were not run =====
        goto :end
    )
)

cd /d "%ROOT%"
echo.
echo Running the unit tests. This takes about 3 minutes ...
echo.
"%VENV_PY%" -B -m unittest discover -s app/tests -p "test_*.py"
set "RESULT=%ERRORLEVEL%"
echo.
if "%RESULT%"=="0" (
    echo ===== PASSED: all unit tests passed =====
) else (
    echo ===== FAILED: one or more unit tests failed, see the messages above =====
)

:end
if defined PAUSE_AT_END pause
exit /b %RESULT%
