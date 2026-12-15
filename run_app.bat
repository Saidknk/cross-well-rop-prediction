@echo off
rem ===========================================================================
rem  run_app.bat - start the ROP prediction app (Windows)
rem
rem  Runs setup.bat first if the virtual environment .venv is missing, then
rem  starts the app with the Python of .venv. The browser opens the app at
rem  http://localhost:8501. To stop the app, close this window or press Ctrl+C.
rem
rem  Works when double-clicked or started from any folder: it always uses the
rem  folder that contains this file, never the current directory.
rem ===========================================================================
setlocal EnableExtensions
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo The virtual environment .venv is missing - running setup.bat first.
    call "%ROOT%setup.bat" /nopause
    if errorlevel 1 goto :fail
)

rem The app is started from the project folder, as described in README.md.
cd /d "%ROOT%"
echo.
echo Starting the app. The browser will open http://localhost:8501
echo To stop the app, close this window or press Ctrl+C.
echo.
rem --server.headless false       : open the browser (the app config sets headless = true)
rem --server.showEmailPrompt false : no first-run e-mail question from Streamlit
"%VENV_PY%" -m streamlit run app\app.py --server.headless false --server.showEmailPrompt false
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo The app did not start, or it stopped with an error. See the messages above.
pause
exit /b 1
