@echo off
setlocal

title Credit Card Fraud Detection
cd /d "%~dp0"

set "ENV_PYTHON=%USERPROFILE%\.conda\envs\fraud-detection\python.exe"

echo ============================================================
echo   Credit Card Fraud Detection
echo ============================================================
echo.

if exist "%ENV_PYTHON%" goto run_with_python

where conda >nul 2>&1
if %ERRORLEVEL% EQU 0 goto run_with_conda

echo ERROR: The fraud-detection Python environment was not found.
echo.
echo Expected location:
echo   %ENV_PYTHON%
echo.
echo Create the environment and install requirements before retrying.
pause
exit /b 1

:run_with_python
echo Starting the application...
echo Your browser should open at http://localhost:8501
echo Keep this window open while using the application.
echo Close the application with Ctrl+C or by closing this window.
echo.
"%ENV_PYTHON%" -m streamlit run app\streamlit_app.py
goto handle_exit

:run_with_conda
echo Starting the application through Conda...
echo Your browser should open at http://localhost:8501
echo Keep this window open while using the application.
echo Close the application with Ctrl+C or by closing this window.
echo.
call conda run -n fraud-detection python -m streamlit run app\streamlit_app.py

:handle_exit
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo The application stopped because an error occurred.
    pause
)

endlocal
