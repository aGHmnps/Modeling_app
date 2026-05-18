@echo off
setlocal EnableDelayedExpansion

echo ===================================
echo     Streamlit Application Launcher
echo ===================================
echo.

set "PYTHON_DIR=W:\Python313"


set "PYTHON_EXE=!PYTHON_DIR!\python.exe"

set "BATCH_DIR=%~dp0"

set "PYTHON_FILE=!BATCH_DIR!modelisation_DAFE_V5.1_py.py"


echo Using Python Executable: !PYTHON_EXE!
echo Found Streamlit file: !PYTHON_FILE!
echo.

:: RUN APPLICATION

echo Running Streamlit application...
"!PYTHON_EXE!" -m streamlit run "!PYTHON_FILE!"

:: Error handling
if %ERRORLEVEL% neq 0 (
echo.
echo Error running Streamlit application. Error code: %ERRORLEVEL%
echo Please check if Streamlit is installed within the Python environment at: !PYTHON_DIR!
)

echo.
echo Application closed. Press any key to exit...
pause >nul