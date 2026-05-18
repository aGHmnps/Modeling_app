@echo off
setlocal

REM === Python 3.13 with pinned versions ===
set PYTHON=python

REM === Custom PyPI Index URL ===
set INDEX_URL=https://repository.inetpsa.com/api/pypi/pypi-virtual/simple --trusted-host repository.inetpsa.com

echo Installing required packages from internal repository...

%PYTHON% -m pip install ^
    openpyxl ^
    plotly ^
    "numpy>=1.24.0" ^
    "pandas>=2.0.0" ^
    "scipy>=1.11.0" ^
    "statsmodels>=0.14.1" ^
    matplotlib ^
    streamlit ^
    streamlit_tree_select ^
    streamlit_timeline ^
    clr ^
    flask ^
    -i %INDEX_URL%

echo.
echo ✅ All packages installed using custom PyPI index.
pause