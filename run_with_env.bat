@echo off
REM This script sets the environment variable and runs the Streamlit dashboard
call env.bat
echo.
echo Starting Streamlit Dashboard...
streamlit run dashboard.py

