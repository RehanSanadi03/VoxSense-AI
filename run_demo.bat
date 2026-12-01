
@echo off
title VoxSense-XAI Launcher

echo =====================================
echo       VoxSense-XAI Dashboard
echo =====================================

if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Activating environment...
call .venv\Scripts\activate.bat

echo Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo Starting VoxSense-XAI...
python src\app.py

pause
