@echo off
rem Opens Jupyter in this folder with the .venv made by setup.bat.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo [X] Run setup.bat first. & pause & exit /b 1)
.venv\Scripts\python.exe -m jupyter lab round2.ipynb
