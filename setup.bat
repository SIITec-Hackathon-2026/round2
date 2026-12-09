@echo off
rem SIITec Hackathon 2569 round 2: installs everything into .venv in this folder (about 1-3 GB download).
cd /d "%~dp0"
where py >nul 2>nul || (echo [X] Python not found. Install Python 3.12 from python.org, tick "Add python.exe to PATH", then run this again. & pause & exit /b 1)
py -3 -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" || (echo [X] Need Python 3.10 to 3.13. Install Python 3.12 from python.org. & pause & exit /b 1)
if not exist .venv\Scripts\python.exe py -3 -m venv .venv || (echo [X] Could not make .venv & pause & exit /b 1)
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip
set TORCH=https://download.pytorch.org/whl/cpu
nvidia-smi >nul 2>nul && set TORCH=https://download.pytorch.org/whl/cu128
echo Installing torch from %TORCH%
%PY% -m pip install torch torchvision --index-url %TORCH% || (echo [X] torch install failed. Check the internet and run again. & pause & exit /b 1)
%PY% -m pip install -r requirements.txt || (echo [X] install failed. Check the internet and run again. & pause & exit /b 1)
echo Downloading the OWLv2 model (about 600 MB)...
%PY% -c "from transformers import Owlv2Processor as P, Owlv2ForObjectDetection as M; P.from_pretrained('google/owlv2-base-patch16-ensemble'); M.from_pretrained('google/owlv2-base-patch16-ensemble'); print('model OK')" || (echo [X] model download failed. Run again. & pause & exit /b 1)
%PY% -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (AI runs on CPU)')"
echo.
echo [OK] Done. Double-click start.bat
pause
