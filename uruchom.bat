@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HF_HOME=%~dp0cache\hf
set HUGGINGFACE_HUB_CACHE=%~dp0cache\hf\hub
set TORCH_HOME=%~dp0cache\torch
set GRADIO_TEMP_DIR=%~dp0cache\tmp\gradio
set TEMP=%~dp0cache\tmp
set TMP=%~dp0cache\tmp
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONUTF8=1
set PYTHONFAULTHANDLER=1

echo Uruchamianie Koloryzatora Filmow AI...
echo Po chwili otworzy sie przegladarka pod adresem http://127.0.0.1:7860
echo.
"%~dp0.venv\Scripts\python.exe" "%~dp0app.py"
pause
