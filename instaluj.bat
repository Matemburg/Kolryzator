@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo === Instalacja Koloryzatora Filmow AI ===
echo.

where git >nul 2>nul
if errorlevel 1 (
    echo [BLAD] Nie znaleziono git. Zainstaluj Git for Windows i sprobuj ponownie.
    pause
    exit /b 1
)

if not exist "%~dp0DDColor" (
    echo Klonuje DDColor...
    git clone --depth 1 https://github.com/piddnad/DDColor.git "%~dp0DDColor"
)

if not exist "%~dp0engines\cmnet2" (
    echo Klonuje CMNET2...
    if not exist "%~dp0engines" mkdir "%~dp0engines"
    git clone --depth 1 https://github.com/dan64/cmnet2.git "%~dp0engines\cmnet2"
)

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Tworze srodowisko wirtualne Python 3.10...
    py -3.10 -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo [UWAGA] Nie znaleziono py -3.10, probuje domyslnego python...
        python -m venv "%~dp0.venv"
    )
)

set PIP_CACHE_DIR=%~dp0cache\pip
set TEMP=%~dp0cache\tmp
set TMP=%~dp0cache\tmp
if not exist "%~dp0cache\pip" mkdir "%~dp0cache\pip"
if not exist "%~dp0cache\tmp" mkdir "%~dp0cache\tmp"
if not exist "%~dp0cache\hf" mkdir "%~dp0cache\hf"
if not exist "%~dp0outputs" mkdir "%~dp0outputs"
if not exist "%~dp0logs" mkdir "%~dp0logs"

echo Instaluje PyTorch CUDA 12.1...
"%~dp0.venv\Scripts\python.exe" -m pip install --upgrade pip
"%~dp0.venv\Scripts\python.exe" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

echo Instaluje pozostale zaleznosci...
"%~dp0.venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"

echo.
echo === Gotowe! Uruchom uruchom.bat ===
echo Przy pierwszym uzyciu wybranego silnika wagi pobiora sie automatycznie do folderu cache / engines.
pause
