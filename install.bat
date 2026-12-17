@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "REPO_DIR=%CD%"
echo === llm.asm install ===

echo [1/7] Checking whether this venv is currently in use...
powershell -NoProfile -Command "$v = [IO.Path]::GetFullPath('%REPO_DIR%\.venv').ToLower(); $p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.ToLower().StartsWith($v) }; if ($p) { $p | Select-Object ProcessId, ExecutablePath | Format-Table -AutoSize; exit 1 }"
if errorlevel 1 (
    echo   [ERROR] A python process from this .venv is currently running.
    echo   [ERROR] Please close it first, then run install.bat again.
    exit /b 1
)

echo [2/7] Cleaning up stale install artifacts...
for %%F in (".venv\Scripts\*.deleteme") do (
    echo   Removing leftover renamed executable: %%~nxF
    del /q "%%F"
)
for /d %%D in (".venv\Lib\site-packages\~*") do (
    echo   Removing stale pip remnant: %%~nxD
    rd /s /q "%%D"
    if exist "%%D" echo   [WARN] Could not remove %%~nxD -- ignoring it
)

echo [3/7] Fetching submodules...
git rev-parse --git-dir >nul 2>&1
if errorlevel 1 (
    echo   [WARN] Not a git checkout or git not found. Skipping submodules.
) else (
    git submodule update --init --recursive
    if errorlevel 1 (
        echo   [WARN] git submodule update failed. Continuing anyway.
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [4/7] Creating virtual environment ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 goto venv_create_failed
) else (
    echo [4/7] Using existing virtual environment ^(.venv^)
)

(call )
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto activate_failed

echo [5/7] Installing Python dependencies ^(numpy, huggingface_hub^)...
python -m pip install --upgrade pip -q
if errorlevel 1 (
    echo   [WARN] Failed to upgrade pip. Continuing with current pip.
)
python -m pip install -q numpy huggingface_hub
if errorlevel 1 goto pip_install_failed

echo [6/7] Preparing datasets and the Qwen3-0.6B / Qwen3.5-0.8B .asmbin models...
if not exist "data" mkdir "data"
if not exist "models" mkdir "models"
if not exist "checkpoints" mkdir "checkpoints"

if not exist "data\tinyshakespeare.txt" (
    echo   Downloading TinyShakespeare dataset...
    python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt', r'data\tinyshakespeare.txt')"
    if errorlevel 1 goto data_download_failed
) else (
    echo   TinyShakespeare already present: data\tinyshakespeare.txt
)

if not exist "models\qwen3-0.6b-q8_0.asmbin" (
    if not exist "models\qwen3-0.6b-bf16\model.safetensors" (
        echo   Downloading Qwen/Qwen3-0.6B from Hugging Face ^(~1.4 GB^)...
        python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir=r'models\qwen3-0.6b-bf16', allow_patterns=['config.json','model.safetensors','tokenizer.json'])"
        if errorlevel 1 goto model_download_failed
    ) else (
        echo   Qwen3-0.6B safetensors already present: models\qwen3-0.6b-bf16
    )
    echo   Exporting Qwen3-0.6B to models\qwen3-0.6b-q8_0.asmbin ^(v2 FP16 scales^)...
    python scripts\export_weights.py --model-dir models\qwen3-0.6b-bf16 --out models\qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
    if errorlevel 1 goto model_export_failed
) else (
    echo   Exported model already present: models\qwen3-0.6b-q8_0.asmbin
)

rem Qwen3.5-0.8B (hybrid Gated DeltaNet, .asmbin v3) for win-server\build.ps1 -Arch qwen35
if not exist "models\qwen35-0.8b-q8_0-v3.asmbin" (
    echo   Downloading Qwen/Qwen3.5-0.8B from Hugging Face ^(~1.7 GB, skips files already present^)...
    python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B', local_dir=r'models\qwen3.5-0.8b-bf16', allow_patterns=['config.json','*.safetensors','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'])"
    if errorlevel 1 goto model35_download_failed
    echo   Exporting Qwen3.5-0.8B to models\qwen35-0.8b-q8_0-v3.asmbin ^(v3, Q8_0^)...
    python scripts\export_weights.py --model-dir models\qwen3.5-0.8b-bf16 --out models\qwen35-0.8b-q8_0-v3.asmbin
    if errorlevel 1 goto model35_export_failed
) else (
    echo   Exported model already present: models\qwen35-0.8b-q8_0-v3.asmbin
)

echo [7/7] Building pure x86-64 assembly binaries in WSL2 and running self-check...
where wsl >nul 2>&1
if errorlevel 1 goto wsl_missing

wsl -d Ubuntu --cd "%REPO_DIR%" -- bash -lc "set -e; command -v nasm >/dev/null || { echo '[ERROR] nasm not found in WSL2 Ubuntu. Run: sudo apt install nasm binutils qemu-system-x86'; exit 1; }; make all; ls -la build/asm-llm build/test_math build/asm-llm-os.elf build/asm-gpt-train"
if errorlevel 1 goto wsl_build_failed

python -c "import os, sys, numpy, huggingface_hub; p=os.path.abspath(sys.executable).lower(); assert '.venv' in p, p; print('  Self-check OK:', sys.executable, 'numpy', numpy.__version__)"
if errorlevel 1 goto selfcheck_failed

if not exist "build\asm-llm" goto selfcheck_failed
if not exist "build\test_math" goto selfcheck_failed
if not exist "build\asm-llm-os.elf" goto selfcheck_failed
if not exist "build\asm-gpt-train" goto selfcheck_failed
if not exist "models\qwen3-0.6b-q8_0.asmbin" goto selfcheck_failed
if not exist "models\qwen35-0.8b-q8_0-v3.asmbin" goto selfcheck_failed
if not exist "data\tinyshakespeare.txt" goto selfcheck_failed

echo.
echo === llm.asm install complete! ===
echo Run "run.bat" to launch Qwen3 inference, bare-metal OS, or Mini-GPT training.
exit /b 0

:venv_create_failed
echo   [ERROR] Failed to create virtual environment ^(.venv^).
exit /b 1

:activate_failed
echo   [ERROR] Failed to activate .venv\Scripts\activate.bat.
exit /b 1

:pip_install_failed
echo   [ERROR] Failed to install Python dependencies ^(numpy, huggingface_hub^).
exit /b 1

:data_download_failed
echo   [ERROR] Failed to download TinyShakespeare dataset.
exit /b 1

:model_download_failed
echo   [ERROR] Failed to download Qwen/Qwen3-0.6B from Hugging Face.
exit /b 1

:model_export_failed
echo   [ERROR] Failed to export models\qwen3-0.6b-q8_0.asmbin.
exit /b 1

:model35_download_failed
echo   [ERROR] Failed to download Qwen/Qwen3.5-0.8B from Hugging Face.
exit /b 1

:model35_export_failed
echo   [ERROR] Failed to export models\qwen35-0.8b-q8_0-v3.asmbin.
exit /b 1

:wsl_missing
echo   [ERROR] WSL is not installed or not on PATH. llm.asm requires Linux x86-64 ^(WSL2^).
exit /b 1

:wsl_build_failed
echo   [ERROR] Failed to build binaries in WSL2 Ubuntu.
exit /b 1

:selfcheck_failed
echo   [ERROR] Environment self-check failed.
exit /b 1
