@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "REPO_DIR=%CD%"

set "DISTRO=Ubuntu"
if not defined THREADS set "THREADS=16"
if not defined SMP set "SMP=16"

if "%~1"=="" goto menu
set "CMD=%~1"
shift

if /i "%CMD%"=="chat" goto do_chat
if /i "%CMD%"=="ask" goto do_ask
if /i "%CMD%"=="os" goto do_os
if /i "%CMD%"=="os-vga" goto do_os_vga
if /i "%CMD%"=="train" goto do_train
if /i "%CMD%"=="sample" goto do_sample
if /i "%CMD%"=="test" goto do_test
if /i "%CMD%"=="help" goto usage
if /i "%CMD%"=="-h" goto usage
if /i "%CMD%"=="--help" goto usage

echo Unknown command: %CMD%
goto usage

:menu
echo.
echo ============================================================
echo   llm.asm Launcher ^(100%% Pure x86-64 Assembly LLMs^)
echo ============================================================
echo   1) Phase 1: Qwen3-0.6B Interactive Chat ^(static ELF^)
echo   2) Phase 1: Qwen3-0.6B One-Shot Benchmark Prompt
echo   3) Phase 2: Bare-Metal Qwen3-0.6B OS ^(QEMU Serial^)
echo   4) Phase 2: Bare-Metal Qwen3-0.6B OS ^(QEMU VGA Window^)
echo   5) Phase 3: Mini-GPT Training + Live Braille TUI ^(400 steps^)
echo   6) Phase 3: Sample from Trained Mini-GPT Checkpoint
echo   7) Run Pure-Assembly Math ^& SIMD Unit Tests
echo   0) Exit
echo ============================================================
set /p "CHOICE=Select [1-7, 0]: "
if "%CHOICE%"=="1" goto do_chat
if "%CHOICE%"=="2" goto do_demo_ask
if "%CHOICE%"=="3" goto do_os
if "%CHOICE%"=="4" goto do_os_vga
if "%CHOICE%"=="5" goto do_train
if "%CHOICE%"=="6" goto do_sample
if "%CHOICE%"=="7" goto do_test
if "%CHOICE%"=="0" exit /b 0
echo Invalid choice.
goto menu

:do_chat
echo [Phase 1] Starting Qwen3-0.6B multi-turn chat ^(-t %THREADS%^)...
echo Commands: /clear, /think, /nothink, /quit
wsl -d %DISTRO% --cd "%REPO_DIR%" -- ./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t %THREADS%
exit /b %ERRORLEVEL%

:do_demo_ask
echo [Phase 1] Running Qwen3-0.6B one-shot prompt ^(-t %THREADS%^)...
wsl -d %DISTRO% --cd "%REPO_DIR%" -- ./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t %THREADS%
exit /b %ERRORLEVEL%

:do_ask
set "PROMPT=%~1"
if "%PROMPT%"=="" set "PROMPT=Explain how a CPU cache works in 3 concise sentences."
wsl -d %DISTRO% --cd "%REPO_DIR%" -- ./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "%PROMPT%" -n 128 -t %THREADS%
exit /b %ERRORLEVEL%

:do_os
echo [Phase 2] Booting Bare-Metal Qwen3-0.6B OS ^(COM1 Serial, SMP=%SMP%^)...
echo Type /help in asm-llm^> prompt, or /halt to power off.
wsl -d %DISTRO% --cd "%REPO_DIR%" -- bash -lc "if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then ACCEL='-enable-kvm -cpu host'; else echo '[WARN] /dev/kvm not accessible; using TCG software emulation'; ACCEL='-cpu max'; fi; exec qemu-system-x86_64 $ACCEL -m 2G -smp %SMP% -kernel build/asm-llm-os.elf -initrd models/qwen3-0.6b-q8_0.asmbin -nographic"
exit /b %ERRORLEVEL%

:do_os_vga
echo [Phase 2] Booting Bare-Metal Qwen3-0.6B OS ^(VGA Window + Serial, SMP=%SMP%^)...
wsl -d %DISTRO% --cd "%REPO_DIR%" -- bash -lc "if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then ACCEL='-enable-kvm -cpu host'; else echo '[WARN] /dev/kvm not accessible; using TCG software emulation'; ACCEL='-cpu max'; fi; exec qemu-system-x86_64 $ACCEL -m 2G -smp %SMP% -kernel build/asm-llm-os.elf -initrd models/qwen3-0.6b-q8_0.asmbin -vga std -serial stdio"
exit /b %ERRORLEVEL%

:do_train
echo [Phase 3] Training Mini-GPT from scratch in 32 KB x86-64 assembly ^(400 steps, -t %THREADS%^)...
wsl -d %DISTRO% --cd "%REPO_DIR%" -- bash -lc "mkdir -p checkpoints && exec ./build/asm-gpt-train --data data/tinyshakespeare.txt --layers 6 --dim 192 --heads 6 --hidden 512 --batch 16 --seq 128 --steps 400 --lr 0.002 --wd 0.15 --grad-clip 1.0 --warmup 40 --seed 42 -t %THREADS% --eval-every 40 --sample-every 100 --sample-tokens 200 --prompt 'ROMEO:\n' --save checkpoints/demo.ckpt"
exit /b %ERRORLEVEL%

:do_sample
if not exist "checkpoints\demo.ckpt" (
    echo [ERROR] checkpoints\demo.ckpt not found. Run "run.bat train" first.
    exit /b 1
)
wsl -d %DISTRO% --cd "%REPO_DIR%" -- ./build/asm-gpt-train --load checkpoints/demo.ckpt --sample-only --prompt "KING RICHARD:\n" --sample-tokens 320 --temp 0.75 --topp 0.92 --seed 1337 -t %THREADS%
exit /b %ERRORLEVEL%

:do_test
echo [Test] Running pure-assembly math ^& SIMD kernel unit tests...
wsl -d %DISTRO% --cd "%REPO_DIR%" -- python3 scripts/test_math.py build/test_math
exit /b %ERRORLEVEL%

:usage
echo Usage: run.bat [chat^|ask "prompt"^|os^|os-vga^|train^|sample^|test]
echo   Environment overrides: THREADS=16, SMP=16
exit /b 0
