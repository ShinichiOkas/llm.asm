param(
    [string]$Model = "models\qwen3-0.6b-q8_0.asmbin",
    [string]$OutName = "llm-serv-Qwen3-0_6B.exe",
    [switch]$BaseOnly,
    [switch]$Install,
    [string]$InstallDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    $ObjDir = Join-Path $RepoRoot "build\win-server"
    New-Item -ItemType Directory -Force $ObjDir | Out-Null

    Write-Host "[1/4] Assembling pure x86-64 AVX2+FMA+F16C inference engine + Win64 bridge (NASM)..."
    # Engine modules of shared/ (bare-metal flavour: no Linux syscalls; the
    # Win64 bridge supplies sys_mmap_anon / sys_munmap / tp_* callbacks).
    # The bridge reads g_ctx offsets from constants.inc, so it gets the same defines.
    # -DQ1_CPU: same as the Phase 1 default build (FAST_Q8=1, AVX2): .asmbin v4 Q1_0 models load too.
    $AsmDefs = "-f win64 -DBARE_METAL -DFAST_Q8=1 -DQ1_CPU -Ishared/"
    $AsmMods = @("math", "matmul", "tokenizer", "transformer", "pretok")
    $nasmLines = @("set -e", "mkdir -p build/win-server")
    foreach ($m in $AsmMods) {
        $nasmLines += "nasm $AsmDefs shared/$m.asm -o build/win-server/$m.obj"
    }
    $nasmLines += "nasm $AsmDefs win-server/win_bridge.asm -o build/win-server/win_bridge.obj"
    $nasmCmd = $nasmLines -join " && "
    wsl -d Ubuntu --cd $RepoRoot -- bash -c $nasmCmd
    if ($LASTEXITCODE -ne 0) { throw "NASM assembly failed" }

    Write-Host "[2/4] Locating Visual Studio MSVC x64 toolchain..."
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found. Visual Studio C++ Build Tools required." }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw "Visual Studio VC x64 tools not found." }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) { throw "vcvars64.bat not found at $vcvars" }
    # vcvars64.bat calls vswhere.exe by name; put its folder on PATH to silence
    # "'vswhere.exe' is not recognized".
    $env:PATH = (Split-Path $vswhere) + ";" + $env:PATH

    Write-Host "[3/4] Compiling & linking compact Windows native build\llm-serv.exe..."
    $AsmObjs = ($AsmMods | ForEach-Object { "build\win-server\$_.obj" }) -join " "
    $BaseExe = Join-Path $RepoRoot "build\llm-serv.exe"
    $clCmd = "`"$vcvars`" >nul && cl /nologo /utf-8 /O1 /Os /MT /W3 /GS- /Fobuild\win-server\ win-server\server.c build\win-server\win_bridge.obj $AsmObjs /Fe:`"$BaseExe`" /link /OPT:REF /OPT:ICF /SUBSYSTEM:CONSOLE ws2_32.lib synchronization.lib"
    cmd /c $clCmd
    if ($LASTEXITCODE -ne 0) { throw "MSVC compile/link failed" }

    $baseInfo = Get-Item $BaseExe
    Write-Host ("  Base executable: {0} ({1:N0} bytes / {2:N1} KB)" -f $BaseExe, $baseInfo.Length, ($baseInfo.Length / 1KB))

    if (-not $BaseOnly) {
        $ModelPath = if ([IO.Path]::IsPathRooted($Model)) { $Model } else { Join-Path $RepoRoot $Model }
        if (-not (Test-Path $ModelPath)) {
            throw "Model file not found: $ModelPath (run install.bat first)"
        }
        $PackedExe = Join-Path $RepoRoot ("build\" + $OutName)
        Write-Host "[4/4] Packing single-file executable: $PackedExe (zero-copy 64B-aligned PE overlay)..."

        $baseBytes = [IO.File]::ReadAllBytes($BaseExe)
        $padLen = (64 - ($baseBytes.Length % 64)) % 64
        $modelOffset = [uint64]($baseBytes.Length + $padLen)
        $modelSize = [uint64](Get-Item $ModelPath).Length

        $outStream = [IO.File]::Open($PackedExe, [IO.FileMode]::Create, [IO.FileAccess]::Write)
        try {
            $outStream.Write($baseBytes, 0, $baseBytes.Length)
            if ($padLen -gt 0) {
                $pad = New-Object byte[] $padLen
                $outStream.Write($pad, 0, $padLen)
            }
            $inStream = [IO.File]::OpenRead($ModelPath)
            try {
                $inStream.CopyTo($outStream, 4MB)
            } finally {
                $inStream.Dispose()
            }
            # 32-byte footer: "LLMSERV1" + uint64 offset + uint64 size + uint64 flags
            $bw = New-Object IO.BinaryWriter($outStream)
            $bw.Write([Text.Encoding]::ASCII.GetBytes("LLMSERV1"))
            $bw.Write($modelOffset)
            $bw.Write($modelSize)
            $bw.Write([uint64]0)
            $bw.Flush()
        } finally {
            $outStream.Dispose()
        }

        $packInfo = Get-Item $PackedExe
        Write-Host ("  Packed single EXE: {0} ({1:N2} MiB, offset=0x{2:X}, 64B-aligned)" -f $PackedExe, ($packInfo.Length / 1MB), $modelOffset)

        if ($Install) {
            # Priority: 1. -InstallDir  2. AGENT_INSTALL_DIR  3. %USERPROFILE%\.local\bin
            $targetDir = if ($InstallDir) {
                $InstallDir
            } elseif ($env:AGENT_INSTALL_DIR) {
                $env:AGENT_INSTALL_DIR
            } else {
                Join-Path $env:USERPROFILE ".local\bin"
            }
            New-Item -ItemType Directory -Force $targetDir | Out-Null
            Copy-Item -Force $PackedExe (Join-Path $targetDir $OutName)
            Write-Host ("  Installed: {0}" -f (Join-Path $targetDir $OutName))
        }
    }
} finally {
    Pop-Location
}
