#requires -Version 7.3
param(
    [string]$Version = '1.0.0',
    [switch]$SkipGo,
    [switch]$SkipDotnet,
    [switch]$SkipInstaller
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$root = Split-Path -Parent $PSScriptRoot
$releaseRoot = Join-Path $root 'artifacts\release'
$stageDir = Join-Path $releaseRoot 'stage'
$portableStage = Join-Path $releaseRoot 'portable-stage'

Write-Host "=== MamboTTS Live Release Packager (v$Version) ===" -ForegroundColor Cyan

# Ensure no running instance locks binaries
Get-Process -Name 'MamboTTS','MamboCore','MamboWorker' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

if (-not $SkipGo -and -not $SkipDotnet) {
    if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
}
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

# 1. Build Go backend binaries
if (-not $SkipGo) {
    Write-Host "[1/4] Building Go backend binaries..." -ForegroundColor Yellow
    Push-Location (Join-Path $root 'src\backend')
    try {
        go build -ldflags '-s -w' -o (Join-Path $stageDir 'MamboCore.exe') ./cmd/core
        go build -ldflags '-s -w' -o (Join-Path $stageDir 'MamboWorker.exe') ./cmd/worker
        go build -ldflags '-s -w' -o (Join-Path $stageDir 'MamboMockWorker.exe') ./cmd/mockworker
    } finally { Pop-Location }
}

# 2. Publish Self-Contained .NET 10 + Windows App SDK 1.8 desktop app
if (-not $SkipDotnet) {
    Write-Host "[2/4] Publishing Self-Contained WinUI 3 desktop app..." -ForegroundColor Yellow
    dotnet publish (Join-Path $root 'src\desktop\MamboTTS.App\MamboTTS.App.csproj') `
        -c Release `
        -p:Platform=x64 `
        -r win-x64 `
        --self-contained true `
        -p:WindowsAppSDKSelfContained=true `
        -p:Version=$Version `
        -o $stageDir
}

# Verify critical files
$required = @(
    'MamboTTS.exe',
    'MamboCore.exe',
    'MamboWorker.exe',
    'MamboMockWorker.exe',
    'App.xbf',
    'MainWindow.xbf',
    'MamboTTS.pri',
    'Assets\app.ico',
    'Assets\app_icon.png'
)
foreach ($f in $required) {
    $full = Join-Path $stageDir $f
    if (-not (Test-Path $full)) {
        throw "Missing required release artifact: $f"
    }
}

# 3. Build Portable ZIP (clean root: MamboTTS.exe launcher + portable.flag + README + app/)
Write-Host "[3/4] Creating Portable ZIP package (clean root + app/ layout)..." -ForegroundColor Yellow
if (Test-Path $portableStage) { Remove-Item -Recurse -Force $portableStage }
$portableAppDir = Join-Path $portableStage 'app'
New-Item -ItemType Directory -Force -Path $portableAppDir | Out-Null
Copy-Item -Path (Join-Path $stageDir '*') -Destination $portableAppDir -Recurse -Force

# Build lightweight native GUI launcher (with embedded Manbo icon) at portable root
Push-Location (Join-Path $root 'src\backend')
try {
    go build -ldflags '-s -w -H=windowsgui' -o (Join-Path $portableStage 'MamboTTS.exe') ./cmd/launcher
} finally { Pop-Location }

Set-Content -Path (Join-Path $portableStage 'portable.flag') -Value "portable=true`n" -Encoding UTF8
$readmePortable = @"
MamboTTS Live v$Version 便携版（Windows x64 Self-Contained）
=========================================================

1. 目录结构
   - MamboTTS.exe         主程序启动入口（直接双击运行）
   - app\                 程序本体与自包含运行时（请勿删除或移动）
   - portable.flag        便携模式标记（数据存放在本目录 data\ 下）
   - data\ / models\ / runtime\  首次运行与下载资源后自动生成于本目录

2. 首次启动（模型与 CUDA 运行时）
   双击 MamboTTS.exe 后将进入独立「首次环境配置」页面：
   - 可一键从内置的 ModelScope / HF-Mirror / Hugging Face 源下载模型包（支持断点续传与 SHA-256 校验），
     并自动从清华 PyPI 镜像拉取 ORT 1.19.2 + CUDA 12 运行库；
   - 或直接选择本机已有的模型包与运行库目录。

3. Windows SmartScreen 提示
   本软件当前未使用商业 EV 代码签名证书，首次运行若弹出「Windows 已保护你的电脑」，
   请点击「更多信息」→「仍要运行」。

4. 系统要求
   - Windows 10 (19041+) / 推荐 Windows 11 x64
   - NVIDIA 显卡（支持 CUDA 12.x 驱动，建议显存 >= 8 GB）
"@
Set-Content -Path (Join-Path $portableStage 'README-便携版说明.txt') -Value $readmePortable -Encoding UTF8

$zipPath = Join-Path $releaseRoot "MamboTTS-Live-v$Version-win-x64-portable.zip"
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Compress-Archive -Path (Join-Path $portableStage '*') -DestinationPath $zipPath -CompressionLevel Optimal
$zipHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash
Set-Content -Path "$zipPath.sha256" -Value "$zipHash  $(Split-Path -Leaf $zipPath)" -Encoding ASCII

$zipMb = [Math]::Round((Get-Item $zipPath).Length / 1MB, 2)
Write-Host "  Portable ZIP: $zipPath ($zipMb MB, SHA256: $zipHash)" -ForegroundColor Green

# 4. Build Inno Setup Installer (if ISCC.exe is installed)
Write-Host "[4/4] Checking Inno Setup compiler (ISCC.exe)..." -ForegroundColor Yellow
if (-not $SkipInstaller) {
    $iscc = (Get-Command ISCC.exe -ErrorAction SilentlyContinue)?.Source
    if (-not $iscc) {
        $candidates = @(
            (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe'),
            'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
            'C:\Program Files\Inno Setup 6\ISCC.exe'
        )
        $iscc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    }

    if ($iscc) {
        $issFile = Join-Path $root 'installer\MamboTTS-Live.iss'
        & $iscc "/DMyAppVersion=$Version" "/DStageDir=$portableStage" "/DOutDir=$releaseRoot" $issFile
        $setupPath = Join-Path $releaseRoot "MamboTTS-Live-v$Version-win-x64-setup.exe"
        if (Test-Path $setupPath) {
            $setupHash = (Get-FileHash -Path $setupPath -Algorithm SHA256).Hash
            Set-Content -Path "$setupPath.sha256" -Value "$setupHash  $(Split-Path -Leaf $setupPath)" -Encoding ASCII
            $setupMb = [Math]::Round((Get-Item $setupPath).Length / 1MB, 2)
            Write-Host "  Installer EXE: $setupPath ($setupMb MB, SHA256: $setupHash)" -ForegroundColor Green
        }
    } else {
        Write-Host "  ISCC.exe not found on this machine. Inno Setup script is ready at: installer\MamboTTS-Live.iss" -ForegroundColor DarkYellow
        Write-Host "  Install Inno Setup 6 and re-run scripts\package.ps1 to generate the setup.exe installer." -ForegroundColor DarkYellow
    }
}

Write-Host "=== Packaging complete ===" -ForegroundColor Cyan
