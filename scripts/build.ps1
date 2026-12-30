#requires -Version 7.3
param([switch]$SkipGo, [switch]$SkipDotnet)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $root 'out'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if (-not $SkipGo) {
    Push-Location (Join-Path $root 'src\backend')
    try {
        go build -ldflags '-s -w' -o (Join-Path $outDir 'MamboCore.exe') ./cmd/core
        go build -ldflags '-s -w' -o (Join-Path $outDir 'MamboWorker.exe') ./cmd/worker
        go build -ldflags '-s -w' -o (Join-Path $outDir 'MamboMockWorker.exe') ./cmd/mockworker
    } finally { Pop-Location }
}

if (-not $SkipDotnet) {
    dotnet publish (Join-Path $root 'src\desktop\MamboTTS.App\MamboTTS.App.csproj') `
        -c Release -p:Platform=x64 -r win-x64 --self-contained false -o $outDir
}

foreach ($f in 'MamboTTS.exe','MamboCore.exe','MamboWorker.exe','MamboMockWorker.exe','App.xbf','MainWindow.xbf','MamboTTS.pri') {
    if (-not (Test-Path (Join-Path $outDir $f))) { throw "Missing build output: $f" }
}
Write-Host "Build succeeded: $outDir"
