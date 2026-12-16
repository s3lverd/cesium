<#
.SYNOPSIS
    Builds Cesium (engine and GUI launcher) into dist\Cesium\.

.DESCRIPTION
    Run .\build.ps1 from the repository root, then open dist\Cesium\Cesium.exe.
    Pass -SdkDir to copy redistributable SDK folders (D3D12, dlss, fsr) into dist\Cesium\bin\.
    Pass -Avx2 for a portable x86-64-v3 build (non-AVX-512 CPUs).
    Pass -Pack to also create a single-file dist\Cesium-Setup-<version>.exe installer.
#>
[CmdletBinding()]
param(
    [string]$SdkDir,
    [switch]$Avx2,
    [switch]$Pack,
    [string]$OutDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "dist\Cesium"
}

$EngineExe = $null

Push-Location $RepoRoot
try {
    if ($Avx2) {
        Write-Host "Building cesium.exe (x86-64-v3)..."
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoRoot "tools\build-windows-x86-64-v3.ps1")
        if ($LASTEXITCODE -ne 0) { throw "tools\build-windows-x86-64-v3.ps1 failed" }
        $EngineExe = Join-Path $RepoRoot "target\x86-64-v3\cesium.exe"
    } else {
        Write-Host "Building cesium.exe..."
        cargo build --release -p cesium
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release -p cesium failed" }
        $EngineExe = Join-Path $RepoRoot "target\release\cesium.exe"
    }
} finally {
    Pop-Location
}

if (-not (Test-Path -Path $EngineExe -PathType Leaf)) {
    throw "Built engine binary not found at $EngineExe"
}

$LauncherDir = Join-Path $RepoRoot "launcher"
Push-Location $LauncherDir
try {
    Write-Host "Building Cesium launcher..."
    cargo build --release --bin Cesium
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release --bin Cesium failed" }
} finally {
    Pop-Location
}

$LauncherExe = Join-Path $LauncherDir "target\release\Cesium.exe"
if (-not (Test-Path -Path $LauncherExe -PathType Leaf)) {
    throw "Built launcher binary not found at $LauncherExe"
}

# Stage ready-to-launch dist\Cesium\ layout.
$BinDir = Join-Path $OutDir "bin"
New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
Copy-Item -Path $LauncherExe -Destination (Join-Path $OutDir "Cesium.exe") -Force
Copy-Item -Path $EngineExe -Destination (Join-Path $BinDir "cesium.exe") -Force

# Runtime shader lifting eliminates bundled shader-replace files; remove any stale copy.
$DestShaders = Join-Path $BinDir "shader-replace"
if (Test-Path -Path $DestShaders) {
    Remove-Item -Path $DestShaders -Recurse -Force
}

if ($SdkDir) {
    $ResolvedSdk = (Resolve-Path $SdkDir).Path
    foreach ($sub in @("D3D12", "dlss", "fsr")) {
        $src = Join-Path $ResolvedSdk (Join-Path "bin" $sub)
        if (-not (Test-Path -Path $src -PathType Container)) {
            $src = Join-Path $ResolvedSdk $sub
        }
        if (Test-Path -Path $src -PathType Container) {
            $dst = Join-Path $BinDir $sub
            if (Test-Path -Path $dst) {
                Remove-Item -Path $dst -Recurse -Force
            }
            Copy-Item -Path $src -Destination $dst -Recurse -Force
        }
    }
}

Write-Host ""
Write-Host "Ready: $(Join-Path $OutDir 'Cesium.exe')"

if ($Pack) {
    Write-Host "Packing single-file setup executable..."
    & (Join-Path $LauncherDir "build.ps1") -RuntimeDir $OutDir
    if ($LASTEXITCODE -ne 0) { throw "launcher\build.ps1 failed" }
}
