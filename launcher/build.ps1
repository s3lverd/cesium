[CmdletBinding()]
param(
    [string]$RuntimeDir,

    [switch]$BuildCesium,

    [string]$CesiumExe,

    [string]$Version,

    [string]$Out,

    [string]$OutRemover,

    [switch]$RemoverOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$LauncherDir = $PSScriptRoot
$RepoRoot = (Resolve-Path (Join-Path $LauncherDir "..")).Path

if (-not $OutRemover) {
    $OutRemover = Join-Path $LauncherDir (Join-Path "dist" "Remove Cesium.exe")
}

# Build the standalone Remove Cesium cleanup binary first.
Push-Location $LauncherDir
try {
    Write-Host "Building Remove Cesium.exe (x86_64-pc-windows-msvc)..."
    cargo build --release --target x86_64-pc-windows-msvc -p cesium-remover --bin remove-cesium
    if ($LASTEXITCODE -ne 0) { throw "cargo build cesium-remover failed" }
} finally {
    Pop-Location
}

$RemoverExe = Join-Path $LauncherDir "target\x86_64-pc-windows-msvc\release\remove-cesium.exe"
if (-not (Test-Path -Path $RemoverExe -PathType Leaf)) {
    throw "Remover binary not found at $RemoverExe"
}

$OutRemoverDir = Split-Path -Parent $OutRemover
if ($OutRemoverDir -and -not (Test-Path -Path $OutRemoverDir)) {
    New-Item -ItemType Directory -Path $OutRemoverDir -Force | Out-Null
}
Copy-Item -Path $RemoverExe -Destination $OutRemover -Force
Write-Host "Built $OutRemover"

if ($RemoverOnly) {
    return
}

if (-not $RuntimeDir) {
    throw "RuntimeDir is required unless -RemoverOnly is passed."
}

$ResolvedRuntimeDir = (Resolve-Path $RuntimeDir).Path

if (-not (Test-Path -Path $ResolvedRuntimeDir -PathType Container)) {
    throw "RuntimeDir does not exist or is not a directory: $RuntimeDir"
}

if ($BuildCesium -and $CesiumExe) {
    throw "Pass either -BuildCesium or -CesiumExe, not both."
}

if ($CesiumExe -and -not (Test-Path -Path $CesiumExe -PathType Leaf)) {
    throw "CesiumExe not found: $CesiumExe"
}

# Collect git metadata from HEAD.
$Commit = (git -C $RepoRoot rev-parse --short HEAD).Trim()
$Branch = (git -C $RepoRoot rev-parse --abbrev-ref HEAD).Trim()
$CommitUnix = [int64](git -C $RepoRoot show -s --format=%ct HEAD).Trim()
$CommitUtc = [DateTimeOffset]::FromUnixTimeSeconds($CommitUnix).UtcDateTime
$BuiltAt = $CommitUtc.ToString("yyyy-MM-ddTHH:mm:ssZ")

if (-not $Version) {
    $Version = "{0}.{1}.{2}.{3}" -f $CommitUtc.Year, $CommitUtc.Month, $CommitUtc.Day, $CommitUtc.ToString("HHmm")
}

if (-not $Out) {
    $Out = Join-Path $LauncherDir (Join-Path "dist" "Cesium-Setup-$Version.exe")
}

# Optional: build fresh cesium.exe from the repo root.
$OverlayCesiumExe = $null
if ($BuildCesium) {
    Write-Host "Building cesium.exe in release mode..."
    Push-Location $RepoRoot
    try {
        cargo build --release -p cesium
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release -p cesium failed" }
    } finally {
        Pop-Location
    }
    $OverlayCesiumExe = Join-Path $RepoRoot "target\release\cesium.exe"
    if (-not (Test-Path -Path $OverlayCesiumExe -PathType Leaf)) {
        throw "Built cesium.exe not found at $OverlayCesiumExe"
    }
} elseif ($CesiumExe) {
    $OverlayCesiumExe = (Resolve-Path $CesiumExe).Path
}

# Build the launcher stub and packer binary.
Push-Location $LauncherDir
try {
    Write-Host "Building Cesium launcher stub (x86_64-pc-windows-msvc)..."
    cargo build --release --target x86_64-pc-windows-msvc --bin Cesium
    if ($LASTEXITCODE -ne 0) { throw "cargo build Cesium stub failed" }

    Write-Host "Building cesium-pack..."
    cargo build --release -p cesium-pack
    if ($LASTEXITCODE -ne 0) { throw "cargo build cesium-pack failed" }
} finally {
    Pop-Location
}

$StubExe = Join-Path $LauncherDir "target\x86_64-pc-windows-msvc\release\Cesium.exe"
$PackExe = Join-Path $LauncherDir "target\release\cesium-pack.exe"

if (-not (Test-Path -Path $StubExe -PathType Leaf)) {
    throw "Launcher stub not found at $StubExe"
}

# Prepare runtime directory (stage a temporary copy only if overlays are requested).
$PackRuntimeDir = $ResolvedRuntimeDir
$TempStage = $null

try {
    if ($OverlayCesiumExe) {
        $TempStage = Join-Path ([System.IO.Path]::GetTempPath()) ("cesium-pack-stage-" + [System.Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $TempStage -Force | Out-Null
        Copy-Item -Path (Join-Path $ResolvedRuntimeDir "*") -Destination $TempStage -Recurse -Force

        $DestBin = Join-Path $TempStage "bin"
        New-Item -ItemType Directory -Path $DestBin -Force | Out-Null
        Copy-Item -Path $OverlayCesiumExe -Destination (Join-Path $DestBin "cesium.exe") -Force

        $PackRuntimeDir = $TempStage
    }

    $OutDir = Split-Path -Parent $Out
    if ($OutDir -and -not (Test-Path -Path $OutDir)) {
        New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
    }

    Write-Host "Packing $Out (version $Version, commit $Commit, branch $Branch)..."
    & $PackExe `
        --stub $StubExe `
        --runtime $PackRuntimeDir `
        --out $Out `
        --version $Version `
        --commit $Commit `
        --branch $Branch `
        --built-at $BuiltAt
    if ($LASTEXITCODE -ne 0) { throw "cesium-pack failed" }
} finally {
    if ($TempStage -and (Test-Path -Path $TempStage)) {
        Remove-Item -Path $TempStage -Recurse -Force
    }
}
