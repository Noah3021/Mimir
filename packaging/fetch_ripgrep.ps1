# Download the pinned ripgrep release for the Windows exe, verify its SHA256 and
# extract rg.exe plus its license files into OutDir.
#
# Used by .github/workflows/release.yml (release-windows-exe job) before PyInstaller.
# Version and hash come from packaging/ripgrep.txt (line 1: version, line 2: SHA256).
# To upgrade ripgrep, edit ripgrep.txt and the version in THIRD-PARTY-NOTICES.txt.
#
# This file is kept pure ASCII on purpose: Windows PowerShell 5.1 reads BOM-less
# scripts in the ANSI code page, so any non-ASCII text would be garbled when the
# script is run locally (see commit b4bc55a for the same problem in install.ps1).
#
# Local usage:  powershell -NoProfile -File packaging\fetch_ripgrep.ps1 -OutDir build\rg
param(
    [string]$ConfigFile = (Join-Path $PSScriptRoot "ripgrep.txt"),
    [string]$NoticesFile = (Join-Path $PSScriptRoot "THIRD-PARTY-NOTICES.txt"),
    [string]$OutDir = "build\rg",
    [string]$WorkDir = $env:TEMP
)

$ErrorActionPreference = "Stop"

$lines = @(Get-Content -LiteralPath $ConfigFile | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($lines.Count -lt 2) { throw "$ConfigFile must have two lines: version and SHA256" }
$version = $lines[0]
$expected = $lines[1].ToLowerInvariant()
if ($expected -notmatch '^[0-9a-f]{64}$') { throw "Invalid SHA256 in ${ConfigFile}: $expected" }

# THIRD-PARTY-NOTICES.txt names the bundled version; fail early if someone bumped
# ripgrep.txt but forgot the notices file.
if (-not (Select-String -LiteralPath $NoticesFile -SimpleMatch "ripgrep $version" -Quiet)) {
    throw "$NoticesFile does not mention 'ripgrep $version'; update it together with ripgrep.txt"
}

$name = "ripgrep-$version-x86_64-pc-windows-msvc"
$url = "https://github.com/BurntSushi/ripgrep/releases/download/$version/$name.zip"
$zip = Join-Path $WorkDir "$name.zip"
$extract = Join-Path $WorkDir "$name-extract"

Write-Host "Downloading $url"
# Progress bar rendering makes Invoke-WebRequest very slow in PowerShell 5.1 (see commit 743dfc3)
$oldProgress = $ProgressPreference
$ProgressPreference = "SilentlyContinue"
try {
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
} finally {
    $ProgressPreference = $oldProgress
}

$actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) {
    Remove-Item -LiteralPath $zip -Force
    throw "SHA256 mismatch for ${name}.zip: expected $expected, got $actual"
}
Write-Host "SHA256 OK: $actual"

if (Test-Path -LiteralPath $extract) { Remove-Item -LiteralPath $extract -Recurse -Force }
Expand-Archive -LiteralPath $zip -DestinationPath $extract -Force

# The zip contains a single top-level directory named after the release
$src = Join-Path $extract $name
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
foreach ($f in "rg.exe", "LICENSE-MIT", "UNLICENSE", "COPYING") {
    $p = Join-Path $src $f
    if (-not (Test-Path -LiteralPath $p)) { throw "$f not found in ${name}.zip" }
    Copy-Item -LiteralPath $p -Destination $OutDir -Force
}

$rg = Join-Path $OutDir "rg.exe"
# Read all output before selecting the first line so rg can exit normally.
$versionOutput = @(& $rg --version)
$rgExitCode = $LASTEXITCODE
$reported = $versionOutput | Select-Object -First 1
if ($rgExitCode -ne 0 -or $reported -notlike "ripgrep $version*") {
    throw "Unexpected rg --version output: $reported"
}
Write-Host "Extracted to ${OutDir}: $reported"
