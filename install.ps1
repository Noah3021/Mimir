<#
.SYNOPSIS
    Mimir one-line installer (Windows / PowerShell).

.DESCRIPTION
    Downloads the latest single-file executable mimir-windows-x64.exe from
    GitHub Releases, places it under the user's local app data folder, and
    adds it to PATH. No pre-installed Python / pipx / uv required.

    One-line usage (matches the Claude Code-style install shown in README):
        irm https://raw.githubusercontent.com/Noah3021/Mimir/main/install.ps1 | iex

    Or download the script locally and run it directly:
        .\install.ps1
        .\install.ps1 -Version v0.3.0   # install a specific tag instead of latest

    NOTE FOR MAINTAINERS: Keep this script pure ASCII (no non-ASCII
    characters, including in comments). When run via `irm ... | iex`,
    PowerShell downloads this file as a string and decodes it with whatever
    encoding Invoke-RestMethod guesses for that session; on some Windows
    PowerShell 5.1 setups this guess is wrong for non-ASCII bytes, which can
    corrupt nearby syntax (quotes, braces, even the `<#` comment marker
    itself) and make the whole script fail to parse. A UTF-8 BOM only helps
    when PowerShell reads this file directly from disk -- it has no effect
    on the piped-string path, so ASCII-only content is the only approach
    that is safe for both usages.
#>

param(
    # Default installs the latest release. Pass -Version v0.3.0 (a tag name)
    # to install a specific version instead.
    [string]$Version = "latest"
)

$ErrorActionPreference = "Stop"

$RepoOwner = "Noah3021"
$RepoName = "Mimir"
$AssetName = "mimir-windows-x64.exe"
$InstallDir = Join-Path $env:LOCALAPPDATA "Mimir\bin"
$ExePath = Join-Path $InstallDir "mimir.exe"

function Write-Step($msg) {
    Write-Host "==> $msg" -ForegroundColor Cyan
}

# Windows PowerShell 5.1 (the version that ships with Windows) may not
# enable TLS 1.2 by default; GitHub requires TLS 1.2+.
try {
    [System.Net.ServicePointManager]::SecurityProtocol = `
        [System.Net.ServicePointManager]::SecurityProtocol -bor [System.Net.SecurityProtocolType]::Tls12
} catch {
    # Newer PowerShell builds (newer .NET) may not have this enum value;
    # that's fine, TLS 1.2+ is already the default there.
}

if ($Version -eq "latest") {
    $downloadUrl = "https://github.com/$RepoOwner/$RepoName/releases/latest/download/$AssetName"
} else {
    $downloadUrl = "https://github.com/$RepoOwner/$RepoName/releases/download/$Version/$AssetName"
}

Write-Step "Downloading $AssetName ($Version)"
Write-Host "  Source: $downloadUrl"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$tmpFile = Join-Path $InstallDir "mimir.exe.download"

# Windows PowerShell 5.1's Invoke-WebRequest renders a live progress bar by
# default, and that rendering is slow enough to turn a few-second download
# into several minutes (worse over remote desktop / slow consoles). Turning
# it off switches to a fast code path with no visible progress.
$previousProgressPreference = $ProgressPreference
$ProgressPreference = "SilentlyContinue"
try {
    Invoke-WebRequest -Uri $downloadUrl -OutFile $tmpFile -UseBasicParsing
} catch {
    Remove-Item -Force -ErrorAction SilentlyContinue $tmpFile
    Write-Host "Download failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Check your network connection, or confirm that the Release actually has a $AssetName asset:" -ForegroundColor Yellow
    Write-Host "  https://github.com/$RepoOwner/$RepoName/releases"
    exit 1
} finally {
    $ProgressPreference = $previousProgressPreference
}

# Only replace the existing mimir.exe after the download has fully
# succeeded, so a failed download never corrupts an existing install.
if (Test-Path $ExePath) {
    Remove-Item -Force $ExePath
}
Move-Item -Force $tmpFile $ExePath

Write-Step "Installed to $ExePath"

# Add the install directory to the current user's PATH (persisted as a
# user-level environment variable, not machine-level, so no admin rights
# are needed).
$userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
$pathEntries = $userPath -split ";" | Where-Object { $_ -ne "" }
if ($pathEntries -notcontains $InstallDir) {
    Write-Step "Adding $InstallDir to the user PATH"
    $newPath = if ($userPath) { "$userPath;$InstallDir" } else { $InstallDir }
    [System.Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $pathUpdated = $true
} else {
    $pathUpdated = $false
}

# Make it usable in the current PowerShell window right away, without
# waiting for a new terminal session.
if ($env:Path -split ";" -notcontains $InstallDir) {
    $env:Path = "$env:Path;$InstallDir"
}

Write-Host ""
Write-Host "Mimir installed successfully!" -ForegroundColor Green
& $ExePath --version

if ($pathUpdated) {
    Write-Host ""
    Write-Host "Note: PATH was just updated. New terminal windows will pick it up automatically; this window can already use the mimir command." -ForegroundColor Yellow
}

# Check for Git for Windows (Git Bash), recommended for Mimir's shell tool.
$gitBashFound = $false
$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if ($gitCmd) {
    try {
        $execPath = (& $gitCmd.Source --exec-path 2>$null | Select-Object -First 1)
        if ($execPath) {
            $dir = Split-Path -Parent $execPath.Trim()
            while ($dir) {
                if (Test-Path (Join-Path $dir "bin\bash.exe")) {
                    $gitBashFound = $true
                    break
                }
                $parent = Split-Path -Parent $dir
                if ($parent -eq $dir) { break }
                $dir = $parent
            }
        }
    } catch {
        # Ignore errors probing git; fall through to standard install paths.
    }
}
if (-not $gitBashFound) {
    $gitCandidates = @(
        "C:\Program Files\Git\bin\bash.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Git\bin\bash.exe")
    )
    if (${env:ProgramFiles(x86)}) {
        $gitCandidates += (Join-Path ${env:ProgramFiles(x86)} "Git\bin\bash.exe")
    }
    foreach ($cand in $gitCandidates) {
        if ($cand -and (Test-Path $cand)) {
            $gitBashFound = $true
            break
        }
    }
}
if (-not $gitBashFound) {
    Write-Host ""
    Write-Host "Tip: Git for Windows (Git Bash) was not detected. Mimir's shell tool will fall back to PowerShell." -ForegroundColor Yellow
    Write-Host "For the best experience, install Git for Windows:" -ForegroundColor Yellow
    Write-Host "  winget install Git.Git"
}

Write-Host ""
Write-Host "Run 'mimir' to get started -- first run will walk you through setup."
