<#
.SYNOPSIS
    Mimir 一行命令安装脚本（Windows / PowerShell）。

.DESCRIPTION
    从 GitHub Releases 下载最新的单文件可执行程序 mimir-windows-x64.exe，
    放到用户目录下并加入 PATH，不需要预先安装 Python / pipx / uv。

    用法（一行命令，对应 README 里 Claude Code 风格的安装方式）：
        irm https://raw.githubusercontent.com/Noah3021/Mimir/main/install.ps1 | iex

    也可以先下载到本地再手动运行：
        .\install.ps1
        .\install.ps1 -Version v0.3.0   # 安装指定版本，而不是 latest
#>

param(
    # 默认装最新版；传 -Version v0.3.0 这样的 tag 可以装指定版本。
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

# PowerShell 5.1（Windows 自带版本）默认可能不启用 TLS 1.2，GitHub 要求 TLS 1.2+。
try {
    [System.Net.ServicePointManager]::SecurityProtocol = `
        [System.Net.ServicePointManager]::SecurityProtocol -bor [System.Net.SecurityProtocolType]::Tls12
} catch {
    # 新版 PowerShell（.NET 更新）没有这个枚举值也没关系，默认就支持 TLS 1.2+
}

if ($Version -eq "latest") {
    $downloadUrl = "https://github.com/$RepoOwner/$RepoName/releases/latest/download/$AssetName"
} else {
    $downloadUrl = "https://github.com/$RepoOwner/$RepoName/releases/download/$Version/$AssetName"
}

Write-Step "下载 $AssetName（$Version）"
Write-Host "  来源：$downloadUrl"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$tmpFile = Join-Path $InstallDir "mimir.exe.download"
try {
    Invoke-WebRequest -Uri $downloadUrl -OutFile $tmpFile -UseBasicParsing
} catch {
    Remove-Item -Force -ErrorAction SilentlyContinue $tmpFile
    Write-Host "下载失败：$($_.Exception.Message)" -ForegroundColor Red
    Write-Host "请检查网络，或确认 Release 里确实有 $AssetName 这个文件：" -ForegroundColor Yellow
    Write-Host "  https://github.com/$RepoOwner/$RepoName/releases"
    exit 1
}

# 下载完成后再覆盖旧的 mimir.exe，避免下载中途失败时把旧版本弄坏。
if (Test-Path $ExePath) {
    Remove-Item -Force $ExePath
}
Move-Item -Force $tmpFile $ExePath

Write-Step "已安装到 $ExePath"

# 把安装目录加入当前用户的 PATH（持久化到用户环境变量，不是系统级，不需要管理员权限）。
$userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
$pathEntries = $userPath -split ";" | Where-Object { $_ -ne "" }
if ($pathEntries -notcontains $InstallDir) {
    Write-Step "把 $InstallDir 加入用户 PATH"
    $newPath = if ($userPath) { "$userPath;$InstallDir" } else { $InstallDir }
    [System.Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $pathUpdated = $true
} else {
    $pathUpdated = $false
}

# 让当前这个 PowerShell 窗口立刻能用（不用等重开终端）。
if ($env:Path -split ";" -notcontains $InstallDir) {
    $env:Path = "$env:Path;$InstallDir"
}

Write-Host ""
Write-Host "Mimir 安装完成！" -ForegroundColor Green
& $ExePath --version

if ($pathUpdated) {
    Write-Host ""
    Write-Host "注意：PATH 刚刚更新，新开的终端窗口才会生效；当前窗口已经可以直接用 mimir 命令。" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "运行 mimir 开始使用，首次运行会引导你完成配置。"
