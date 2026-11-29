[CmdletBinding()]
param(
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$exePath = Join-Path $repositoryRoot 'MouseMotionLab.exe'

if ($Rebuild -or -not (Test-Path -LiteralPath $exePath)) {
    & (Join-Path $PSScriptRoot 'publish-exe.ps1') -Configuration Release
}

Start-Process -FilePath $exePath -WorkingDirectory $repositoryRoot
