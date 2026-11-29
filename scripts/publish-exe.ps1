[CmdletBinding()]
param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release'
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$dotnetExecutable = (Get-Command dotnet -ErrorAction SilentlyContinue).Source
if (-not $dotnetExecutable) {
    $candidates = @(
        'C:\Program Files\dotnet\dotnet.exe',
        (Join-Path $env:USERPROFILE '.dotnet\dotnet.exe')
    )
    $dotnetExecutable = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not (Test-Path -LiteralPath $dotnetExecutable)) {
    throw 'SDK .NET introuvable. Exécutez scripts\bootstrap.ps1.'
}

$projectPath = Join-Path $repositoryRoot 'src\MouseMotionLab.Capture\MouseMotionLab.Capture.csproj'
$stagingDir = Join-Path $repositoryRoot "src\MouseMotionLab.Capture\bin\$Configuration\publish-win-x64"
$targetExe = Join-Path $repositoryRoot 'MouseMotionLab.exe'

$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
& $dotnetExecutable publish $projectPath `
    --configuration $Configuration `
    --runtime win-x64 `
    --self-contained true `
    -p:PublishSingleFile=true `
    -p:IncludeNativeLibrariesForSelfExtract=true `
    -p:EnableCompressionInSingleFile=true `
    -p:DebugType=none `
    -p:DebugSymbols=false `
    --output $stagingDir

if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish a échoué avec le code $LASTEXITCODE."
}

$publishedExe = Join-Path $stagingDir 'MouseMotionLab.exe'
if (-not (Test-Path -LiteralPath $publishedExe)) {
    throw "Exécutable généré introuvable : $publishedExe"
}

try {
    Copy-Item -LiteralPath $publishedExe -Destination $targetExe -Force
}
catch {
    throw "Impossible de mettre à jour MouseMotionLab.exe (fermez l’application si elle est en cours d’exécution) : $($_.Exception.Message)"
}

$sizeMb = [Math]::Round((Get-Item -LiteralPath $targetExe).Length / 1MB, 1)
Write-Host "Exécutable prêt : $targetExe ($sizeMb Mo)" -ForegroundColor Green
