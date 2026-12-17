param(
    [string]$BuildType = "Release"
)

$ErrorActionPreference = "Stop"
$EngineDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $EngineDir "build"

cmake -S $EngineDir -B $BuildDir
cmake --build $BuildDir --config $BuildType

$ExePath = Join-Path $BuildDir "$BuildType\BhramaEngine.exe"
if (-not (Test-Path $ExePath)) {
    $ExePath = Join-Path $BuildDir "BhramaEngine.exe"
}
if (-not (Test-Path $ExePath)) {
    throw "BhramaEngine.exe was not produced at $ExePath"
}

$OutPath = Join-Path $EngineDir "BhramaEngine.exe"
Copy-Item -Path $ExePath -Destination $OutPath -Force
Write-Host "[BhramaEngine] Built: $OutPath"
