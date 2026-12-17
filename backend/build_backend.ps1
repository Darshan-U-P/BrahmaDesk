
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$PyInstaller = Join-Path $PSScriptRoot ".venv\Scripts\pyinstaller.exe"

if (-not (Test-Path $Python)) {
    py -3.12 -m venv .venv
}

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip."
}

& $Python -m pip install -r .\requirements.txt pyinstaller
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install backend dependencies."
}

& $Python -m PyInstaller `
    --noconfirm `
    --clean `
    --onefile `
    --name brahma-backend `
    --paths $PSScriptRoot `
    --collect-submodules app `
    --collect-all uvicorn `
    --collect-all fastapi `
    --collect-all starlette `
    --collect-all pydantic `
    --collect-all httpx `
    --hidden-import app.main `
    ".\run_backend.py"

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

$Exe = Join-Path $PSScriptRoot "dist\brahma-backend.exe"
if (-not (Test-Path $Exe)) {
    throw "Backend executable was not created."
}

Write-Host "Backend built: $Exe" -ForegroundColor Green
