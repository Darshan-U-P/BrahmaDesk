$ErrorActionPreference = "Stop"
$desktop = Split-Path -Parent $PSScriptRoot
$engine = (Resolve-Path (Join-Path $desktop "..\engine")).Path
$build = Join-Path $engine "build\phase14_cuda"
cmake -S $engine -B $build -A x64
if ($LASTEXITCODE -or !(Select-String -Path "$build\CMakeCache.txt" -Pattern '^CMAKE_CUDA_COMPILER:[^=]+=.+nvcc.exe$')) {
    throw "The Windows Early Access release requires a CUDA-enabled engine build."
}
cmake --build $build --config Release --target BhramaEngine
if ($LASTEXITCODE) { throw "Native build failed" }
$dest = Join-Path $desktop "build\native"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item -LiteralPath "$build\Release\BhramaEngine.exe" -Destination $dest
$crt = Get-Item "$env:ProgramFiles\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT" |
    Sort-Object FullName -Descending | Select-Object -First 1
if (!$crt) { throw "Visual C++ x64 redistributable files missing" }
foreach ($name in "msvcp140.dll","msvcp140_atomic_wait.dll","vcruntime140.dll","vcruntime140_1.dll") {
    Copy-Item -LiteralPath (Join-Path $crt.FullName $name) -Destination $dest
}
