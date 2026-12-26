$ErrorActionPreference = "Stop"
$desktop = Split-Path -Parent $PSScriptRoot
$engine = (Resolve-Path (Join-Path $desktop "..\engine")).Path
$version = (Get-Content -Raw -LiteralPath "$desktop\package.json" | ConvertFrom-Json).bhramaEngineVersion
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw "Missing engine version in desktop/package.json" }
$build = Join-Path $engine "build\desk-$version-cuda"
foreach ($source in "BhramaEngine_cuda", "backends\cuda\attention", "backends\cuda\kv_transfer") {
    foreach ($ext in "cu","cuh") {
        if (!(Test-Path -LiteralPath "$engine\$source.$ext" -PathType Leaf)) { throw "Missing CUDA source $source.$ext" }
    }
}
cmake -S $engine -B $build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_RUNTIME_LIBRARY=Static
if ($LASTEXITCODE -or !(Select-String -Path "$build\CMakeCache.txt" -Pattern '^CMAKE_CUDA_COMPILER:[^=]+=.+nvcc.exe$')) {
    throw "The Windows Early Access release requires a CUDA-enabled engine build."
}
cmake --build $build --config Release --target BhramaEngine --parallel 4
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
$reported = & "$dest\BhramaEngine.exe" --version
if ($LASTEXITCODE -or $reported -ne "BhramaEngine v$version (native-cpp20+avx2+cuda+cache)") {
    throw "Unexpected staged native runtime for v$version : $reported"
}
Write-Host "Staged $reported from $engine"
