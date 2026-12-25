# Package the upstream CPU command-line tool and its notices, without its HTTP server.
$ErrorActionPreference = 'Stop'
$build = Join-Path (Split-Path -Parent $PSScriptRoot) 'build'
$archive = Join-Path $build 'sd111.zip'
$hash = 'fa991190195da788f873747ce691e61029372ced8bcf40a34dc7dacce32826bc'
$url = 'https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1260-4aaf34b/sd-master-4aaf34b-bin-win-cpu-x64.zip'
if (!(Test-Path -LiteralPath $archive)) {
    $client = New-Object System.Net.WebClient
    try { $client.DownloadFile($url, $archive) } finally { $client.Dispose() }
}
$sha = [Security.Cryptography.SHA256]::Create()
$stream = [IO.File]::OpenRead($archive)
try { $actual = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
finally { $stream.Dispose(); $sha.Dispose() }
if ($actual -ne $hash) { throw 'Diffusion runtime checksum mismatch' }
New-Item -ItemType Directory -Force -Path (Join-Path $build "sd111") | Out-Null
& tar.exe -xf $archive -C $build/sd111
if ($LASTEXITCODE) { throw 'Diffusion extraction failed' }
