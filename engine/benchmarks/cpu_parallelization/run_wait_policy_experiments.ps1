param(
    [string]$Model = "C:\Users\ASUS\AppData\Roaming\brahma-desk\models\Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    [string]$BuildDirectory = "",
    [string]$OutputDirectory = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $BuildDirectory) { $BuildDirectory = Join-Path $repoRoot "build_cpu_diag\Release" }
if (-not $OutputDirectory) {
    $run = Get-ChildItem (Join-Path $PSScriptRoot "runs") -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $OutputDirectory = Join-Path $run.FullName "wait_policy"
}
$BuildDirectory = (Resolve-Path $BuildDirectory).Path
$Model = (Resolve-Path $Model).Path
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$OutputDirectory = (Resolve-Path $OutputDirectory).Path

$cases = @(
    @{ id = "baseline_t4"; exe = "BhramaEngineCpuDiagnosticsLegacy.exe"; threads = 4 },
    @{ id = "baseline_t8"; exe = "BhramaEngineCpuDiagnosticsLegacy.exe"; threads = 8 },
    @{ id = "no_caller_yield_t4"; exe = "BhramaEngineCpuDiagnosticsNoYield.exe"; threads = 4 },
    @{ id = "no_caller_yield_t8"; exe = "BhramaEngineCpuDiagnosticsNoYield.exe"; threads = 8 },
    @{ id = "no_worker_sleep_t4"; exe = "BhramaEngineCpuDiagnosticsNoSleep.exe"; threads = 4 },
    @{ id = "no_worker_sleep_t8"; exe = "BhramaEngineCpuDiagnosticsNoSleep.exe"; threads = 8 },
    @{ id = "atomic_wait_t4"; exe = "BhramaEngineCpuDiagnosticsAtomicWait.exe"; threads = 4 },
    @{ id = "atomic_wait_t8"; exe = "BhramaEngineCpuDiagnosticsAtomicWait.exe"; threads = 8 }
)
$rows = [System.Collections.Generic.List[object]]::new()
foreach ($case in $cases) {
    $exe = Join-Path $BuildDirectory $case.exe
    $args = @("-m", $Model, "-t", "$($case.threads)", "-c", "512", "-ngl", "0",
              "--load-mode", "cpu", "--attention-backend", "cpu", "--cpu-kernel-bench",
              "--cpu-bench-repetitions", "9", "--cpu-bench-iterations", "3")
    $logPath = Join-Path $OutputDirectory "$($case.id).log"
    $stdoutPath = Join-Path $OutputDirectory "$($case.id).stdout.txt"
    $stderrPath = Join-Path $OutputDirectory "$($case.id).stderr.txt"
    $quotedArgs = foreach ($arg in $args) {
        if ($arg -match '[\s"]') { '"' + $arg.Replace('"', '\"') + '"' } else { $arg }
    }
    $process = Start-Process -FilePath $exe -ArgumentList ($quotedArgs -join ' ') -PassThru `
        -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    $process.WaitForExit()
    $process.Refresh()
    $exitCode = $process.ExitCode
    $lines = @((Get-Content -LiteralPath $stdoutPath) + (Get-Content -LiteralPath $stderrPath))
    [IO.File]::WriteAllLines($logPath, $lines, [Text.UTF8Encoding]::new($false))
    $kernelLine = $lines | Where-Object { $_.StartsWith("CPU_KERNEL_BENCH ") } | Select-Object -Last 1
    $diagLine = $lines | Where-Object { $_.StartsWith("CPU_DIAGNOSTICS ") } | Select-Object -Last 1
    if (-not $kernelLine -or -not $diagLine) { throw "Missing diagnostic output for $($case.id); see $logPath" }
    $kernel = $kernelLine.Substring("CPU_KERNEL_BENCH ".Length) | ConvertFrom-Json
    $diag = $diagLine.Substring("CPU_DIAGNOSTICS ".Length) | ConvertFrom-Json
    $rows.Add([pscustomobject]@{
        case_id = $case.id
        threads = $case.threads
        wait_policy = if ($case.id.StartsWith("no_caller")) { "no caller yield" } elseif ($case.id.StartsWith("no_worker")) { "no worker sleep" } else { "baseline" }
        exit_code = $exitCode
        median_ms = $kernel.median_ms
        mean_ms = $kernel.mean_ms
        samples_ms = ($kernel.samples_ms_per_gemv -join ";")
        max_abs_diff = $kernel.max_abs_diff_vs_other_kernel
        max_concurrent_pool_tasks = $diag.max_concurrent_pool_tasks
        caller_sync_wait_ms = $diag.caller_sync_wait_ms
        pool_dispatch_wall_ms = $diag.pool_dispatch_wall_ms
        caller_work_ms = $diag.caller_work_ms
        worker_work_ms_total = $diag.worker_work_ms_total
        worker_idle_wait_ms_total = $diag.worker_idle_wait_ms_total
        worker_idle_sleeps_total = $diag.worker_idle_sleeps_total
        request_process_cpu_util_pct = $diag.request_process_cpu_util_pct
        workers_json = ($diag.workers | ConvertTo-Json -Compress -Depth 5)
        log_file = $logPath
    })
    Write-Host ("{0}: exit={1}; median={2:N3}ms; sync wait={3:N1}ms" -f $case.id, $exitCode, $kernel.median_ms, $diag.caller_sync_wait_ms)
}
$rows | Export-Csv -LiteralPath (Join-Path $OutputDirectory "results.csv") -NoTypeInformation -Encoding UTF8
Write-Host "Saved wait-policy comparison: $OutputDirectory"
