param(
    [string]$Model = "C:\Users\ASUS\AppData\Roaming\brahma-desk\models\Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    [string]$BuildDirectory = "",
    [string]$OutputDirectory = "",
    [int]$KernelRepetitions = 7,
    [int]$KernelIterations = 3,
    [int]$InferenceRepetitions = 1,
    [int]$InferenceTokens = 16
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $BuildDirectory) { $BuildDirectory = Join-Path $repoRoot "build_cpu_diag\Release" }
if (-not $OutputDirectory) {
    $stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
    $OutputDirectory = Join-Path $PSScriptRoot ("runs\" + $stamp)
}
$BuildDirectory = (Resolve-Path $BuildDirectory).Path
$Model = (Resolve-Path $Model).Path
$engineAvx = Join-Path $BuildDirectory "BhramaEngineCpuDiagnostics.exe"
$engineScalar = Join-Path $BuildDirectory "BhramaEngineCpuScalarDiagnostics.exe"
if (-not (Test-Path -LiteralPath $engineAvx)) { throw "Missing diagnostic engine: $engineAvx" }
if (-not (Test-Path -LiteralPath $engineScalar)) { throw "Missing scalar diagnostic engine: $engineScalar" }
if (-not (Test-Path -LiteralPath $Model)) { throw "Missing model: $Model" }

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$OutputDirectory = (Resolve-Path $OutputDirectory).Path
$rawDirectory = Join-Path $OutputDirectory "raw"
New-Item -ItemType Directory -Force -Path $rawDirectory | Out-Null
$counterRows = [System.Collections.Generic.List[object]]::new()
$resultRows = [System.Collections.Generic.List[object]]::new()
$logicalProcessors = [Environment]::ProcessorCount
$prompt = "Please explain in a detailed, orderly way how a computer executes a program, from loading instructions through arithmetic, branching, and memory access. Use concrete steps and continue the explanation until it is complete."

function Invoke-DiagnosticCase {
    param(
        [string]$CaseId,
        [string]$Executable,
        [int]$Threads,
        [ValidateSet("kernel", "inference")][string]$Mode,
        [bool]$ForceScalar = $false,
        [int]$Repetitions = 1
    )

    $arguments = @(
        "-m", $Model, "-t", "$Threads", "-c", "512", "-ngl", "0",
        "--load-mode", "cpu", "--attention-backend", "cpu"
    )
    if ($Mode -eq "kernel") {
        $arguments += @("--cpu-kernel-bench", "--cpu-bench-repetitions", "$KernelRepetitions",
                        "--cpu-bench-iterations", "$KernelIterations")
        if ($ForceScalar) { $arguments += "--cpu-force-scalar" }
    } else {
        $arguments += @("--cpu-diagnostics", "-n", "$InferenceTokens", "-p", $prompt)
    }

    for ($rep = 1; $rep -le $Repetitions; $rep++) {
        $runKey = if ($Mode -eq "kernel") { $CaseId } else { "${CaseId}_r$('{0:D2}' -f $rep)" }
        $stdoutPath = Join-Path $rawDirectory "$runKey.stdout.txt"
        $stderrPath = Join-Path $rawDirectory "$runKey.stderr.txt"
        $counterPath = Join-Path $rawDirectory "$runKey.counters.csv"
        $quotedArgs = foreach ($arg in $arguments) {
            if ($arg -match '[\s"]') { '"' + $arg.Replace('"', '\"') + '"' } else { $arg }
        }
        $process = Start-Process -FilePath $Executable -ArgumentList ($quotedArgs -join ' ') -PassThru `
            -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath

        $counterSamples = [System.Collections.Generic.List[object]]::new()
        $instance = $null
        for ($attempt = 0; $attempt -lt 10 -and -not $instance; $attempt++) {
            try {
                $ids = Get-Counter -Counter '\Process(*)\ID Process' -MaxSamples 1
                $match = $ids.CounterSamples | Where-Object { [int]$_.CookedValue -eq $process.Id } | Select-Object -First 1
                if ($match) { $instance = $match.InstanceName }
            } catch { Start-Sleep -Milliseconds 200 }
        }

        $counterNames = @()
        if ($instance) {
            $counterNames = @(
                "\Process($instance)\% Processor Time",
                "\Process($instance)\Working Set",
                "\Process($instance)\Working Set Peak",
                "\Processor(_Total)\% Processor Time",
                "\Memory\Available MBytes"
            )
        }
        $deadline = [DateTime]::UtcNow.AddMinutes(60)
        while (-not $process.HasExited) {
            if ([DateTime]::UtcNow -gt $deadline) {
                Stop-Process -Id $process.Id -Force
                throw "Timed out: $runKey"
            }
            if ($counterNames.Count -gt 0) {
                try {
                    $sampleSet = Get-Counter -Counter $counterNames -MaxSamples 1
                    $values = @{}
                    foreach ($sample in $sampleSet.CounterSamples) {
                        if ($sample.Path -match '\\% Processor Time$' -and $sample.Path -match '\\Process\(') { $values.process_cpu_pct = [double]$sample.CookedValue }
                        elseif ($sample.Path -match '\\Working Set Peak$') { $values.process_peak_working_set_bytes = [double]$sample.CookedValue }
                        elseif ($sample.Path -match '\\Working Set$') { $values.process_working_set_bytes = [double]$sample.CookedValue }
                        elseif ($sample.Path -match '\\Processor\(_Total\)\\% Processor Time$') { $values.host_cpu_pct = [double]$sample.CookedValue }
                        elseif ($sample.Path -match '\\Available MBytes$') { $values.available_memory_mb = [double]$sample.CookedValue }
                    }
                    $process.Refresh()
                    $threadCount = try { $process.Threads.Count } catch { $null }
                    $counterSamples.Add([pscustomobject]@{
                        timestamp_utc = [DateTime]::UtcNow.ToString("o")
                        process_id = $process.Id
                        process_threads = $threadCount
                        process_cpu_pct = $values.process_cpu_pct
                        process_working_set_bytes = $values.process_working_set_bytes
                        process_peak_working_set_bytes = $values.process_peak_working_set_bytes
                        host_cpu_pct = $values.host_cpu_pct
                        available_memory_mb = $values.available_memory_mb
                    })
                } catch {
                    $counterSamples.Add([pscustomobject]@{ timestamp_utc = [DateTime]::UtcNow.ToString("o"); error = $_.Exception.Message })
                }
            } else {
                Start-Sleep -Milliseconds 500
            }
        }
        $process.WaitForExit()
        $process.Refresh()
        $counterSamples | Export-Csv -LiteralPath $counterPath -NoTypeInformation -Encoding UTF8
        foreach ($sample in $counterSamples) { $counterRows.Add($sample) }

        $stderrLines = if (Test-Path $stderrPath) { Get-Content -LiteralPath $stderrPath } else { @() }
        $kernelLine = $stderrLines | Where-Object { $_.StartsWith("CPU_KERNEL_BENCH ") } | Select-Object -Last 1
        $diagLine = $stderrLines | Where-Object { $_.StartsWith("CPU_DIAGNOSTICS ") } | Select-Object -Last 1
        $kernelData = if ($kernelLine) { $kernelLine.Substring("CPU_KERNEL_BENCH ".Length) | ConvertFrom-Json } else { $null }
        $diagData = if ($diagLine) { $diagLine.Substring("CPU_DIAGNOSTICS ".Length) | ConvertFrom-Json } else { $null }
        $resultRows.Add([pscustomobject]@{
            case_id = $runKey
            mode = $Mode
            repetition = $rep
            requested_threads = $Threads
            scalar_kernel = $ForceScalar
            exit_code = $process.ExitCode
            kernel_tensor = if ($kernelData) { $kernelData.tensor } else { $null }
            ggml_type = if ($kernelData) { $kernelData.ggml_type } else { $null }
            rows = if ($kernelData) { $kernelData.rows } else { $null }
            cols = if ($kernelData) { $kernelData.cols } else { $null }
            kernel_mean_ms = if ($kernelData) { $kernelData.mean_ms } else { $null }
            kernel_median_ms = if ($kernelData) { $kernelData.median_ms } else { $null }
            kernel_samples_ms = if ($kernelData) { ($kernelData.samples_ms_per_gemv -join ';') } else { $null }
            max_abs_diff = if ($kernelData) { $kernelData.max_abs_diff_vs_other_kernel } else { $null }
            rms_diff = if ($kernelData) { $kernelData.rms_diff_vs_other_kernel } else { $null }
            actual_pool_size = if ($diagData) { $diagData.pool_size_after_resize } else { $null }
            max_concurrent_pool_tasks = if ($diagData) { $diagData.max_concurrent_pool_tasks } else { $null }
            gemv_calls = if ($diagData) { $diagData.gemv_calls } else { $null }
            gemv_wall_ms = if ($diagData) { $diagData.gemv_wall_ms } else { $null }
            attention_calls = if ($diagData) { $diagData.attention_calls } else { $null }
            attention_wall_ms = if ($diagData) { $diagData.attention_wall_ms } else { $null }
            request_wall_ms = if ($diagData) { $diagData.request_wall_ms } else { $null }
            request_process_cpu_ms = if ($diagData) { $diagData.request_process_cpu_ms } else { $null }
            request_process_cpu_util_pct = if ($diagData) { $diagData.request_process_cpu_util_pct } else { $null }
            pool_dispatches = if ($diagData) { $diagData.pool_dispatches } else { $null }
            pool_dispatch_wall_ms = if ($diagData) { $diagData.pool_dispatch_wall_ms } else { $null }
            caller_work_ms = if ($diagData) { $diagData.caller_work_ms } else { $null }
            caller_sync_wait_ms = if ($diagData) { $diagData.caller_sync_wait_ms } else { $null }
            worker_tasks_total = if ($diagData) { $diagData.worker_tasks_total } else { $null }
            worker_work_ms_total = if ($diagData) { $diagData.worker_work_ms_total } else { $null }
            worker_idle_wait_ms_total = if ($diagData) { $diagData.worker_idle_wait_ms_total } else { $null }
            invalid_partitions_total = if ($diagData) { $diagData.invalid_partitions_total } else { $null }
            workers_json = if ($diagData) { ($diagData.workers | ConvertTo-Json -Compress -Depth 5) } else { $null }
            stdout_file = $stdoutPath
            stderr_file = $stderrPath
            counters_file = $counterPath
        })
        Write-Host ("{0}: exit={1}; kernel={2} ms; GEMV={3} ms; attention={4} ms; pool={5}/{6}" -f `
            $runKey, $process.ExitCode, $resultRows[$resultRows.Count - 1].kernel_median_ms,
            $resultRows[$resultRows.Count - 1].gemv_wall_ms, $resultRows[$resultRows.Count - 1].attention_wall_ms,
            $resultRows[$resultRows.Count - 1].max_concurrent_pool_tasks, $resultRows[$resultRows.Count - 1].actual_pool_size)
    }
}

$kernelCases = @(
    @{ id = "gemv_scalar_t1"; exe = $engineScalar; threads = 1; scalar = $true },
    @{ id = "gemv_avx2_t1"; exe = $engineAvx; threads = 1; scalar = $false },
    @{ id = "gemv_avx2_t2"; exe = $engineAvx; threads = 2; scalar = $false },
    @{ id = "gemv_avx2_t4"; exe = $engineAvx; threads = 4; scalar = $false },
    @{ id = "gemv_avx2_t8"; exe = $engineAvx; threads = 8; scalar = $false }
)
foreach ($case in $kernelCases) {
    Invoke-DiagnosticCase -CaseId $case.id -Executable $case.exe -Threads $case.threads `
        -Mode kernel -ForceScalar $case.scalar -Repetitions 1
}

foreach ($threads in @(1, 2, 4, 8, 12, 16)) {
    Invoke-DiagnosticCase -CaseId "inference_t$('{0:D2}' -f $threads)" -Executable $engineAvx `
        -Threads $threads -Mode inference -Repetitions $InferenceRepetitions
}

$resultRows | Export-Csv -LiteralPath (Join-Path $OutputDirectory "results.csv") -NoTypeInformation -Encoding UTF8
$counterRows | Export-Csv -LiteralPath (Join-Path $OutputDirectory "counter_samples.csv") -NoTypeInformation -Encoding UTF8
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$power = (powercfg /getactivescheme 2>&1 | Out-String).Trim()
$metadata = [pscustomobject]@{
    run_id = Split-Path $OutputDirectory -Leaf
    model = $Model
    model_bytes = (Get-Item -LiteralPath $Model).Length
    cpu = $cpu.Name
    logical_processors = $logicalProcessors
    power_scheme = $power
    kernel_repetitions = $KernelRepetitions
    kernel_iterations_per_repetition = $KernelIterations
    inference_repetitions = $InferenceRepetitions
    inference_tokens = $InferenceTokens
    cpu_only_args = "-ngl 0 --load-mode cpu --attention-backend cpu"
    memory_bandwidth_counter_collected = $false
    results = $resultRows
}
$metadata | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $OutputDirectory "summary.json") -Encoding UTF8
Write-Host "Saved investigation data: $OutputDirectory"
