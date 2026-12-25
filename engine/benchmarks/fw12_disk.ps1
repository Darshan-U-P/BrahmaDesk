param([string]$Drive="D",[string]$StopFile,[string]$Output)
$ErrorActionPreference="Stop"
try {
    $number=(Get-Partition -DriveLetter $Drive | Get-Disk).Number
    $paths=(Get-Counter -ListSet PhysicalDisk).PathsWithInstances
    $counter=$paths | Where-Object {$_.StartsWith("\PhysicalDisk($number ") -and $_ -like '*\Disk Read Bytes/sec'} | Select-Object -First 1
    if (!$counter) {throw "Physical disk counter unavailable"}
    @{counter=$counter;status="available";scope="whole physical disk"} | ConvertTo-Json -Compress | Set-Content "$Output.meta"
    Get-Counter -Counter $counter -SampleInterval 1 -MaxSamples 86400 | ForEach-Object {
        $sample=$_.CounterSamples[0]
        @{time=$_.Timestamp.ToUniversalTime().ToString("o");rate=$sample.CookedValue;status=$sample.Status} |
            ConvertTo-Json -Compress | Add-Content $Output
        if (Test-Path -LiteralPath $StopFile) {break}
    }
} catch {
    @{status="unavailable";error=$_.Exception.Message} | ConvertTo-Json -Compress | Set-Content "$Output.meta"
}
