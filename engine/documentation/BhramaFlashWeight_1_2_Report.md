# BhramaFlashWeight 1.2 validation

## Real checkpoint

Qwen3-30B-A3B Q4_K_M, 18,632,184,480 bytes. SHA-256 a015794bfb1d69cb03dbb86b185fb2b9b339f757df5f8f9dd9ebdab8f6ed5d32. Native CUDA hybrid on an RTX 3050 Ti Laptop GPU, i7-11800H, 32 GB RAM. Six output tokens, five input tokens, six CPU threads, 2,048 MiB GPU weight budget, 512 MiB host cache, 8 MiB staging. FlashKV disabled. Three randomized pairs, seed 1200 plus round. No warm-up exclusion. Both binaries used the same weights and flags. All six runs and the native CPU reference matched token IDs and text. CPU reference in [raw evidence](../benchmarks/fw12_cpu_reference.txt).

## Paired full-mode comparison

Control uses 1.1 host admission with the new instrumentation. Candidate streams directly when host hits remain below 1 in 32 requests after 64 trials, probing every 64th request. GPU residency policy is unchanged. Each value below is the median of three per-run measurements. Percentiles are bounded histogram upper edges, with 16 bins per doubling of 1 + milliseconds / 0.001.

| Metric | Control | 1.2 |
|---|---:|---:|
| Decode tokens/s | 0.493 | 0.568 |
| Wall seconds | 20.047 | 18.100 |
| File read p50 ms | 0.692 | 0.663 |
| File read p95 ms | 1.023 | 0.980 |
| I/O queue p95 ms | 0.039 | 0.039 |
| Staging wait p95 ms | 0.003 | 0.019 |
| Expert service p50 ms | 3.157 | 2.655 |
| Expert service p95 ms | 6.316 | 5.311 |
| Expert projection load submission p95 ms | 2.232 | 1.721 |
| Host hits | 0.000 | 0.000 |
| Host misses | 6,667.000 | 167.000 |
| Host evictions | 6,099.000 | 0.000 |
| Host admission bypasses | 0.000 | 6,500.000 |
| GPU hits | 4,853.000 | 4,853.000 |
| GPU misses | 6,667.000 | 6,667.000 |
| GPU evictions | 4,406.000 | 4,406.000 |
| H2D event time ms | 1,789.370 | 1,567.800 |
| Compute-stream weight dependency gap ms | 1,664.100 | 1,456.670 |
| Adjacent transfer/compute overlap ms | 0.000 | 0.000 |
| GPU hit % | 42.127 | 42.127 |
| Logical read GiB | 6.068 | 6.064 |
| GPU upload GiB | 5.931 | 5.931 |

Paired throughput changes were +19.26%, +15.18%, +15.79%. Three pairs provide limited evidence and operating conditions were uncontrolled.

## Physical disk and measurement limits

Windows unbuffered random file reads used 256 distinct 1 MiB aligned offsets, with a fixed seed and a single synchronous reader. The read syscall median was 0.524 ms and p95 was 0.933 ms. This is a separate probe. Device/controller caches may serve reads. [Raw samples](../benchmarks/fw12_qwen3_direct_read.json).

The inference file-read histogram includes operating-system cache hits. Logical bytes and repeated ranges describe application requests. The repeated-range tracker retains up to 8,192 distinct ranges. It cannot identify repeated physical reads. The Windows PhysicalDisk counter samples whole-device read rates once per second for the NVMe device containing C: and D:. It includes other processes and both volumes. Raw samples are retained in the paired JSONL. Per-file physical bytes and repeated physical read counts are unavailable without additional I/O tracing.

The CUDA weight dependency gap is the elapsed compute-stream interval around the H2D dependency. It includes scheduling and event overhead. It is a proxy for time blocked on weights, and does not measure whole-GPU idle time. CUDA overlap is an adjacent event-interval estimate. Expert service includes input upload, projections, activation and result download. Projection load submission includes reading and enqueueing on misses, and may finish before DMA completes. Staging wait includes the host lease check. Timing sums can overlap.

## Validation and reproduction

CPU Release 20/20 CTest and CUDA Release 23/23 CTest passed. The checkpoint fits within the machine’s 32 GB of RAM. The test does not establish operation beyond physical RAM. No real checkpoint was deleted.

Run from the engine root after building the CPU and CUDA Release targets. The original control was the instrumented pre-admission build. The current CLI exposes --weight-host-admission always for the same policy and adaptive for the candidate. Use fresh output filenames.

```powershell
python benchmarks/fw12_run.py --model D:/model/Qwen_Qwen3-30B-A3B-Q4_K_M.gguf --output benchmarks/repeat.jsonl --compare-admission --tokens 6 --rounds 3 --vram 2048 --ram 512 --disk
python benchmarks/fw12_direct_read.py --model D:/model/Qwen_Qwen3-30B-A3B-Q4_K_M.gguf --output benchmarks/repeat-direct.json
python benchmarks/fw12_summary.py benchmarks/repeat.jsonl
```

Raw inference records are in [paired runs](../benchmarks/fw12_qwen3_paired.jsonl) and [initial residency/full runs](../benchmarks/fw12_qwen3_final.jsonl). Each includes the executable command, output, diagnostic counters and disk samples. The first attempted Qwen2.5 streaming run was rejected by the existing hybrid architecture check. The supported Llama dense smoke run passed.
