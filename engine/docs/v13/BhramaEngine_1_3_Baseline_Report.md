# 1.3 baseline

The unchanged comparison executables ran against Qwen3-30B-A3B Q4_K_M on the i7-11800H and RTX 3050 Ti laptop. The input was 15 tokens with 8 generated and six CPU threads. Each row follows a warm-up pair. One measured pair per configuration provides a reproduction check. Developer compilation overlapped parts of this check. Use the raw logs for timing variability.

| Placement | Historical native | Fresh native | Fresh llama.cpp | Native prompt tok/s | Native peak RSS MiB | Logical GiB | Device reads GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3072 MiB | 0.52 | 0.54 | 16.43 | 0.59 | 1488 | 9.53 | 0.21 |
| 2048 MiB | 0.47 | 0.47 | 15.08 | 0.57 | 1300 | 12.21 | 0.05 |
| CPU | 0.53 | 0.55 | 11.72 | 0.58 | 1595 | 32.90 | 0.14 |

Rates in the first three data columns are decode tok/s. Device reads cover the entire disk. The model hash, program hashes, orders and hardware samples are in [the control run](../../benchmarks/llamacpp_comparison/results/20261223_231133_706263/manifest.json). The original full run stopped after six maximum-GPU pairs. Its longer prompt and 64-token generation remain separate. Historical numbers used slightly different first-token boundaries, described in the [map](Architecture_Map.md).

## FlashWeight 1.2 reproduction

The separate five-input, six-generated CLI run used 2048 MiB, a 512 MiB host cache, 8 MiB staging and no FlashKV. Full mode produced 5 / 9.91811 = 0.504 tok/s versus the historical 0.568. GPU hits 4,853, misses 6,667, evictions 4,406 and 6.065 GiB logical delivery reproduced closely. The event dependency gap was 2,196 ms versus the earlier 1,457 ms. Residency mode delivered 0.547 tok/s in the same smoke check. See [raw controls](../../benchmarks/v13/fw12.jsonl). A single sample does not establish a ranking.
