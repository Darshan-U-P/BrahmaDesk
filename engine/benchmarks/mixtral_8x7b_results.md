# Mixtral 8x7B Instruct v0.1 Q4_K_M on BhramaEngine

[TheBloke GGUF](https://huggingface.co/TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF/blob/main/mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf) | 26,441,533,376 bytes | SHA-256 verified 9193684683657e90707087bd1ed19fd0b277ab66358d19edeadc26d6fdec4f53. Removed after testing.

The stock phase14_cpu Release CLI with --experimental-cpu failed before generation with missing blk.0.ffn_up_exps.weight. The isolated benchmark build in build/mixtral_bench maps each selected expert to individually numbered gate, up and down matrices in the llama GGUF. It uses memory-mapped weights and native CPU routing. The grouped StreamedExperts cache and CUDA were inactive. No production changes. A synthetic numbered-expert fixture differed from the NumPy reference by at most 1.96e-7. Full model logits were not reference-validated.

## Measurements

Windows, i7-11800H, 32 GB RAM, six threads, greedy, MSVC /O2 AVX2. One three-token warmup then three fresh processes. OS file cache and power state uncontrolled. Prompt 'The capital of France is' (six input tokens including BOS), eight output tokens. All three returned 'a city that is known for its beauty'.

| Run | Map/init s | TTFT s | Prompt tok/s | Decode tok/s | Wall s | Peak working set GiB |
|---|---:|---:|---:|---:|---:|---:|
| measured1 | 0.0121 | 9.0084 | 0.6670 | 0.6444 | 22.5546 | 18.92 |
| measured2 | 0.0119 | 9.2293 | 0.6510 | 0.6279 | 23.3556 | 20.80 |
| measured3 | 0.0093 | 6.8954 | 0.8713 | 0.9662 | 17.2050 | 20.79 |
| mean | 0.0111 | 8.3777 | 0.7297 | 0.7461 | 21.0384 | 20.17 |
| median | 0.0119 | 9.0084 | 0.6670 | 0.6444 | 22.5546 | 20.79 |

TTFT starts before pool and decoder construction. Mapping leaves page reads for inference. Prompt rate covers first forward passes through first token selection. Decode uses seven intervals from token one to eight. Wall time includes process startup and exit. Working set includes file-backed pages, sampled via Windows peak counters at 50 ms intervals. Process read counters do not establish physical SSD traffic. These are short-run measurements only.

The Japan completion began with Tokyo. An instruction-formatted question about France produced Paris followed by unrelated words despite a one-word request. No claim of reliable chat quality.

[Raw timings and outputs](mixtral_8x7b_results.jsonl)
