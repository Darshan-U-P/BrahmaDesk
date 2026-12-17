# BhramaEngine execution and measurement audit

Workspace executable SHA-256 4021D226F33904CEDC115E815D5BC3CBC06B06BB417EADBEFBE31FC9237BD168. All paths below are relative to this directory. No production code changed for this audit.

## Ownership of inference

[The native loader](../../BhramaEngine.cpp#L1951) parses GGUF metadata and tensor descriptors. Only qwen2 and qwen3 are eligible. Shards, sliding-window or RoPE scaling metadata, and unrecognized weight types can trigger delegation. Malformed layouts may fail outright. Native mode fails instead of delegating. The native code runs the tokenizer, embedding lookup, normalization, dense projections, positional encoding, attention, KV storage, feed-forward, logits, sampling, output decoding and server. Actual CUDA placement depends on the load budget. Optional FlashKV features require native execution.

[Dispatch](../../BhramaEngine.cpp#L3488) hands non-native GGUF generation to [llama.cpp through the launcher](../../backends/compat/run.py#L57). This includes Gemma, Mixtral, GPT-OSS and Qwen3 MoE. The external process owns chat formatting, tokenization, all model math including expert routing, cache, generation and serving. For checkpoint directories, the Python adapter owns request handling and calls Transformers for preprocessing, weights, generate and decoding. PyTorch performs tensor operations. The default optional installations are CPU builds. No native attention, FlashKV or native MoE is mixed into those paths. Packed format support, including MXFP4, does not provide a model graph.

[Route tests](routes.json) used the workspace executable. A handcrafted two-layer F32 Qwen3 GGUF with Q/K norms, grouped heads and identical weights to a tiny Transformers model ran with the Python provider path disabled. Across eight checkpoints up to 127 tokens CPU and CUDA each matched 8/8 top choices, maximum absolute logit error 1.19e-7. The test uses predetermined token IDs and direct weight layout. It does not certify production GGUF conversion, tokenization or templates. Each of six tiny checkpoint directories generated through Transformers and matched the same library's output. GPT-OSS used a toy context with a RoPE scaling warning. The non-native GGUF probes intentionally supplied only architecture headers and a dummy tensor, demonstrating routing and rejection, not generation. The original family smoke tests invoked the Python adapter directly for these families.

## Compatibility benchmark pair

[Paired records](pair.json) compare raw folders .runtimes/speed/20261217_090324 and 20261217_091051 against the archived before/after JSON. All 31 request bodies matched byte for byte. Separate new servers and KV directories, same model path, 36/36 layers, context 8256, 640 MiB FlashKV, prefetch off, auto prefill with 64-row chunks, default exact selection, eight CPU threads. Identical 52-token warmup generating eight pieces. At lengths 128, 512, 1024, 2048 and 4096 the first request evaluated 121, 429, 557, 1069 and 2093 new positions respectively. Each had four subsequent zero-prefill hits. Cache lookups and hits matched, no SSD evictions or restorations recorded. Each timed request generated 12 pieces greedily. An extra eight-token trace followed each group. Decode uses 11 intervals from first content to stream completion. No cold-start or five-independent-prefill inference follows from those means.

The original telemetry sampled device memory and temperature every 500 ms. Among samples above 2000 MiB, temperature averaged 83.54 and 83.99 C respectively. No old power draw, power limits, clocks, throttle state or power source records. No proof of OS cache or hardware state equality. Observed decode at 2048 and 4096 improved 26.2% and 33.2%. The 128, 512 and 1024 comparisons were 7.9%, 3.5% and 0.8% lower. These figures apply to Qwen2.5 only.

## Current exact CUDA memory run

[Configuration](20261217_092901/config.json) and [sampled results](20261217_092901/memory.csv). One persistent native Qwen2.5-3B-Instruct Q4_K_M server with all 36 layers on CUDA, 12352 context capacity, prefetch off and exact selection. Increased KV budget from 640 to 896 MiB for this capacity test. The original 640 MiB cannot keep 864 MiB of 12K KV resident. Each input uses padding plus the existing benchmark suffix and 12 generated tokens. One extension plus four identical requests at 8K, 10K and 12K. Two requests at 4K and each revisit. The 52-token warmup generated eight tokens. No skipped blocks, staging retries or SSD activity. Repeated outputs at each length had identical hashes.

|Actual tokens in order|Dedicated process MiB after each request|Whole GPU sampled peak MiB|
|---:|---:|---:|
|4096|2572.73|2582|
|8192|2860.73|2870|
|10240|3004.73|3014|
|12288|3148.73|3158|
|8192 revisit|3148.73|3158|
|12288 revisit|3148.73|3158|

36 layers × 2 planes × 2 KV heads × 128 components × 4 bytes = 72 KiB per token. Each 2048-token increase accounts for 144 MiB. Fixed-length samples were flat. The engine retained its largest allocation on shorter input and reused it. Whole-device readings returned from 3158 to the initial 10 MiB after process termination. This bounded run cannot exclude slow leaks or establish stability beyond 12288. Windows dedicated process samples were nominally 1 s apart, with a maximum observed gap of 2.175 s. A counter error at teardown occurred after the final request's valid sample. NVIDIA device memory, temperature, power draw, SM clocks and performance state were sampled every 250 ms through shutdown. Peaks between samples are possible.

Reproduce from the engine root with python benchmarks/verify_pair.py, .runtimes/python/Scripts/python.exe -I benchmarks/verify_routes.py --cuda, python benchmarks/verify_long.py and python benchmarks/verify_memory.py. The pair audit requires the preserved original raw runs. The memory script reads the latest verification run.

