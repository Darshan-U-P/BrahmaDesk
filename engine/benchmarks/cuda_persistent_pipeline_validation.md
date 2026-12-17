# Step 8 final validation

The [original five-run baseline](cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/report.md) remains intact. CPU 8 and 12 threads averaged 5.608 and 5.583 tok/s. CUDA with 36 layers, contiguous host KV and CPU attention averaged 23.293 tok/s. Its GPU-wide peak was 2,224 MiB.

## Numerical comparison

Run python benchmarks/validate_cuda.py from the engine directory with the CUDA Release build and NumPy. Both processes use the same Qwen2.5-3B-Instruct-Q4_K_M GGUF and token IDs 100 + 31i. The [error statistics](step8_metrics.txt) cover all 36 layers at lengths 1, 16, 17 and 64. Each operation reports maximum absolute error, maximum relative error with denominator max(abs(CPU), 1e-8), and mean absolute error across elements and layers. The trace includes embeddings, both RMS norms, raw Q/K/V, post-bias rotated Q/K, attention, O, both residuals, gate, up, SiLU product, down, final norm and logits. Intermediate tensors are checked for finite values and equal shape. The logit criterion is abs(delta) <= 0.01 + 0.001 abs(reference). Large relative errors near zero can coexist with small absolute differences.

| Length | Max abs logits | Max relative | Mean abs | CPU and GPU argmax |
|---:|---:|---:|---:|---:|
|1|8.297e-5|0.1504|1.274e-5|95|
|16|3.403e-5|3.5|5.357e-6|220|
|17|4.256e-5|0.1643|4.884e-6|198|
|64|2.146e-5|0.1961|1.996e-6|319|

## Transfer and stress runs

Separate processes ran without checkpoint downloads. CUDA events bracket each persistent workspace copy and kernel on the default stream. The CPU clock measures time blocked on diagnostic completion events. That wait overlaps GPU work and must never be added to GPU durations. These serialized samples include launch and pageable copy effects. They cannot estimate synchronization cost in an uninstrumented run. Weight loading is excluded.

| Context capacity | Tokens exercised | Host KV MiB | H2D bytes / calls / ms | D2H bytes / calls / ms | Kernels / ms | Event wait ms |
|---:|---:|---:|---|---|---|---:|
|512|17|36|5152768 / 629 / 6.72|16598528 / 1853 / 44.49|10438 / 445.93|398.64|
|2048|64|144|19398656 / 2368 / 25.46|62488576 / 6976 / 148.30|39296 / 1693.53|1481.75|
|8192|128|576|38797312 / 4736 / 57.50|124977152 / 13952 / 345.07|78592 / 3482.36|2992.56|

All runs loaded 36 layers, checked X address stability at each step, reset KV and checked zero tracked activation allocation after cleanup. This exercises increasing capacities through 8192 and actual sequences through 128. The CUDA execution test rejects an undersized budget and forces a late allocation failure, then successfully allocates and runs the primitives. The first test assumed exceeding physical VRAM would always fail. The Windows driver allowed that allocation, so the test uses a request beyond the addressable range. CUDA CTest passed 11/11 after the correction. Sustained full-context behavior and driver paging remain uncharacterized.

A [follow-up capacity sweep](step9_capacity.txt) sampled total device memory every 100 ms. The contiguous path peaked at 2224, 2226 and 2228 MiB respectively. The resident path peaked at 2226, 2230 and 2238 MiB.
