# Hybrid placement • 1.3 candidate

The native preview CLI accepts `--placement fixed` (default), `--placement mapped` (CPU file mapping) and `--placement auto` (experimental). This does not replace the desktop or dense HTTP placement policy.

Auto checks free CUDA memory, an explicit device limit, KV reservation and headroom. Absent a user cap it considers up to 2 GiB of projection cache. An explicit zero retains CPU operation. On Windows auto considers direct mapped CPU access when available host memory exceeds the estimated working set plus 2 GiB. The sparse Qwen3 estimate is half the file, a heuristic for shorter prompts. An explicit shared host cap excludes that path. OS-managed file pages can change the working set substantially.

Each expert's gate, up, activation and down run together. The estimator keys by dimensions, tensor types and bytes. It learns CPU latency and four CUDA costs for zero through three missing projections, with sample weight 1/8. Three initial samples on each available path and occasional refreshes every 256 eligible calls let it adapt. Costs include transfer and synchronization. The preview logs routing counts. Every decision stays within one expert invocation. This avoids migration mid-chain but leaves an input upload and result download per GPU expert.

Synthetic tests exercise the policy, explicit limits and output parity. The real model is tested separately. Startup exploration can be expensive. Auto is opt-in until sustained wins, long-context behavior and pressure recovery are established. A general planner using storage benchmarks, PCIe throughput, physical core topology and dense layer costs is outstanding.
