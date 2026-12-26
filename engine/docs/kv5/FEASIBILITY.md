# Phase 5 feasibility decision, before integration

The [paper, sections 5–7](https://arxiv.org/html/2612.09588v1) describes an adapted sparse model. A target layer uses its own attention-input normalization on the detached pre-MoE residual two layers earlier. The trained index branch selects blocks while the earlier MoE runs. There is then another layer of computation available for fetching. Those selections define the attention read set. This differs from a speculative hint followed by a second top-K calculation and from drafting output tokens. Index training uses detached main-attention targets, KL alignment and gradient isolation. Learned pooling compresses index state. Adoption would need the original index and pooling parameters, training semantics, attention layout, calibration, model-specific block mapping and independent quality evaluation. Moving the existing Qwen query earlier would change the model.

The [official repository](https://github.com/MiniMax-AI/MFlashKV) describes GPU-driven queues and local or network storage access. Its local CUDA path requires Linux and GPU access to NVMe doorbells. This Windows build has neither a qualified direct-storage stack nor an isolated disposable device. Use OS files only. A future hardware-specific backend must prove isolation and ordering before use. Do not use raw examples on data disks.

## Engine review

The current TransformerEngine has new Qwen3 MoE validation, device experts, speculative expert transfers and a separate agent path. The preview Decoder uses Hybrid, a different expert cache and prompt tiling. Both ultimately call FlashKV. Existing asynchronous SSD reads, CUDA staging, demand restoration, device pointer validation, pinning, eviction and adaptive deadlines belong there. Expert names and routing decisions cannot determine attention demand. Existing sparse block ranking is also distinct from trained lookahead.

[Local GGUF inventory](model.json) covers all 579 descriptors. The 48 layers use 32 Q heads, four KV heads and conventional projections. No index branch or trained selector metadata exists. There are no verified MFlashKV adapters. Reject learned selection for this model. Keep all ordinary paths available and unchanged by default.

## Decision

Proceed with an opt-in conventional scheduler for exact completed history, two layers ahead. Exclude the mutable write block. The target independently obtains the full required read set, waiting or restoring on demand. Track read-set agreement separately from timely delivery. Exact coverage is deterministic and cannot be reported as learned accuracy. Test a capability-gated indexer contract with injected errors only. No production trained integration until an adapted model exists. File-backed spill is session storage. Durable restart requires checkpoint, sequence and position identity, consistent publication and recovery.
