# 31  Validation and maintenance guide
## Evidence that already exists
The retained build/result_cpu.log and build/result_cuda.log end with 19 of 19 and 22 of 22 passing, respectively. These are historical local artifacts outside the source ledger. They are not independent sets of tests and do not identify a newly built binary for this audit. A generated fixture confirms only its covered configuration.

| Question | Start with | What to verify |
|---|---|---|
| Did the loader accept the correct layout? | tests/compat_loader.py and test_architecture_framework.cpp | Unknown names, missing metadata, tensor shapes and route report |
| Did quantized math change? | compat_quant.py, test_native_packed.cpp and test_cuda_execution.cpp | Match decoded rows and logits with tolerances per format |
| Does KV survive transitions? | test_flash_kv_cache_storage.cpp and test_cuda_kv_transfer.cpp | Payload, dirty state, ownership, device completion and release order |
| Did scheduling help? | test_prefetch_engine.cpp and flash_compare.py | Useful, late and failed requests, demand stalls, output parity and timing |
| Do experts match? | test_moe_router.cpp, test_moe_dispatcher.cpp and native_hybrid.py | IDs, weights, slot permutation, logits, missed predictions and eviction |
| Is a family truly validated? | native_reference.py, native_vision.py and a pinned real checkpoint | Template, tokenizer, first divergent token, longer decode and memory pressure |

## Recommended follow-up verification
Use separate test directories and preserve originals. Capture commit plus local diffs, compiler flags, model hash, exact command and actual route. Compare fault-free and injected-failure paths for short reads, output disconnects, allocation failure and cancellation. Run a CPU memory checker, race-aware stress tests where supported and CUDA memory/synchronization checking. None of those tools ran in this audit.

~Test discovery is conditional on CMake configuration, available CUDA, NumPy and optional SmolVLM weights.
# 32  Glossary
| Term | Meaning in this engine |
|---|---|
| GGUF | Model container with typed metadata, tensor directory and aligned payload |
| GEMV | Matrix-vector product, typically one token against packed rows |
| GQA | Multiple query heads sharing a smaller number of key and value heads |
| RMSNorm | Learned rescaling by inverse root mean square with epsilon |
| RoPE | Rotation of coordinate pairs to encode position in queries and keys |
| SwiGLU | SiLU applied to the gate projection, multiplied by the up projection |
| Prefill | Evaluation of the prompt or uncached suffix before sampling |
| Decode | Autoregressive selection and continuation from cached history |
| TTFT | Time to first token. Pipe-based tests approximate it with the first output byte |
| KV block | Layer-specific aligned span of historical keys and values |
| BFKV | FlashKV persistent block format with a packed header and checksum |
| BCA1 | Separate optional file containing precomputed norms, biases and rotary tables |
| Resident | Data already held at the requested tier, independent of how it arrived |
| Pinned | Either a logical reference protecting a KV block or page-locked host staging for CUDA. These have distinct owners |
| LRU | Least recently used replacement among eligible entries |
| MoE | Mixture of experts with activation-dependent selection of feed-forward networks |
| MLA | Multi-head latent attention with additional compressed projection structure |
| MTP | Multi-token prediction. Auxiliary heads differ from prompt lookup |
| SSE | Server-sent events carrying token deltas and terminal records |
| MiB / MB | 1,048,576 versus 1,000,000 bytes. CLI memory budgets use binary units |
| H2D / D2H | Host-to-device or device-to-host transfer |
| Logical read | Bytes delivered to software. OS caching may avoid equivalent physical device reads |

~The next appendices index source locations, build targets, options, tests and archived evidence.
# 33  FlashKV source navigation
All storage files below resolve under storage/bhrama_flash_kv unless prefixed with another directory. Follow this order to trace one forecast through completion.

| Boundary | Definition and call site | State to inspect |
|---|---|---|
| Enter layer | BhramaEngine.cpp / TransformerEngine::forward_into or core/native/decoder.hpp / Decoder::forward | Position, GPU layer count and decode flag |
| Admit | flash_kv.cpp / schedule, can_stage | Pending IDs, alignment, history width, resident tier and budgets |
| Request | prefetch_engine.cpp / PrefetchEngine::prefetch_block | Existing entry, byte budget, submit result and target |
| Dispatch | async_io.cpp / submit_read, enqueue, worker_loop | Priority, request ID, state and queue occupancy |
| Validate | ssd_backend.cpp / read_block | BFKV header, expected ID, capacity, payload and checksum |
| Publish | prefetch_engine.cpp / poll | Read completion, aligned host buffer, attachment and tier transition |
| Stage | backends/cuda/kv_transfer.cu / allocate_pinned_host_block, copy_host_to_device_async | Pinned allocation, destination allocation and transfer ID |
| Resolve | flash_kv.cpp / finish_prediction | Late wait, ownership handoff, device pointer and reference count |
| Consume | flash_kv.cpp / run_cuda_attention, consumed and prefetch_engine.cpp / consume_block | Visible rows, held block references and useful count |
| Reclaim | eviction_manager.cpp / evict_lru_one, restore_to_ram and flash_kv.cpp / stop_predictions | Spill callback, outstanding reads and block ownership |

The source ledger records paths and fingerprints for the reviewed snapshot. In the following symbol index, numbers preceding functions are one-based source lines. The index combines declarations and definitions. Compiler directives can affect extraction and availability.

~Cross-check with tests/test_prefetch_engine.cpp, test_flash_kv_cache_storage.cpp and test_cuda_kv_transfer.cpp.
