# BhramaEngine source inventory

Working tree based on 51f2bf5, including local changes. Paths are relative to the engine directory. Symbols carry 1-based line numbers. This is a syntax index, not a public ABI. Conditional compilation, macros and CUDA extensions can affect extraction. Header and implementation pairs share a responsibility description.

## 1  Production code

### BhramaEngine.cpp

Main entry, JSON and token codecs, pool, TransformerEngine, sampling, compatibility CLI and WinSock host.  
2881 lines. Local includes: BhramaEngine_cuda.cuh, core/kv_cache/kv_cache_storage.hpp, core/weights/gguf.hpp, core/weights/projection_cache.hpp, storage/bhrama_flash_kv/flash_kv.hpp, core/architecture/architecture_detector.hpp, core/architecture/architecture_validator.hpp, core/architecture/model_compatibility.hpp, core/native/cli.hpp. 

77 escape() · 102 Value · 103 Type · 110 get() · 115 as_string() · 118 as_number() · 121 as_bool() · 126 Parser · 128 Parser() · 130 parse()

141 skip_ws() · 146 parse_value() · 181 parse_string() · 232 parse_number() · 251 parse_array() · 269 parse_object() · 296 architecture_metadata_view() · 319 architecture_tensor_view() · 336 Tokenizer · 345 init()

371 gpt2_encode_bytes() · 383 decode_token_text() · 419 encode() · 453 encode_segment() · 527 decode() · 536 ModelConfig · 555 AttentionExecutionMode · 557 LayerWeights · 599 PersistentThreadPool · 601 PersistentThreadPool()

602 ~PersistentThreadPool() · 604 stop() · 613 resize() · 636 size() · 639 WorkerStats · 649 reset_diagnostics() · 662 diagnostic_dispatches() · 663 diagnostic_inline_calls() · 664 diagnostic_dispatch_wall_ns() · 665 diagnostic_caller_work_ns()

666 diagnostic_sync_wait_ns() · 667 diagnostic_max_active() · 668 diagnostic_expected_threads() · 672 parallel_for() · 748 worker_loop() · 823 TransformerEngine · 862 ~TransformerEngine() · 864 prefetch_memory_range() · 867 WinMemoryRangeEntry · 890 normalize_load_mode()

905 fnv1a_hex() · 916 build_and_sync_caches() · 1050 release_gpu() · 1080 load() · 1414 KVCache · 1421 init() · 1440 reset() · 1447 k_ptr() · 1450 v_ptr() · 1453 k_ptr_read()

1458 v_ptr_read() · 1463 acquire() · 1466 release() · 1471 ForwardScratch · 1473 ensure() · 1500 matmul() · 1546 reset_cpu_diagnostics() · 1554 reset_inference_cache_for_diagnostics() · 1561 print_cpu_diagnostics() · 1611 run_cpu_kernel_benchmark()

1677 rms_norm_f32() · 1684 apply_rope() · 1713 add_bias_f32() · 1718 print_prefetch() · 1738 capture() · 1754 RetryChunk · 2068 sample_token() · 2147 prefill() · 2171 generate() · 2192 ResetProfile

2304 build_prompt_from_messages() · 2323 send_all() · 2333 send_str() · 2337 send_http_json() · 2347 handle_client() · 2468 run_server() · 2536 main()

### BhramaEngine_cuda.cu

Device allocation, global activation slots, profiling, GEMV, batched projections, RoPE and elementwise kernels.  
499 lines. Local includes: BhramaEngine_cuda.cuh, core/extra_quant.hpp. 

13 profile() · 16 Sample · 21 Sample() · 31 ~Sample() · 56 add_bias_kernel() · 61 add_kernel() · 66 silu_mul_kernel() · 74 rms_norm_kernel() · 93 rope_kernel() · 112 BlockQ4_0

113 BlockQ8_0 · 114 BlockQ4_K · 115 BlockQ6_K · 118 d_fp16_to_fp32() · 124 d_bf16_to_fp32() · 129 warp_reduce_sum() · 136 PackedHalf · 137 operator()() · 147 kernel_gemv() · 280 init()

296 alloc_and_upload() · 311 alloc_weight_tile() · 317 upload_weight_tile() · 322 free_device() · 326 supports_ggml_type() · 331 alloc_scratch() · 344 alloc_activations() · 373 activation_buffer() · 379 activation_bytes() · 381 upload()

387 download() · 393 add_bias_device() · 401 rms_norm_device() · 409 rope_device() · 418 add_device() · 426 silu_mul_device() · 434 free_scratch() · 445 matmul_vec() · 478 matmul_vec_device() · 497 synchronize()

### BhramaEngine_cuda.cuh

Device allocation, global activation slots, profiling, GEMV, batched projections, RoPE and elementwise kernels.  
55 lines. 

7 Profile · 12 profile() · 13 init() · 14 alloc_and_upload() · 15 alloc_weight_tile() · 16 upload_weight_tile() · 17 free_device() · 18 supports_ggml_type() · 19 alloc_scratch() · 20 ActivationSlot

21 alloc_activations() · 25 activation_buffer() · 26 activation_bytes() · 27 upload() · 28 download() · 29 add_bias_device() · 30 rms_norm_device() · 32 rope_device() · 34 add_device() · 35 silu_mul_device()

36 matmul_vec_device() · 40 synchronize() · 41 free_scratch() · 45 matmul_vec()

### core/extra_quant.hpp

Shared host and device packed-format layouts and per-element decoding.  
77 lines. 

12 Layout · 14 layout() · 28 as_float() · 36 element()

### backends/cuda/attention.cu

CUDA block-table attention, mask, scoring, normalization, value accumulation and timing.  
330 lines. Local includes: attention.cuh. 

15 attention_scores_kernel() · 55 attention_scores128() · 69 attention_values_kernel() · 108 block_peaks() · 122 CUDAAttentionEngine · 122 CUDAAttentionEngine::Impl · 147 CUDAAttentionEngine::CUDAAttentionEngine() · 148 CUDAAttentionEngine::~CUDAAttentionEngine() · 150 CUDAAttentionEngine::initialize() · 191 CUDAAttentionEngine::run()

304 CUDAAttentionEngine::shutdown() · 327 CUDAAttentionEngine::is_initialized() · 328 CUDAAttentionEngine::allocated_device_bytes()

### backends/cuda/attention.cuh

CUDA block-table attention, mask, scoring, normalization, value accumulation and timing.  
45 lines. 

9 AttentionTiming · 18 CUDAAttentionEngine · 20 CUDAAttentionEngine() · 21 ~CUDAAttentionEngine() · 22 CUDAAttentionEngine() · 25 initialize() · 26 run() · 36 shutdown() · 37 is_initialized() · 38 allocated_device_bytes()

41 Impl

### backends/cuda/kv_transfer.cu

Pinned staging, device block allocation, asynchronous copies and completion events.  
378 lines. Local includes: kv_transfer.cuh. 

9 CUDATransferEngine::~CUDATransferEngine() · 13 CUDATransferEngine::initialize() · 42 CUDATransferEngine::allocate_device_block() · 64 CUDATransferEngine::allocate_pinned_host_block() · 86 CUDATransferEngine::get_device_ptr() · 92 CUDATransferEngine::get_pinned_ptr() · 98 CUDATransferEngine::release_device_block() · 110 CUDATransferEngine::release_pinned_host_block() · 122 CUDATransferEngine::copy_host_to_device_async() · 193 CUDATransferEngine::copy_device_to_host_async()

263 CUDATransferEngine::finalize_transfer_locked() · 302 CUDATransferEngine::get_transfer_status() · 317 CUDATransferEngine::wait_for_transfer() · 332 CUDATransferEngine::synchronize() · 345 CUDATransferEngine::get_statistics() · 350 CUDATransferEngine::shutdown()

### backends/cuda/kv_transfer.cuh

Pinned staging, device block allocation, asynchronous copies and completion events.  
136 lines. Local includes: ../../core/memory/memory_tier_manager.hpp. 

16 TransferDirection · 21 TransferStatus · 27 CUDATransferConfig · 33 CUDATransferStats · 49 CUDATransferEngine · 51 CUDATransferEngine() · 52 ~CUDATransferEngine() · 54 CUDATransferEngine() · 57 initialize() · 58 is_initialized()

61 allocate_device_block() · 62 allocate_pinned_host_block() · 64 get_device_ptr() · 65 get_pinned_ptr() · 68 release_device_block() · 69 release_pinned_host_block() · 73 copy_host_to_device_async() · 81 copy_device_to_host_async() · 89 get_transfer_status() · 90 wait_for_transfer()

91 synchronize() · 92 shutdown() · 94 get_statistics() · 97 AllocRecord · 103 TransferRecord · 117 finalize_transfer_locked()

### core/architecture/architecture_descriptor.hpp

Metadata, required operators and validation evidence attached to each architecture.  
40 lines. Local includes: architecture_types.hpp. 

10 ArchitectureDescriptor

### core/architecture/architecture_detector.cpp

Resolve GGUF architecture metadata into a registry descriptor and diagnostics.  
90 lines. Local includes: architecture_detector.hpp. 

8 value_as_string() · 15 is_architecture_metadata_key() · 26 ArchitectureDetector::detect()

### core/architecture/architecture_detector.hpp

Resolve GGUF architecture metadata into a registry descriptor and diagnostics.  
20 lines. Local includes: architecture_registry.hpp. 

7 ArchitectureDetector · 9 ArchitectureDetector() · 12 detect()

### core/architecture/architecture_extension.hpp

Extension contract. A declaration alone cannot authorize execution.  
20 lines. Local includes: architecture_descriptor.hpp. 

10 IArchitectureExtension · 12 ~IArchitectureExtension() · 14 validate_metadata() · 15 validate_tensors()

### core/architecture/architecture_registry.cpp

Canonical names, aliases, native status, requirements and family-specific limitations.  
417 lines. Local includes: architecture_registry.hpp, architecture_extension.hpp. 

11 make_descriptor() · 38 normalized() · 49 ArchitectureRegistry::ArchitectureRegistry() · 275 ArchitectureRegistry::normalize_identifier() · 279 ArchitectureRegistry::find() · 286 ArchitectureRegistry::extension() · 292 ArchitectureRegistry::register_extension() · 304 ArchitectureRegistry::find_identifier() · 316 ArchitectureRegistry::validate_descriptor_set() · 344 to_string()

360 to_string() · 373 to_string() · 381 to_string() · 385 to_string() · 394 to_string() · 413 to_string()

### core/architecture/architecture_registry.hpp

Canonical names, aliases, native status, requirements and family-specific limitations.  
46 lines. Local includes: architecture_descriptor.hpp. 

13 IArchitectureExtension · 15 ArchitectureRegistry · 17 ArchitectureRegistry() · 20 find() · 21 find_identifier() · 23 extension() · 24 register_extension() · 25 freeze() · 26 frozen() · 28 normalize_identifier()

29 validate_descriptor_set() · 38 to_string() · 39 to_string() · 40 to_string() · 41 to_string() · 42 to_string() · 43 to_string() · 44 to_string()

### core/architecture/architecture_types.hpp

Enums and shared identifiers for models, execution backends and operator capabilities.  
126 lines. 

11 ModelArchitecture · 36 ArchitectureFamily · 47 AttentionType · 48 FeedForwardType · 49 NativeSupportStatus · 50 ComputeBackend · 51 CapabilityStatus · 52 Operator · 80 Severity · 81 ValidationState

82 ExecutionMode · 83 ExecutionRoute · 88 MetadataConflict · 94 TensorDescriptor · 100 ValidationIssue · 108 ValidationResult · 112 valid() · 115 ArchitectureDetectionResult

### core/architecture/architecture_validator.cpp

Check metadata, expected tensor groups and dimensions before dense execution.  
245 lines. Local includes: architecture_validator.hpp, architecture_extension.hpp. 

11 metadata_value() · 16 positive_integer() · 26 positive_number() · 33 add_issue() · 39 find_tensor() · 45 shape_is() · 52 validate_metadata() · 146 validate_tensors()

### core/architecture/architecture_validator.hpp

Check metadata, expected tensor groups and dimensions before dense execution.  
18 lines. Local includes: architecture_detector.hpp. 

7 validate_metadata() · 12 validate_tensors()

### core/architecture/model_compatibility.cpp

Combine detection and validation into backend availability and an execution decision.  
191 lines. Local includes: model_compatibility.hpp. 

9 json_escape() · 28 json_array() · 40 quote() · 42 capability_satisfies() · 46 validation_name() · 56 make_compatibility_report() · 93 choose_execution_route() · 115 render_compatibility_report() · 151 compatibility_manifest_json()

### core/architecture/model_compatibility.hpp

Combine detection and validation into backend availability and an execution decision.  
41 lines. Local includes: architecture_validator.hpp, operator_registry.hpp. 

10 BackendCompatibility · 16 ModelCompatibilityReport · 29 make_compatibility_report() · 36 choose_execution_route() · 38 render_compatibility_report() · 39 compatibility_manifest_json()

### core/architecture/operator_registry.cpp

Map required operator IDs to backend implementation capabilities.  
65 lines. Local includes: operator_registry.hpp. 

5 OperatorRegistry::OperatorRegistry() · 55 OperatorRegistry::status()

### core/architecture/operator_registry.hpp

Map required operator IDs to backend implementation capabilities.  
29 lines. Local includes: architecture_types.hpp. 

10 OperatorCapability · 18 OperatorRegistry · 21 status() · 25 OperatorRegistry()

### core/kv_cache/kv_allocator.hpp

Memory tier and block state definitions with host allocation helpers.  
61 lines. 

13 MemoryTier · 19 BlockState · 28 tier_name() · 38 KVAllocator · 41 alloc_aligned() · 51 free_aligned()

### core/kv_cache/kv_block_manager.cpp

Own block identity, pointers, lifecycle, references and state transitions.  
168 lines. Local includes: kv_block_manager.hpp. 

7 KVBlockManager::KVBlockManager() · 15 KVBlockManager::~KVBlockManager() · 19 KVBlockManager::allocate_block() · 64 KVBlockManager::find_block_id() · 68 KVBlockManager::get_metadata() · 75 KVBlockManager::acquire_block() · 85 KVBlockManager::release_ref() · 96 KVBlockManager::set_tier_and_state() · 108 KVBlockManager::release_host_buffer() · 117 KVBlockManager::attach_host_buffer()

125 KVBlockManager::set_device_ptr() · 133 KVBlockManager::snapshot_all() · 141 KVBlockManager::free_block() · 153 KVBlockManager::clear() · 163 KVBlockManager::block_count()

### core/kv_cache/kv_block_manager.hpp

Own block identity, pointers, lifecycle, references and state transitions.  
94 lines. Local includes: kv_allocator.hpp, kv_index.hpp. 

16 KVBlockConfig · 23 KVBlockMetadata · 37 KVBlockManager · 39 KVBlockManager() · 40 ~KVBlockManager() · 42 KVBlockManager() · 46 allocate_block() · 54 find_block_id() · 57 get_metadata() · 60 acquire_block()

61 release_ref() · 64 set_tier_and_state() · 67 release_host_buffer() · 68 attach_host_buffer() · 69 set_device_ptr() · 72 snapshot_all() · 75 free_block() · 78 clear() · 80 block_count() · 81 bytes_per_block()

### core/kv_cache/kv_cache_storage.hpp

Storage interface, contiguous implementation, FlashKV budgets and counters.  
110 lines. Local includes: ../../storage/bhrama_flash_kv/selection.hpp. 

11 BhramaFlashKVConfig · 30 KVCacheStorageStats · 43 IKVCacheStorage · 45 ~IKVCacheStorage() · 47 initialize() · 48 k_ptr_for_write() · 49 v_ptr_for_write() · 50 k_ptr_for_read() · 51 v_ptr_for_read() · 52 acquire_block()

53 release_block() · 54 flush() · 55 reset() · 56 get_statistics() · 60 ContiguousKVCacheStorage · 62 initialize() · 72 k_ptr_for_write() · 76 v_ptr_for_write() · 80 k_ptr_for_read() · 84 v_ptr_for_read()

88 acquire_block() · 89 release_block() · 90 flush() · 91 reset() · 96 get_statistics()

### core/kv_cache/kv_index.hpp

Translate layer plus aligned token start to block ID.  
74 lines. 

11 KVBlockKey · 15 operator==() · 20 KVBlockKeyHash · 21 operator()() · 34 KVBlockIndex · 36 insert() · 42 upsert() · 47 lookup() · 54 erase() · 59 clear()

64 size()

### core/memory/memory_tier_manager.cpp

Account tier capacity and track movements, eviction and restoration statistics.  
120 lines. Local includes: memory_tier_manager.hpp. 

5 MemoryTierManager::MemoryTierManager() · 11 MemoryTierManager::budget_for() · 38 MemoryTierManager::can_fit() · 46 MemoryTierManager::register_block() · 61 MemoryTierManager::unregister_block() · 74 MemoryTierManager::move_block() · 98 MemoryTierManager::set_pinned_count() · 103 MemoryTierManager::record_eviction() · 109 MemoryTierManager::record_restoration() · 115 MemoryTierManager::stats()

### core/memory/memory_tier_manager.hpp

Account tier capacity and track movements, eviction and restoration statistics.  
69 lines. Local includes: ../kv_cache/kv_allocator.hpp. 

12 MemoryTierConfig · 20 MemoryTierStats · 37 MemoryTierManager · 39 MemoryTierManager() · 41 register_block() · 42 unregister_block() · 43 move_block() · 44 can_fit() · 46 set_pinned_count() · 47 record_eviction()

48 record_restoration() · 50 stats() · 54 Entry · 59 budget_for()

### core/moe/moe_aggregate.hpp

Merge expert output vectors using original route weights.  
23 lines. Local includes: moe_dispatcher.hpp. 

8 aggregate()

### core/moe/moe_config.cpp

Check expert counts, dimensions, top K and architecture options.  
99 lines. Local includes: moe_config.hpp. 

10 checked_product() · 16 fail() · 23 validate_moe_config()

### core/moe/moe_config.hpp

Check expert counts, dimensions, top K and architecture options.  
13 lines. Local includes: moe_types.hpp. 

11 validate_moe_config()

### core/moe/moe_dispatch_plan.hpp

Flat expert boundaries, token indices and route slot mapping.  
23 lines. 

11 MoeDispatchPlan · 18 DispatchScratch

### core/moe/moe_dispatcher.cpp

Build stable expert buckets and check assignment integrity.  
258 lines. Local includes: moe_dispatcher.hpp. 

12 ValidatedRouting · 17 checked_product() · 23 fail() · 28 validate_routing_input() · 106 clear_plan() · 112 fail_build() · 120 build_dispatch_plan() · 195 validate_dispatch_plan()

### core/moe/moe_dispatcher.hpp

Build stable expert buckets and check assignment integrity.  
24 lines. Local includes: moe_routing_result.hpp, moe_dispatch_plan.hpp. 

12 build_dispatch_plan() · 19 validate_dispatch_plan()

### core/moe/moe_executor_cpu.cpp

Reference FP32 grouped expert evaluation with caller supplied matrices.  
64 lines. Local includes: moe_executor_cpu.hpp, moe_aggregate.hpp. 

10 dot() · 16 execute_experts_cpu()

### core/moe/moe_executor_cpu.hpp

Reference FP32 grouped expert evaluation with caller supplied matrices.  
25 lines. Local includes: moe_dispatcher.hpp. 

8 ExpertWeights · 12 ExpertScratch · 19 execute_experts_cpu()

### core/moe/moe_router.cpp

Score router rows then select and weight token assignments.  
141 lines. Local includes: moe_router.hpp. 

8 checked_product() · 14 fail() · 21 calculate_router_scores() · 77 route_moe()

### core/moe/moe_router.hpp

Score router rows then select and weight token assignments.  
38 lines. Local includes: moe_config.hpp, moe_routing_result.hpp, routing/topk_selector.hpp, routing/routing_strategy.hpp. 

17 calculate_router_scores() · 28 route_moe()

### core/moe/moe_routing_result.hpp

Token offsets, selected experts, scores and weights.  
4 lines. Local includes: moe_types.hpp. 

### core/moe/moe_streamed_experts.cpp

Read only routed projection rows from packed GGUF into a CPU executor.  
85 lines. Local includes: moe_streamed_experts.hpp, moe_aggregate.hpp. 

5 StreamedExperts::StreamedExperts() · 13 StreamedExperts::execute() · 24 Matrix

### core/moe/moe_streamed_experts.hpp

Read only routed projection rows from packed GGUF into a CPU executor.  
23 lines. Local includes: moe_executor_cpu.hpp, ../weights/gguf.hpp, ../weights/projection_cache.hpp. 

10 StreamedExperts · 16 StreamedExperts() · 17 execute()

### core/moe/moe_types.hpp

Shared MoE policies and numeric types.  
84 lines. Local includes: ../architecture/architecture_types.hpp. 

13 RouterScoringMethod · 18 RoutingNormalization · 23 ExpertSelectionPolicy · 27 Qwen3MoeRoutingOptions · 31 MixtralRoutingOptions · 36 SharedExpertConfig · 41 MoEConfig · 56 RouterScores · 64 RoutingResult · 79 RoutingScratch

### core/native/branches.hpp

Model-specific FFNs, MoE activation rules, MLA projections and recurrent state.  
213 lines. Local includes: ../moe/moe_dispatcher.hpp, ../moe/moe_router.hpp, ../moe/moe_streamed_experts.hpp, hybrid.hpp. 

8 Recurrent · 10 step() · 48 mla() · 85 mlp() · 108 feed()

### core/native/cli.hpp

Parse preview arguments, construct input, evaluate tokens and print optional timings.  
209 lines. Local includes: multi_token.hpp. 

4 run()

### core/native/decoder.hpp

Execute attention, residual blocks, recurrent steps and vocabulary projection.  
243 lines. Local includes: ../../storage/bhrama_flash_kv/flash_kv.hpp, branches.hpp, tensors.hpp, vision.hpp. 

7 Decoder · 17 use_flash() · 29 Decoder() · 73 rotate() · 111 attend() · 200 forward()

### core/native/hybrid.hpp

Prefetch likely expert matrices, manage LRU device weights and dispatch CPU or CUDA FFNs.  
275 lines. Local includes: ../weights/projection_cache.hpp, tensors.hpp. 

9 StreamOptions · 16 Hybrid · 17 Matrix · 20 bytes() · 34 service() · 50 Free · 51 operator()() · 54 Entry · 60 allocate() · 65 find()

73 upload() · 78 bind() · 106 prepare() · 136 gpu_project() · 157 project() · 170 Hybrid() · 189 ~Hybrid() · 201 predict() · 228 finish() · 232 observe()

242 execute() · 266 report()

### core/native/multi_token.hpp

Propose future IDs from auxiliary linear heads or matching history, verify before reuse.  
90 lines. Local includes: decoder.hpp. 

8 MultiToken · 15 propose() · 43 MultiToken() · 60 verified_embedding() · 83 report()

### core/native/packed_dot.hpp

Optimized packed dot products and format dispatch in the preview.  
45 lines. Local includes: ../weights/gguf.hpp. 

7 packed_dot() · 38 dot()

### core/native/tensors.hpp

Own mapped GGUF files, validate shards and shapes, implement row lookup, linear layers and normalization.  
168 lines. Local includes: packed_dot.hpp. 

7 check() · 11 silu() · 12 gelu() · 13 part() · 17 add() · 22 softmax() · 32 Weights · 38 Weights() · 82 validate_payload() · 95 number()

103 real() · 107 has() · 113 row() · 120 linear() · 147 norm()

### core/native/vision.hpp

Decode images and produce visual tokens through encoder and projector.  
123 lines. Local includes: tensors.hpp. 

10 rgb() · 13 Com · 50 vision()

### core/weights/gguf.hpp

File mapping, metadata and tensor parsing, dequantization, dot kernels and SIMD dispatch.  
936 lines. Local includes: ../architecture/architecture_types.hpp, ../extra_quant.hpp. 

31 GGMLType · 50 fp16_to_fp32() · 77 bf16_to_fp32() · 85 BlockQ4_0 · 89 BlockQ8_0 · 93 BlockQ4_K · 99 BlockQ6_K · 112 ggml_block_size() · 125 ggml_type_bytes() · 139 dequantize_row()

257 supports_avx2_fma() · 281 use_avx2_for_current_row() · 289 cpu_diag_process_time_100ns() · 302 use_avx2_for_current_row() · 307 hsum_avx2() · 344 for() · 392 for() · 427 for() · 524 for() · 591 for()

625 GGUFMetaType · 641 GGUFMetaValue · 652 as_int() · 666 as_float() · 672 GGUFTensorInfo · 680 ne0() · 681 ne1() · 683 row_bytes() · 690 row_ptr() · 695 GGUFFile

703 ~GGUFFile() · 705 close() · 716 load() · 759 meta() · 764 tensor() · 769 raw_base() · 770 file_size() · 782 Cursor · 786 read() · 793 read_str()

804 skip_or_read_value() · 842 parse()

### core/weights/projection_cache.hpp

Fixed or LRU packed matrix cache keyed by file offset.  
71 lines. Local includes: weight_stream.hpp. 

10 ProjectionCache · 12 Policy · 14 Entry · 25 ProjectionCache() · 26 ProjectionCache() · 28 used() · 29 hits() · 30 evictions() · 33 project()

### core/weights/weight_stream.hpp

Double-buffered row reader in the header. The Python driver compares streamed and reference execution.  
108 lines. 

17 WeightStream · 29 run() · 45 schedule() · 54 wait() · 61 WeightStream() · 69 ~WeightStream() · 77 tile_bytes() · 78 file_size() · 79 reads() · 80 delivered_bytes()

83 rows()

### storage/bhrama_flash_kv/async_io.cpp

Priority queue with request IDs, result collection, cancellation and shutdown.  
314 lines. Local includes: async_io.hpp. 

8 AsyncIOScheduler::AsyncIOScheduler() · 10 AsyncIOScheduler::~AsyncIOScheduler() · 14 AsyncIOScheduler::initialize() · 36 AsyncIOScheduler::enqueue() · 58 AsyncIOScheduler::submit_read() · 68 AsyncIOScheduler::submit_write() · 87 AsyncIOScheduler::submit_delete() · 96 AsyncIOScheduler::submit_flush() · 103 AsyncIOScheduler::get_request_status() · 110 AsyncIOScheduler::wait()

137 AsyncIOScheduler::cancel() · 159 AsyncIOScheduler::complete_request() · 179 AsyncIOScheduler::worker_loop() · 283 AsyncIOScheduler::get_statistics() · 288 AsyncIOScheduler::shutdown()

### storage/bhrama_flash_kv/async_io.hpp

Priority queue with request IDs, result collection, cancellation and shutdown.  
139 lines. Local includes: ssd_backend.hpp. 

21 IORequestType · 28 IOPriority · 34 IORequestStatus · 42 AsyncIOConfig · 47 IOResult · 55 AsyncIOStats · 69 AsyncIOScheduler · 71 AsyncIOScheduler() · 72 ~AsyncIOScheduler() · 74 AsyncIOScheduler()

77 initialize() · 80 submit_read() · 81 submit_write() · 88 submit_delete() · 89 submit_flush() · 91 get_request_status() · 92 wait() · 93 cancel() · 94 get_statistics() · 95 shutdown()

98 RequestState · 115 enqueue() · 116 worker_loop() · 117 complete_request()

### storage/bhrama_flash_kv/eviction_manager.cpp

Select eligible least-recently-used RAM blocks and coordinate persistence and reload.  
153 lines. Local includes: eviction_manager.hpp. 

7 EvictionManager::EvictionManager() · 14 EvictionManager::touch() · 22 EvictionManager::last_access_seq() · 28 EvictionManager::evict_lru_one() · 97 EvictionManager::ensure_ram_capacity() · 107 EvictionManager::restore_to_ram()

### storage/bhrama_flash_kv/eviction_manager.hpp

Select eligible least-recently-used RAM blocks and coordinate persistence and reload.  
49 lines. Local includes: ../../core/kv_cache/kv_block_manager.hpp, ../../core/memory/memory_tier_manager.hpp, ssd_backend.hpp. 

15 EvictionManager · 17 EvictionManager() · 27 touch() · 30 evict_lru_one() · 33 ensure_ram_capacity() · 36 restore_to_ram() · 38 last_access_seq()

### storage/bhrama_flash_kv/flash_kv.cpp

Tier-aware KV access, prediction, transfers and CUDA attention orchestration.  
737 lines. Local includes: flash_kv.hpp. 

9 FlashKVCacheStorage::FlashKVCacheStorage() · 17 FlashKVCacheStorage::~FlashKVCacheStorage() · 21 FlashKVCacheStorage::valid_pos() · 25 FlashKVCacheStorage::block_start_for() · 29 FlashKVCacheStorage::initialize() · 117 FlashKVCacheStorage::stop_predictions() · 126 FlashKVCacheStorage::prefetch_statistics() · 141 FlashKVCacheStorage::can_stage() · 147 FlashKVCacheStorage::discard() · 154 FlashKVCacheStorage::finish_prediction()

186 FlashKVCacheStorage::consumed() · 190 FlashKVCacheStorage::schedule() · 263 FlashKVCacheStorage::ensure_block_in_ram() · 324 FlashKVCacheStorage::k_ptr_for_write() · 336 FlashKVCacheStorage::v_ptr_for_write() · 349 FlashKVCacheStorage::k_ptr_for_read() · 362 FlashKVCacheStorage::v_ptr_for_read() · 376 FlashKVCacheStorage::acquire_block() · 385 FlashKVCacheStorage::release_block() · 395 FlashKVCacheStorage::flush()

400 FlashKVCacheStorage::reset() · 422 FlashKVCacheStorage::cuda_transfer_available() · 430 FlashKVCacheStorage::transfer_block_to_vram() · 442 FlashKVCacheStorage::transfer_block_to_ram() · 455 FlashKVCacheStorage::select_blocks() · 464 FlashKVCacheStorage::run_cuda_attention() · 511 Pins · 582 FlashKVCacheStorage::make_device_room() · 605 FlashKVCacheStorage::create_device_block() · 621 FlashKVCacheStorage::transfer_block_to_vram_locked()

669 FlashKVCacheStorage::transfer_block_to_ram_locked() · 716 FlashKVCacheStorage::get_statistics()

### storage/bhrama_flash_kv/flash_kv.hpp

Tier-aware KV access, prediction, transfers and CUDA attention orchestration.  
113 lines. Local includes: ../../core/kv_cache/kv_block_manager.hpp, ../../core/kv_cache/kv_cache_storage.hpp, ../../core/memory/memory_tier_manager.hpp, eviction_manager.hpp, ssd_backend.hpp, prefetch_engine.hpp, ../../backends/cuda/attention.cuh, ../../backends/cuda/kv_transfer.cuh. 

22 FlashKVCacheStorage · 24 FlashKVCacheStorage() · 25 ~FlashKVCacheStorage() · 27 FlashKVCacheStorage() · 30 initialize() · 31 k_ptr_for_write() · 32 v_ptr_for_write() · 33 k_ptr_for_read() · 34 v_ptr_for_read() · 35 acquire_block()

36 release_block() · 37 schedule() · 38 prefetch_statistics() · 39 flush() · 40 reset() · 41 get_statistics() · 44 transfer_block_to_vram() · 45 transfer_block_to_ram() · 46 cuda_transfer_available() · 48 run_cuda_attention()

64 stop_predictions() · 65 finish_prediction() · 66 consumed() · 71 discard() · 72 can_stage() · 73 valid_pos() · 74 block_start_for() · 75 ensure_block_in_ram() · 79 select_blocks() · 80 make_device_room()

81 create_device_block() · 84 transfer_block_to_vram_locked() · 85 transfer_block_to_ram_locked() · 101 DeviceBlock

### storage/bhrama_flash_kv/flash_kv_format.hpp

Packed BFKV header, version, checksum and payload limits.  
61 lines. 

13 KVDataType · 22 BFKVHeader · 38 fnv1a_64() · 48 validate_bfkv_header()

### storage/bhrama_flash_kv/prefetch_engine.cpp

Manage speculative requests, RAM staging, GPU handoff and usefulness accounting.  
431 lines. Local includes: prefetch_engine.hpp. 

8 PrefetchEngine::PrefetchEngine() · 21 PrefetchEngine::~PrefetchEngine() · 25 PrefetchEngine::configure() · 30 PrefetchEngine::set_enabled() · 35 PrefetchEngine::is_enabled() · 40 PrefetchEngine::pending_count_locked() · 52 PrefetchEngine::record_latency_locked() · 62 PrefetchEngine::predict_and_prefetch() · 82 PrefetchEngine::prefetch_block() · 192 PrefetchEngine::poll()

335 PrefetchEngine::take_device() · 344 PrefetchEngine::consume_block() · 361 PrefetchEngine::notify_evicted() · 378 PrefetchEngine::cancel() · 391 PrefetchEngine::cancel_all() · 400 PrefetchEngine::shutdown() · 420 PrefetchEngine::get_state() · 426 PrefetchEngine::get_statistics()

### storage/bhrama_flash_kv/prefetch_engine.hpp

Manage speculative requests, RAM staging, GPU handoff and usefulness accounting.  
138 lines. Local includes: ../../core/kv_cache/kv_block_manager.hpp, ../../core/memory/memory_tier_manager.hpp, async_io.hpp, eviction_manager.hpp, ../../backends/cuda/kv_transfer.cuh. 

11 CUDATransferEngine · 24 PrefetchState · 35 PrefetchConfig · 45 PrefetchStats · 64 PrefetchEngine · 66 PrefetchEngine() · 73 ~PrefetchEngine() · 75 PrefetchEngine() · 78 configure() · 79 set_enabled()

80 is_enabled() · 83 predict_and_prefetch() · 86 prefetch_block() · 87 take_device() · 90 poll() · 93 consume_block() · 96 notify_evicted() · 98 cancel() · 99 cancel_all() · 100 shutdown()

102 get_state() · 103 get_statistics() · 106 PrefetchEntry · 120 pending_count_locked() · 121 record_latency_locked()

### storage/bhrama_flash_kv/selection.hpp

Rank and select historical blocks for optional approximate attention.  
51 lines. 

8 Selection · 10 BlockRanking · 15 update() · 27 choose()

### storage/bhrama_flash_kv/ssd_backend.cpp

Persist and retrieve per-block records and maintain a storage index.  
221 lines. Local includes: ssd_backend.hpp. 

11 SSDStorageBackend::~SSDStorageBackend() · 15 SSDStorageBackend::block_path() · 21 SSDStorageBackend::initialize() · 72 SSDStorageBackend::write_block() · 139 SSDStorageBackend::read_block() · 172 SSDStorageBackend::delete_block() · 191 SSDStorageBackend::block_exists() · 198 SSDStorageBackend::get_block_metadata() · 205 SSDStorageBackend::get_storage_usage() · 210 SSDStorageBackend::flush()

214 SSDStorageBackend::shutdown()

### storage/bhrama_flash_kv/ssd_backend.hpp

Persist and retrieve per-block records and maintain a storage index.  
57 lines. Local includes: ../../core/kv_cache/kv_block_manager.hpp, flash_kv_format.hpp. 

15 SSDBlockInfo · 26 SSDStorageBackend · 28 SSDStorageBackend() · 29 ~SSDStorageBackend() · 31 SSDStorageBackend() · 34 initialize() · 35 write_block() · 36 read_block() · 37 delete_block() · 38 block_exists()

39 get_block_metadata() · 40 get_storage_usage() · 41 flush() · 42 shutdown() · 44 is_initialized() · 45 block_path()

### core/moe/adapters/mixtral_router.cpp

Resolve Mixtral routing policy for the common router.  
40 lines. Local includes: mixtral_router.hpp. 

5 MixtralRouter::route()

### core/moe/adapters/mixtral_router.hpp

Resolve Mixtral routing policy for the common router.  
20 lines. Local includes: ../moe_router.hpp. 

7 MixtralRouter · 9 route()

### core/moe/adapters/qwen3_moe_router.cpp

Resolve Qwen3 expert normalization policy.  
39 lines. Local includes: qwen3_moe_router.hpp. 

5 Qwen3MoeRouter::route()

### core/moe/adapters/qwen3_moe_router.hpp

Resolve Qwen3 expert normalization policy.  
20 lines. Local includes: ../moe_router.hpp. 

7 Qwen3MoeRouter · 9 route()

### core/moe/routing/routing_normalizer.cpp

Turn selected scores into routing weights.  
108 lines. Local includes: routing_normalizer.hpp. 

8 fail() · 15 apply_router_scoring() · 63 calculate_routing_weights()

### core/moe/routing/routing_normalizer.hpp

Turn selected scores into routing weights.  
4 lines. Local includes: routing_strategy.hpp. 

### core/moe/routing/routing_strategy.hpp

Describe the routing algorithm and its constraints.  
25 lines. Local includes: ../moe_types.hpp. 

11 apply_router_scoring() · 18 calculate_routing_weights()

### core/moe/routing/topk_selector.cpp

Choose expert indices deterministically and handle ties.  
57 lines. Local includes: topk_selector.hpp. 

11 fail() · 18 select_top_k()

### core/moe/routing/topk_selector.hpp

Choose expert indices deterministically and handle ties.  
20 lines. 

12 select_top_k()

## 2  CMake declarations

| Line | Kind | Name |
|---|---|---|
| 17 | library | bhrama_cuda_execution |
| 20 | executable | BhramaEngine |
| 24 | executable | BhramaEngine |
| 27 | library | bhrama_architecture |
| 51 | library | bhrama_kv_cache |
| 63 | library | bhrama_moe |
| 80 | executable | BhramaEngineCpuDiagnostics |
| 83 | executable | BhramaEngineCpuScalarDiagnostics |
| 86 | executable | BhramaEngineCpuDiagnosticsLegacy |
| 89 | executable | BhramaEngineCpuDiagnosticsNoYield |
| 92 | executable | BhramaEngineCpuDiagnosticsNoSleep |
| 95 | executable | BhramaEngineCpuDiagnosticsAtomicWait |
| 124 | executable | test_kv_block_manager |
| 126 | test | test_kv_block_manager |
| 128 | executable | test_ssd_backend |
| 130 | test | test_ssd_backend |
| 132 | executable | test_memory_tier_manager |
| 134 | test | test_memory_tier_manager |
| 136 | executable | test_eviction_manager |
| 138 | test | test_eviction_manager |
| 140 | executable | test_async_io |
| 142 | test | test_async_io |
| 145 | library | bhrama_cuda_kv |
| 153 | executable | test_cuda_kv_transfer |
| 155 | test | test_cuda_kv_transfer |
| 158 | executable | test_cuda_attention |
| 160 | test | test_cuda_attention |
| 163 | executable | test_cuda_execution |
| 165 | test | test_cuda_execution |
| 172 | executable | test_selection |
| 173 | test | test_selection |
| 175 | executable | test_prefetch_engine |
| 177 | test | test_prefetch_engine |
| 179 | executable | test_kv_cache_storage |
| 181 | test | test_kv_cache_storage |
| 183 | executable | test_flash_kv_cache_storage |
| 185 | test | test_flash_kv_cache_storage |
| 187 | executable | test_architecture_framework |
| 192 | test | test_architecture_framework |
| 194 | executable | test_moe_router |
| 196 | test | test_moe_router |
| 198 | executable | test_moe_dispatcher |
| 200 | test | test_moe_dispatcher |
| 202 | executable | test_moe_expert_cpu |
| 204 | test | test_moe_expert_cpu |
| 206 | executable | test_weight_stream |
| 208 | test | test_weight_stream |
| 210 | test | reject_removed_runtime |
| 216 | test | native_hybrid |
| 219 | test | native_reference |
| 223 | executable | test_native_packed |
| 225 | test | native_packed |
| 229 | test | native_vision |

## 3  CLI and environment index

### BhramaEngine.cpp

| Option or variable | Source lines |
|---|---|
| BHRAMA_METRICS | 2188 |
| BHRAMA_PROFILE | 2191, 2834 |
| BHRAMA_EVAL_COUNT | 2233 |
| BHRAMA_EVAL_LOGITS | 2234 |
| BHRAMA_EVAL_TEXT | 2238 |
| --experimental-cpu | 2537 |
| --help | 2574 |
| -h | 2574 |
| --version | 2586 |
| -v | 2586 |
| --task | 2589 |
| --inspect-model | 2594 |
| --dump-compatibility-json | 2597 |
| -m | 2599 |
| --model | 2599 |
| --alias | 2601 |
| --host | 2603 |
| --port | 2605 |
| -t | 2607 |
| --threads | 2607 |
| -c | 2609 |
| --ctx-size | 2609 |
| -n | 2611 |
| --n-predict | 2611 |
| -p | 2613 |
| --prompt | 2613 |
| -ngl | 2615 |
| --n-gpu-layers | 2615 |
| --weight-stream-cuda | 2617 |
| --weight-stream-mb | 2619, 2623, 2629 |
| --weight-cache-mb | 2619 |
| --load-mode | 2630 |
| --attention-backend | 2632 |
| --ssd-cache-dir | 2634 |
| --kv-selection | 2636 |
| --kv-selection-budget | 2645, 2649 |
| --kv-selection-recent-window | 2645 |
| --kv-selection-percent | 2650 |
| --kv-selection-stats | 2655 |
| --kv-block-size | 2657 |
| --prefill-mode | 2662 |
| --prefill-stats | 2665 |
| --prefill-batch-size | 2667, 2671 |
| --prefill-chunk-size | 2667 |
| --kv-prefetch | 2672 |
| --kv-prefetch-stats | 2677 |
| --kv-prefetch-lookahead | 2679, 2684 |
| --kv-prefetch-max-inflight | 2679, 2685 |
| --kv-prefetch-vram-mb | 2680, 2686 |
| --kv-prefetch-ram-mb | 2680 |
| --flash-kv | 2688 |
| --flash-kv-vram-mb | 2690 |
| --flash-kv-ram-mb | 2694 |
| --flash-kv-dir | 2698 |
| --no-webui | 2702 |
| --cpu-diagnostics | 2705 |
| --cpu-kernel-bench | 2707 |
| --cpu-force-scalar | 2709 |
| --cpu-bench-repetitions | 2711 |
| --cpu-bench-iterations | 2713 |
| BHRAMA_CHECK_PREFILL | 2797 |
| BHRAMA_VALIDATE_TOKENS | 2823 |
| BHRAMA_TRACE | 2826 |

### core/native/cli.hpp

| Option or variable | Source lines |
|---|---|
| --bench-flash | 15 |
| --stream-ffn | 19 |
| --no-expert-prefetch | 19, 21 |
| --prompt-stdin | 25 |
| --trace-logits | 29 |
| --kv-prefetch | 35 |
| --flash-kv-dir | 40 |
| --kv-ram-mb | 47, 50 |
| --kv-vram-mb | 47 |
| --weight-stream-mb | 54, 60 |
| --weight-cache-mb | 54, 63 |
| --expert-vram-mb | 54 |
| -m | 67 |
| --prompt | 69 |
| -p | 69 |
| --image | 71 |
| --mmproj | 73 |
| --token-ids | 75 |
| -n | 77 |
| --mtp | 79 |
| -t | 81 |

## 4  Test and benchmark drivers

### benchmarks/compat_speed.py

Compatibility and speed probes.  
83 lines. See the input checks and top-level entry point.

### benchmarks/cpu_parallelization/run_cpu_investigation.ps1

Gather CPU diagnostics and repeat inference.  
Invoke-DiagnosticCase

### benchmarks/cpu_parallelization/run_wait_policy_experiments.ps1

Compare pool scheduling variants.  
76 lines. See the input checks and top-level entry point.

### benchmarks/cpu_thread_sweep/strict_benchmark.py

Thread sweep and repeated request measurement.  
filetime_seconds · process_stats · power_scheme · total_ram_mb · free_port · wait_health · start_engine · stop_engine · request_once · make_row · write_csv · aggregate · render_svg · write_graphs · fmt · write_report · run_validation · write_failure_row · run_sweep · main

### benchmarks/cuda_persistent_pipeline/compare_cpu_gpu.py

Matched CPU and CUDA request comparison.  
main

### benchmarks/flash_compare.py

Alternating prefetch off/on pairs with isolated KV directories.  
36 lines. See the input checks and top-level entry point.

### benchmarks/hybrid_local.py

Full process timing across baseline and combined hybrid options.  
41 lines. See the input checks and top-level entry point.

### benchmarks/mtp_hybrid.py

Draft-depth comparison using flushed output times.  
45 lines. See the input checks and top-level entry point.

### benchmarks/step10_compare.py

Predictive fetching on/off comparison.  
78 lines. See the input checks and top-level entry point.

### benchmarks/step10_summary.py

Aggregate Step 10 records.  
30 lines. See the input checks and top-level entry point.

### benchmarks/step11_check.py

Prefill correctness checks.  
30 lines. See the input checks and top-level entry point.

### benchmarks/step11_compare.py

Batched prompt ingestion runs.  
80 lines. See the input checks and top-level entry point.

### benchmarks/step11_summary.py

Summarize prompt timing and throughput.  
load · summarize

### benchmarks/step12_compare.py

Attention policy comparison.  
127 lines. See the input checks and top-level entry point.

### benchmarks/step12_summary.py

Aggregate quality and cost metrics.  
read · trace · pieces

### benchmarks/step12_sweep.py

Sparse selection parameter sweep.  
run

### benchmarks/step9_capacity.py

KV capacity exploration.  
27 lines. See the input checks and top-level entry point.

### benchmarks/step9_compare.py

Device-resident KV comparison.  
66 lines. See the input checks and top-level entry point.

### benchmarks/validate_cuda.py

CUDA path validation.  
run · tensor

### benchmarks/verify_long.py

Extended context checks.  
request

### benchmarks/verify_memory.py

Memory measurement checks.  
37 lines. See the input checks and top-level entry point.

### benchmarks/verify_pair.py

Paired execution checks.  
load · sha

### benchmarks/verify_routes.py

Execution path checks.  
string

### benchmarks/weight_stream.py

Double-buffered row reader in the header. The Python driver compares streamed and reference execution.  
gpu_used · run

### docs/architecture_registry/generate_phase14_images.py

  
label · base_svg · write_svg · read_rows · decode_chart · prefill_chart · sparse_quality_chart · architecture_chart

### tests/compat_http.py

HTTP behavior probes.  
check

### tests/compat_loader.py

Loader and compatibility routing probes.  
string · check

### tests/compat_quant.py

Quantized tensor comparisons.  
weights · create · run

### tests/native_hybrid.py

Generated grouped, numbered and quantized experts, device cache and prediction parity.  
fixture · run

### tests/native_reference.py

Independent small numerical oracles for preview architectures.  
pack · string · write · rms · check · check_mamba

### tests/native_vision.py

Real vision model test with synthetic input colors and malformed images.  
solid · main

### tests/test_architecture_framework.cpp

Registry and routing assertions.  
13 dense_metadata() · 30 dense_tensors() · 50 CustomArchitectureExtension · 52 CustomArchitectureExtension() · 61 validate_metadata() · 64 validate_tensors() · 71 main()

### tests/test_async_io.cpp

Request completion and asynchronous I/O checks.  
11 make_meta() · 21 main()

### tests/test_cuda_attention.cpp

Device attention correctness against a reference.  
23 Case · 31 key_value() · 37 value_value() · 43 cpu_attention() · 85 run_case() · 183 main()

### tests/test_cuda_execution.cpp

Device primitive and projection correctness.  
12 close_enough() · 18 main()

### tests/test_cuda_kv_transfer.cpp

Pinned host and device transfer lifecycle.  
16 main()

### tests/test_eviction_manager.cpp

Eviction, capacity and restoration scenarios.  
13 main()

### tests/test_flash_kv_cache_storage.cpp

Tiered storage integration.  
11 main()

### tests/test_kv_block_manager.cpp

Block ownership, identity and references.  
10 main()

### tests/test_kv_cache_storage.cpp

Contiguous KV interface.  
10 main()

### tests/test_memory_tier_manager.cpp

Tier budget accounting.  
8 main()

### tests/test_moe_dispatcher.cpp

Stable grouping and route validation.  
19 make_routing() · 38 same_routing() · 52 require_valid_plan() · 60 require_invalid_plan() · 66 build() · 76 test_hand_calculated_stable_grouping() · 106 test_empty_groups_and_empty_batch() · 122 test_single_expert_and_uneven_distribution() · 138 test_invalid_expert_and_routing_arrays() · 183 test_non_finite_values() · 199 test_validator_rejects_incorrect_mapping() · 226 test_determinism_and_scratch_reuse() · 242 test_overflow_and_index_conversion() · 266 main()

### tests/test_moe_expert_cpu.cpp

FP32 experts and weighted combination.  
10 main()

### tests/test_moe_router.cpp

Router policy, ranking and normalization cases.  
24 require_near() · 34 qwen_config() · 49 mixtral_config() · 64 test_configuration_validation() · 122 test_top_k() · 159 test_projection_and_softmax() · 203 test_qwen3_and_mixtral_policies() · 247 test_sigmoid_scale_and_edge_cases() · 289 test_invalid_inputs() · 308 main()

### tests/test_native_packed.cpp

Packed arithmetic comparisons.  
4 main()

### tests/test_prefetch_engine.cpp

Asynchronous prefetch state and consumption.  
16 main()

### tests/test_selection.cpp

Sparse ranking and budget behavior.  
4 main()

### tests/test_ssd_backend.cpp

On-disk record operations.  
12 make_meta() · 22 main()

### tests/test_weight_stream.cpp

Tile boundaries, cache reuse and selected expert reads.  
10 fixture() · 36 main() · 39 Cleanup

### build_engine.ps1

Configure and build the engine with CMake.  
22 lines. See the input checks and top-level entry point.

### test_bhrama_engine.py

Top-level engine test driver. Check its command contract against the selected build.  
_pack_str · _kv_uint32 · _kv_float32 · _kv_str · _kv_str_array · _kv_f32_array · write_tiny_gguf · free_port · main

## 5  Archive map

| Directory | Files | Contents |
|---|---|---|
| benchmarks | 44 | 20 .py, 12 .md, 5 .json, 1 .jsonl, 6 .txt |
| benchmarks/compat_results | 3 | 3 .json |
| benchmarks/cpu_parallelization | 288 | 2 .md, 2 .ps1, 28 .csv, 61 .txt, 117 .json, 14 .log, 60 .sse, 4 .svg |
| benchmarks/cpu_thread_sweep | 196 | 2 .txt, 118 .json, 61 .sse, 7 .log, 2 .csv, 1 .md, 4 .svg, 1 .py |
| benchmarks/cuda_persistent_pipeline | 181 | 1 .py, 102 .json, 68 .sse, 7 .log, 2 .csv, 1 .md |
| benchmarks/step10_runs | 332 | 1 .gitignore, 163 .json, 150 .sse, 9 .csv, 9 .log |
| benchmarks/step11_runs | 333 | 1 .gitignore, 156 .json, 120 .sse, 25 .csv, 30 .log, 1 .patch |
| benchmarks/step12_runs | 946 | 1 .gitignore, 441 .json, 355 .sse, 45 .csv, 45 .log, 59 .bin |
| benchmarks/step9_runs | 98 | 49 .json, 5 .csv, 40 .sse, 4 .log |
| benchmarks/verification | 10 | 1 .gitignore, 4 .json, 3 .csv, 1 .log, 1 .md |

### Reports and reference records

| Path | Lines |
|---|---|
| benchmarks/cpu_parallelization/investigation_report.md | 68 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/report.md | 61 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/report.md | 61 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/report.md | 18 |
| benchmarks/cuda_persistent_pipeline_step8.md | 82 |
| benchmarks/cuda_persistent_pipeline_validation.md | 28 |
| benchmarks/flash_compare.md | 19 |
| benchmarks/mixtral_8x7b_results.md | 23 |
| benchmarks/mtp_hybrid.md | 19 |
| benchmarks/step10_prefetch_architecture_audit.md | 37 |
| benchmarks/step10_prefetch_report.md | 104 |
| benchmarks/step11_prefill_architecture_audit.md | 9 |
| benchmarks/step11_prefill_report.md | 28 |
| benchmarks/step12_sparse_kv_architecture_audit.md | 13 |
| benchmarks/step12_sparse_kv_report.md | 63 |
| benchmarks/step9_gpu_resident_kv_report.md | 78 |
| benchmarks/verification/README.md | 35 |
| docs/architecture_registry/ARCHITECTURE_EXTENSION_GUIDE.md | 18 |
| docs/architecture_registry/ARCHITECTURE_REGISTRY.md | 20 |
| docs/architecture_registry/compatibility.json | 386 |
| docs/architecture_registry/COMPATIBILITY_SYSTEM.md | 3 |
| docs/architecture_registry/generate_phase14_images.py | 162 |
| docs/architecture_registry/HYBRID_EXPERTS.md | 34 |
| docs/architecture_registry/images/phase14_architecture_routing.svg | 34 |
| docs/architecture_registry/images/phase14_decode_baseline.svg | 33 |
| docs/architecture_registry/images/phase14_prefill_baseline.svg | 53 |
| docs/architecture_registry/images/phase14_sparse_quality_tradeoff.svg | 31 |
| docs/architecture_registry/MODEL_SUPPORT_REPORT.md | 56 |
| docs/architecture_registry/NATIVE_CPU_PREVIEW.md | 59 |
| docs/architecture_registry/NATIVE_ONLY_AUDIT.md | 66 |
| docs/architecture_registry/PHASE13_AUDIT.md | 74 |
| docs/architecture_registry/PHASE14_MOE_AUDIT.md | 89 |
| docs/architecture_registry/PHASE14_MOE_DESIGN.md | 214 |
| docs/architecture_registry/PHASE14_MOE_PLAN.md | 72 |
| docs/architecture_registry/PHASE14_MOE_STEP2_ROUTER.md | 123 |
| docs/architecture_registry/PHASE14_MOE_STEP3_DISPATCHER.md | 98 |
| docs/architecture_registry/PHASE14_MOE_STEP4_EXECUTOR.md | 11 |
| docs/architecture_registry/PHASE14_MOE_TEST_PLAN.md | 123 |
| docs/architecture_registry/TESTING_GUIDE.md | 36 |
| docs/architecture_registry/WEIGHT_STREAMING.md | 26 |
| BhramaEngine_Summary.md | 67 |
| COMPATIBILITY.md | 22 |
| Readme.md | 129 |

## 6  Full file ledger

The ledger covers authored files and evidence including raw run outputs. Compiled trees, caches, temporary tooling, Git internals and model files are excluded. SSE markers count literal data fields. BIN files are fingerprinted as opaque data.

| Path | Bytes | Shape | SHA-256 |
|---|---|---|---|
| .gitignore | 596 | 61 lines | d8da9434f041ee4dc546ab769e19a65ef1b9a2e10304257a737a597782eb9e7c |
| BhramaEngine.cpp | 139723 | 2881 lines | ce4cedd0f29e311fa5feefac8f5fc9df978a2cd1babad106768e91f873f0e1f9 |
| BhramaEngine_Summary.md | 4710 | 67 lines | a6f527ca7efdb0f925a8b9c633b0a62094e5d20218b4b447d20147cd3ec277ae |
| BhramaEngine_cuda.cu | 21118 | 499 lines | e6ad48c47f84c4fcb7c43edd9d9afa853585a2cb10809eb08b89107b26447a9d |
| BhramaEngine_cuda.cuh | 2415 | 55 lines | face0060d3c44e04daa655f7f4273af6522d6519b348113f05d6b387c4aa1345 |
| CMakeLists.txt | 12788 | 231 lines | 9007c33674b132cdf2d011fbd6d94f5158630b0bedbd7d7ddbb7c83220f93eb5 |
| COMPATIBILITY.md | 1862 | 22 lines | de6fbe197f3f403db818231852498faaf899478d729b19086a7c0ec82ee3c0db |
| Readme.md | 12469 | 129 lines | 5adeee1f562687af4e981e69ce1f39b34a9c79a08fc4bbead8599d47ab0f3b4f |
| backends/cuda/attention.cu | 15855 | 330 lines | 3a40b62060a4f896447116f70ed647737e6e042f7e283c2ea5f8db68a95ff5d0 |
| backends/cuda/attention.cuh | 1398 | 45 lines | b73095b355143e62efde6ff684b9cc6f2bc6b907ded0629920a934543c810488 |
| backends/cuda/kv_transfer.cu | 13769 | 378 lines | 82739541fa767b24de068099300e82fa241edcfa9719f5422a6fc45171bcbfc8 |
| backends/cuda/kv_transfer.cuh | 4310 | 136 lines | 170db958415c05db0c44bd469b6e16c37874a2086ad4f069ef6d3f6e8f90258b |
| benchmarks/compat_results/after.json | 35622 | 25 items, list | 63552f2f143b2e75f87553726c324d16f1bda9da3908a0ab9e9e1e198b0f8885 |
| benchmarks/compat_results/before.json | 35626 | 25 items, list | ad52349c11ac7c15e6198d83f357f7e4207b03423eb5e3b555633fe132292827 |
| benchmarks/compat_results/short_control.json | 87943 | 60 items, list | 9c06e78834279f7fe1c2522b4d1f837b8c6bf2681727d3128d1267aade23592c |
| benchmarks/compat_speed.py | 5264 | 83 lines | 37bd7169cfe2e51a6571a881cc2e203ed64ad6437d90f91e79bb7cd01a73cfc2 |
| benchmarks/cpu_parallelization/investigation_report.md | 5959 | 68 lines | 24b784e240d21d3dea90a7983540589dd4438314307fdf2c9cb3e6b56d3bede4 |
| benchmarks/cpu_parallelization/run_cpu_investigation.ps1 | 12694 | 216 lines | 60a0f238af9a13130972783ed57e2f0cc9631235fda87e49deaf9a914da09909 |
| benchmarks/cpu_parallelization/run_wait_policy_experiments.ps1 | 4622 | 76 lines | df30522682bf3a20733b17ac387d8e2aacd37a43a7185ea82bf604a202c225bb |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/counter_samples.csv | 186992 | 1612 lines | 0a31083a21223aa851acb9b7159421d0ee1135055b86820681ca432737365745 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t1.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t1.stderr.txt | 977 | 2 lines | 3f0e24609397bbf38c665857d513efbac9e6106f9d5c57736c5abd0937d98f23 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t1.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t2.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t2.stderr.txt | 1150 | 2 lines | c3ba2bca7385282169a47f1373a6cebcaad7342442c02b8a9e63406b5bb5600c |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t2.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t4.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t4.stderr.txt | 1451 | 2 lines | b3e302678680a0f5dc346d109bb5a04fb8979bab5702956f0a5439436cbeb0e4 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t4.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t8.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t8.stderr.txt | 2031 | 2 lines | af8aa2eb15731aa55cb991bcd4157f6641a969d932bd760c06de3f22fbf3de90 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_avx2_t8.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_scalar_t1.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_scalar_t1.stderr.txt | 982 | 2 lines | b1d14b00b53bb752860e0a9d3508c1168a3734e5505345de32e3a8a3d7b7ad83 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/gemv_scalar_t1.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t01_r01.counters.csv | 11786 | 102 lines | c253806e46883c5fa164d6dd1399fd2270619840225829b3f0210cfb9c1c0cf4 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t01_r01.stderr.txt | 607 | 1 lines | 04c4408145842df4e3e656d4476e6ace7b9a7511a7b07e65f030c259b68b6d48 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t01_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t02_r01.counters.csv | 11310 | 98 lines | 8dafc056738bf86f41ab820d6dba57d251b93cc37339ce47b9beff622eb6d036 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t02_r01.stderr.txt | 798 | 1 lines | 1bba8f739c2da4ea039cde08eef7491a8a40b2d773ecac8426934f6a18330aa1 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t02_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t04_r01.counters.csv | 39430 | 341 lines | 395fb89c34864f7ba74b8c14f3077648373ab750fdb9cf9f060a3208faec6910 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t04_r01.stderr.txt | 1092 | 1 lines | c348f7c780920707f215ce4c6f33167f00322f5743c749dc4bc76ef32c5bf800 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t04_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t08_r01.counters.csv | 40483 | 349 lines | ecaa381e47b0e73a5882519d0aabf3a362f330847cfc6e573204210222d012bc |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t08_r01.stderr.txt | 1701 | 1 lines | 7783613bf82eb7d526a3abb853bd2e232aab928008af5d11f901a4d33162cfea |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t08_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t12_r01.counters.csv | 42348 | 363 lines | 70467ddf192556b26b04424c8142a415c85db1fe51c727cf7a1912ac196df474 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t12_r01.stderr.txt | 2307 | 1 lines | c56453feea35cd47760707170c12a32ce6063aec9c02f6674e472b1276bebb74 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t12_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t16_r01.counters.csv | 42470 | 364 lines | 16ebecf6197ee851b66ffac2ae99a182cf63288d586f3f9ee04768548dbfe28c |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t16_r01.stderr.txt | 2912 | 1 lines | 8eb64dc9eaefbc1ae83624cda841ff60f3733b781241daecf5c9b490fe859814 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/raw/inference_t16_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/results.csv | 17038 | 12 lines | 2ea91ad770d3a7af4b7a5fb61f19588530ca04b6368f1aa7fa4fc131ee1bf0e8 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/summary.json | 35880 | 13 items, run_id,model,model_bytes,cpu,logical_processors,power_scheme,kernel_repetitions,kernel_iterations_per_repetition,inference_repetitions,inference_tokens | e0f6fd502a3c932993dfdcaa53636d6169e7f1f77fbf8ed83e438c5b7ce0d972 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/atomic_wait_t4.log | 1442 | 2 lines | 4fc7023c5ebf3e4d2405f827f9ce6f57cf19233bf91f30303f9d3d09e36df8b4 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/atomic_wait_t4.stderr.txt | 1442 | 2 lines | 4fc7023c5ebf3e4d2405f827f9ce6f57cf19233bf91f30303f9d3d09e36df8b4 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/atomic_wait_t4.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/atomic_wait_t8.log | 1993 | 2 lines | b4f285b258e754a4ff0c28d0a49ed62d53f172b9f6f5aa63066866b73afa8c98 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/atomic_wait_t8.stderr.txt | 1993 | 2 lines | b4f285b258e754a4ff0c28d0a49ed62d53f172b9f6f5aa63066866b73afa8c98 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/atomic_wait_t8.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/baseline_t4.log | 1460 | 2 lines | ecd13ab7f98edaf61da497402cfb1877f200ad51c22326adee9fcff3a678c58e |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/baseline_t4.stderr.txt | 1460 | 2 lines | ecd13ab7f98edaf61da497402cfb1877f200ad51c22326adee9fcff3a678c58e |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/baseline_t4.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/baseline_t8.log | 2050 | 2 lines | b46f8d6abbbabda194b45afa9b9bd95f0b66c7c237f7bbe219fe565819a35567 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/baseline_t8.stderr.txt | 2050 | 2 lines | b46f8d6abbbabda194b45afa9b9bd95f0b66c7c237f7bbe219fe565819a35567 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/baseline_t8.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_caller_yield_t4.log | 1473 | 2 lines | bd8f343d12024d650257f29751a6f4657768ee5b60480cec795a1d093ee7560a |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_caller_yield_t4.stderr.txt | 1473 | 2 lines | bd8f343d12024d650257f29751a6f4657768ee5b60480cec795a1d093ee7560a |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_caller_yield_t4.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_caller_yield_t8.log | 2052 | 2 lines | c5ffab14b1da6771fa2b837e29336d07eb0bf6b49c28f4aa89270e05b65ea2a1 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_caller_yield_t8.stderr.txt | 2052 | 2 lines | c5ffab14b1da6771fa2b837e29336d07eb0bf6b49c28f4aa89270e05b65ea2a1 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_caller_yield_t8.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_worker_sleep_t4.log | 1458 | 2 lines | de2041e80297bd1cdb8baf2af9dbca41c3494c586a0b64a7b4d7aa84a437e338 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_worker_sleep_t4.stderr.txt | 1458 | 2 lines | de2041e80297bd1cdb8baf2af9dbca41c3494c586a0b64a7b4d7aa84a437e338 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_worker_sleep_t4.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_worker_sleep_t8.log | 2022 | 2 lines | ac27a7aa15a9fe819517c7f762eec5e02e04ad25614bef357a28d05b1eda8541 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_worker_sleep_t8.stderr.txt | 2022 | 2 lines | ac27a7aa15a9fe819517c7f762eec5e02e04ad25614bef357a28d05b1eda8541 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/no_worker_sleep_t8.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T181040Z/wait_policy/results.csv | 9973 | 9 lines | 8501be7f0004b8ed4d7cdb785f06b3626f70e233667b72d90aa0abbbe1ab8331 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/counter_samples.csv | 31504 | 275 lines | 47fc0e9ef9848937c3b3b9cf6241082bd9e84bd4a347e656d669046c572430de |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t1.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t1.stderr.txt | 983 | 2 lines | 6480ee79d828d1abb3840044b0d3caee4ae9c7cce9bdbc61e328b59a06249077 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t1.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t2.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t2.stderr.txt | 1144 | 2 lines | a1b107377b1c9936c88710e130850e0db154804053662fb11f12085ff3b5c689 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t2.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t4.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t4.stderr.txt | 1413 | 2 lines | ccf710f9cdc4f19050fe3aee963ab0949a96b9fe332973fc5e1d0f8ac1bbdc5d |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t4.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t8.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t8.stderr.txt | 1961 | 2 lines | 4c4124d38a99949a9b49b74173606549a0146c3e79ec92966c088ea9ecc662c8 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_avx2_t8.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_scalar_t1.counters.csv | 3 | 0 lines | f1945cd6c19e56b3c1c78943ef5ec18116907a4ca1efc40a57d48ab1db7adfc5 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_scalar_t1.stderr.txt | 985 | 2 lines | 95c164c290976f6c3ac3ac4668fa934e41adf2365de09bc4eb9e915af7276285 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/gemv_scalar_t1.stdout.txt | 0 | 0 lines | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t01_r01.counters.csv | 11669 | 101 lines | 76219a009a2e4306a93bf107f9a8c1e8d1a81dd130aa796cec2c86751339f1cc |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t01_r01.stderr.txt | 605 | 1 lines | 72fac9a649b83171e3f0294c12d0bf684e6c70aca8ad32c597740774694ef914 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t01_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t02_r01.counters.csv | 6458 | 56 lines | 6c5c6b9019d137ebfbcd71d069b45ba6fdec98542d07df442712238f1bb1cd30 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t02_r01.stderr.txt | 779 | 1 lines | a8b905efd6c373fbbbd867bea3e5112b6cafda13c835aee4c25046219af98519 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t02_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t04_r01.counters.csv | 4831 | 42 lines | 02f1d2a35b7e08adf63b83e274d2aaa169ea0e8123069466de755d992f33af2f |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t04_r01.stderr.txt | 1057 | 1 lines | e587a76d686ed7c1e6fa4bc103dbe61706bdc606798d1771884c37c4c00a7260 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t04_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t08_r01.counters.csv | 3478 | 30 lines | 4996647b33d661d393d66dd6078bda07cc7873592f7eddd83782f6897f7e4521 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t08_r01.stderr.txt | 1618 | 1 lines | 44a933717ae501b2683899a4fe5ea7e64c712b46c6c23637b918f7eb0a7791f4 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t08_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t12_r01.counters.csv | 3010 | 26 lines | 571ffe668f36c42b86268fec8204d78863d5fa7a0eda3fbbe7ac57ff0952a9d0 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t12_r01.stderr.txt | 2194 | 1 lines | d9d77b2e4d8b2db8d342038430671a81176fd90f8d4667663b384fb7aca94013 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t12_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t16_r01.counters.csv | 2893 | 25 lines | 6e41f12eb2a373b6e86466902a962dd05cfb50a2b7fb13d7eca4c215e82208b5 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t16_r01.stderr.txt | 2760 | 1 lines | 3105567803b3a74956daba219fae664769503c01314009cf1fc0707350731036 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/raw/inference_t16_r01.stdout.txt | 50 | 1 lines | aa3de9ac69f78c38b384ad400e6a6a62a3e9194b3cd051e2ec778e3ea02a7e22 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/results.csv | 16614 | 12 lines | 9a4001fbfda9b577225793e17de5de66b106fbc245ee449c237fd35a8619d191 |
| benchmarks/cpu_parallelization/runs/20261216T184937Z/summary.json | 35456 | 13 items, run_id,model,model_bytes,cpu,logical_processors,power_scheme,kernel_repetitions,kernel_iterations_per_repetition,inference_repetitions,inference_tokens | 1722da177ed96894b60e6c8dc96f54cb836c6c79ff1206b21abd045a03c50126 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/engine_version.txt | 52 | 1 lines | 5d8c445e2dc1c3b7b3aa7f87bbda53ce3c8358891f7be0947b13941cba729969 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r01.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 698ab9b5aaf9d6140b3f0c0a2de82cbe5d2b990e3872c9ac58876d11dae0eeff |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r02.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 932c64059c5ec5fe866764905b1f7efee5b820216d53fbd599ebccfad47e1d2a |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r03.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 09194721b31d0413e45f0f1193e41682779a12a3bed46841b37a60496d8fdc86 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r04.metadata.json | 769 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 6a5628c14f31932bcc16a8dfbaa12322e23c9759ede225cef4c9374bffac9761 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r05.metadata.json | 772 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 1a7017c4b18f8463be709cf1e09b4e86f71674d540bffc93b4b39606f306882d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t01_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r01.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | ea124ee94ce18ebb86bb64dede60ce9957d9e138c62d9f5e7a837cfed6665e74 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r02.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 0e053e5f269387a358f0dcb2bc0f419880a535ada21de656aecf76e61936fa70 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r03.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 6b5be4e6c9f0024f2e4b357a060f027738368297972bbb91277b798133d7fec1 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r04.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 9437bc960c2ddd24101a96f0f4d9235c230f987088eb5595b8994d0a5c6682c2 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r05.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | a86b64139535f736f293ea9acf33a686931eee4b004f3c1c659e4d07eb55e51d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t02_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r01.metadata.json | 768 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | ff0a6bbc7aacc9b8ef9f19cf68cf4e26dd20292ac28b1fba187e64823aeaf031 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r02.metadata.json | 766 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | f7b8d24b15aafb6179903a2cd46c5fa7302a07fb1c3e87a5d39eb3e3f7f7bec8 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r03.metadata.json | 767 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 425a96c4a8d385c87612d3e7d282840fd1d5602f493da5a8a29c620528140e36 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r04.metadata.json | 767 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 9ff98335596914687d916c94ce56aca99aeb28bb2d017bb565028b943086b6dd |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r05.metadata.json | 769 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 449b8c84ac27e3933d715bc20a7ed06fbbfe41c069042a05765c77cccfd85968 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t04_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r01.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | db155ec761cbf183006d22fa66e936a9b995ec6a00ff868443d70f39354fcda2 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r02.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 626e8050c923273349f6727090be0548030b69373db78a3b4ab4d75a9dc2874d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r03.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | a83f28560bc7e0409ba2f448d6f8fb3052eb5adb46419416af110f5bfe87771e |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r04.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 12149f62a057fa1f9f7cc22d29d3e3efce4890a59cb2f1306f7122fe800dd48e |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r05.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 3841ae3a90fe2f1a8dbe872a5d10d634b2a0a2bee600931d3873d29f5e193500 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t08_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r01.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 925313644219f2ad3a3b739eb0dfb48158ecd306df0b48eb00cde8829604248e |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r02.metadata.json | 772 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | fb94e8cbd5107c24bc4dbc4edfa8cfab59fea5c059ba4ff96bafcfb1f0c73a79 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r03.metadata.json | 769 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 77a987643fb3b92d48845265de9de923000e77a3367d221037890949a78c91cb |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r04.metadata.json | 772 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | a7ee7fbcf6ee1526e0a0f2820af12f4e4956f39f9bb543bbc567318bebda5949 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r05.metadata.json | 772 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 28c0090697137c2d24d14a71ba96913b9f6c5897eb40c78c031938ffb3d598cd |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t12_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r01.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 47bea761fdfd7c765e54e9f9ea1a125a27a92d46f5d6d7fa4c720b8976602359 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r02.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | abfdeba4030514328c1df5328de80c1ddcde235fb2d8d0001ab074b1a0b46141 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r03.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 4500ed81c15f63c2ac65ab89734ce607575d3b56ec712000adb4be5dc6d96229 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r04.metadata.json | 769 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 8955976b3ee5d27cf6198d6e14cbcc9e0d63bf7b98e745909c4e69eac1f27b4a |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r05.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | a28061772ed6deea861aa71ae29de847db25390461a14ad3121a91a6eb0a1e9e |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/t16_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_01.metadata.json | 245 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 51f2fdaa617019e3ee98458724b8f346a28af536bcc4d5f6b239ce47f7edb35f |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_02.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | b885fac524f0a87133f3a6cb37d8708a3bce1455b3f4f6b703481e60b0067f8b |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_03.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 8010808520204a891a56034ebec960ecf8e3c1946bf24f3e0f6d6b3907c6fbd7 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_04.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 8195bc7e925b2ce2c22ba8308224ce5f8b2f6e896231a3d413124e752041e151 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_server.log | 127 | 1 lines | dc5c45413af545c7ed4331c269db17afebf2a758e0545e59b12f83a51cf7c9b5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_01_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_01.metadata.json | 244 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 1e7450d31bf25d3fc50d3d06bd5cd0b681f81ab87751cb2221fd0145906c4017 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_02.metadata.json | 245 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 3a3e8f7f5cd96c2027e658824002f5394a6b59f30a65d6d3f38a6f02226762ca |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_03.metadata.json | 245 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 0ac18e580eb624ba5efb6a454aa6e3840b858db2137bd2e4a3315524d01f28a1 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_04.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 53ecb67511984b91794a8bcc7035d7c4fb715a17d42b848f646f17cc9dcbca63 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_server.log | 128 | 1 lines | 35f54cdcfcd7d79aaf402c4e84c1ee691fe1b94c6f8ea2862796b452b8004c08 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_02_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_01.metadata.json | 244 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 7c60d5dc39ff71568d00ef6ffc500c6da5a46e5759981d433663089a744d45e7 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_02.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | c2037abd37a3c801fdfd0a9ffd07e6b6a93d0fd4eef7582551bb186a6f4833a2 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_03.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | eddf33c13227068d077e97117db11554fb8047ad9399fafe3cb82591f4fd2351 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_04.metadata.json | 244 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | aac8c1c16604447ab434e5794d7e9d49e2053a3ff4210151573a9c4731f76d5a |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_server.log | 128 | 1 lines | 26858492f699c6978c3d186b9a790a25478875c7dc4ea502d624c1769e97058e |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_04_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_01.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 4265d3330e557c198c451abc68b57b51150dc5ac0f452f4bc7839b6f941e0e69 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_02.metadata.json | 239 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | cd9a32f2f7b3458f49989289a74b82f4c785b5f36fa5a6131d25fce580350aee |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_03.metadata.json | 239 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 4ae7987874da1dc1dc6985260391e461c3ac743024df0fc3aba91b39700c6dd2 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_04.metadata.json | 241 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | c9583447a5d49a33d46f7e84c5bd7b390b90d826f5046795ba3b8ae2ed6dc405 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_server.log | 128 | 1 lines | 415e8b0499626a8962dd7548fc158529bf25e832b13a3282496e15f140498749 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_08_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_01.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | a9dbb6b9acf87ff2073600f406af89a9f06d9ee44851922444289e533e817e94 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_02.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | d196ffbb12b087afe6eea97713fb2deda8934a201e8e95db606c9316c0013cc1 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_03.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | ff7994f6a2dd9c41ac42bc92adf2a9aa97e670e12e64a8199e81d4d2c33b8390 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_04.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | beb1d38a32b7394c7bda593a9546fca2d05741d4e0853c205eff65a767aac62c |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_server.log | 128 | 1 lines | 3ddd9911e5bffd3c2f724279221cfe4768dbed4acfeed608740e7ebfc0c4a09f |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_12_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_01.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | a49b7dfb5c560e4056750973fcdd48780c7050d004dcd11b8536345a59fbe41f |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_02.metadata.json | 240 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | ad10be7b62f3e03123965e148239792bb68b04870dc8b05deaede4ab33e5d3cf |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_03.metadata.json | 240 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | e3c626567a23788d5cea3dc017d2803741e389644dddc834d0e78638fd70f0a7 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_04.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | e972038e1f920bf467df30cc57b40150e3e839d80c7287288c8b21f54b0845d2 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_server.log | 127 | 1 lines | 7679e6f81699f34e8f6dbcb6318f96928807f8940745979d377656c2b10493dd |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/raw/threads_16_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/report.md | 3072 | 61 lines | e7de608829ad5dc533568c79d37c6e45d9f74c23cff6d45aa651e4dcea126948 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/results.csv | 3864 | 31 lines | cfefd11e85fe53446ca991be103c40ed6283a4c7a8f9e7a8dc6730e6ed778092 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/summary.json | 28808 | 3 items, metadata,thread_summary,runs | 38af19fb8037f0c4fe51adf79d3b7c3382297339ce58ba4a3cb343e2428e604a |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/threads_mean_tps.svg | 4085 | 51 lines | aa3d56897c71cab2ad3c61fed8c2df1021bf9e7236486a79dfaf8ad8c78f7169 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/threads_median_tps.svg | 4087 | 51 lines | d512fd01ff505ee3f6bb724687818e7fa91fd5a9073cbf9eae3bf50b458b6430 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/threads_ttft.svg | 2523 | 33 lines | 399de322bd7426be0d0cff8181d79752d58612ab2453db2ae478f9c7db4f4674 |
| benchmarks/cpu_parallelization/thread_sweep_after_fix/20261216T185653Z_aa46c492/threads_variability.svg | 2539 | 33 lines | 709cf3da64a2a117a1f7a2c4578988eed8d4c9794e1a6f58f02fc448e443643f |
| benchmarks/cpu_thread_sweep/runs/20261216T144442Z_b24dcdf6/engine_version.txt | 52 | 1 lines | 5d8c445e2dc1c3b7b3aa7f87bbda53ce3c8358891f7be0947b13941cba729969 |
| benchmarks/cpu_thread_sweep/runs/20261216T144442Z_b24dcdf6/raw/validation.request.json | 426 | 5 items, model,messages,max_tokens,temperature,stream | 4c8b971925add1ee4aa347d787c7bfc068c17472f41e135d9042ee740282c527 |
| benchmarks/cpu_thread_sweep/runs/20261216T144442Z_b24dcdf6/raw/validation.sse | 1369 | 10 events, DONE True | 0e9e9d666d1325ea0b15d870721ddc974b98e701bf0d46716c70028c2af3a29a |
| benchmarks/cpu_thread_sweep/runs/20261216T144442Z_b24dcdf6/raw/validation_server.log | 128 | 1 lines | 93523eae142d79dc3320613c8d0cd8869bdf308a717b065ed973170eb26d9231 |
| benchmarks/cpu_thread_sweep/runs/20261216T144442Z_b24dcdf6/raw/validation_server_exit.json | 56 | 2 items, exit_code,stopped_intentionally | 8c628e6b3e1af7c1ee7706008d8f288704aa93e96d6cb0cba4f4c0ea9951a096 |
| benchmarks/cpu_thread_sweep/runs/20261216T144442Z_b24dcdf6/validation.csv | 348 | 2 lines | c858ce20e5ebb76699b98941ebf389d28b91fde1bc271007dac7e70f557b3df3 |
| benchmarks/cpu_thread_sweep/runs/20261216T144442Z_b24dcdf6/validation.json | 1099 | 5 items, status,command,startup_s,row,raw_sse_bytes | 5fdcf4bed7eb86e66dfd7579655a6e70893b00913f390ab7549b484705a572ba |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/engine_version.txt | 52 | 1 lines | 5d8c445e2dc1c3b7b3aa7f87bbda53ce3c8358891f7be0947b13941cba729969 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r01.metadata.json | 769 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | f675f2598fd6832a392fd6a627a104cdbcaf54c877ca8fc32cebe24e7bc9ccec |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r02.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 1ac40f62f3e347273c5c8fbcf6ed11060e93e1c79460dd6a3cda19694913b106 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r03.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 4b4b0c30f6476961282c3fb9a8ba57f83e2d513da38c2ae4dad1697dbdb3558c |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r04.metadata.json | 768 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 8cda2d53e71c9472db32ac4d0dcdf7ce1fc2e7126b731d4250c8516374a4f55f |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r05.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 5bf83858a1d49576143d9f01e6c92c96683e984ca999b5c94a98e4dfe3dd02ab |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t01_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r01.metadata.json | 769 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 8c48f729ab5bf5a11e5eac249a117bb8819e314e7daa10205723b03b1f261fbe |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r02.metadata.json | 767 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 70c86cf6985339b14c587f4e9065c8e8fa8d5f4cd16824e7f40a7073c09d40c3 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r03.metadata.json | 770 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | d7bf90e7e305eafe781645356619a264cb9e3ef032894a9df93c49a0197b5c1b |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r04.metadata.json | 769 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 4bb12fc0eb8fcf1142a5f786429ce6d665d3b4e1be6d99db56f1279f25d67805 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r05.metadata.json | 771 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | d9494904d1218f21b669aa01bf92ed15a0b2ee0f140f891b2fdd6ac83c461f36 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t02_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r01.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 28a9d67a2a9bcc170b7f3c01f1fc3b9bba1263054662990c1aff86fa206401b4 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r02.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 6e960ea6eed026a86bb891e85e317cf45d76f46a4bc8959dd4ce8a286b85868e |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r03.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 5e5f920bcf32b504fdf473994d61ea32619631ddf2afd9886ad251582417722a |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r04.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 11350c438df0874e9f817ec7500f12f005067f3518561921b2fee7ee15cf7172 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r05.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 3ba7f5998ecd015d73e156ba6dba715a41fcacad980a23403d5f2579d0ef3c67 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t04_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r01.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | fdd1253150dbf872665be42faa05119217f0a6af7f237b160d38ca7c34c015e2 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r02.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | bd81c2fc6993ed2e5b660f1018febc138ccd0589d86085debf208b8845308663 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r03.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 69a5097aebb364bf6bf7f97b74ac46291200d1f5a074a2f763657a2a846c05ef |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r04.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | d2641f489dc4ff80b6f6b64c84a75e59386b652af5c906eb16c7bdb551077854 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r05.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 08a20efbfbacdcc47eb07667ed758e7b2bb62c808dfbb23d1385522e36bebff2 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t08_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r01.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | aca74e56f82b51f9dfb65743baa24ee52d023ba9379ab76ea4ab7c9fd21782e7 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r02.metadata.json | 772 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | ab487e210b177fe36d1a959cb9a914f86fc3a8b4381d167a75c4eaea2e24ffa6 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r03.metadata.json | 772 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | d1b1b4aa1c1cefb8b132a2f5d2cd0024f16b3d3773ccaa8e4db8cf711a50b128 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r04.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 167af578412714ef9a27b6f1106c18fe747c24e5efb5fa03763ad7b6eb0f728d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r05.metadata.json | 774 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | ae6c63d37240962076691ed9f385adddb8d97d5dd7dd1aabfbce728236140f77 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t12_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r01.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 6f8e11d415c98bd86632918b4550e9fedf5ff57bc3e5703a30676ea969f846cf |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r01.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r01.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r02.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | fc73b7b1c4aa00e6f457f099ce3916adeea23b7e5d8dcc5de68367c1b40015bb |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r02.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r02.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r03.metadata.json | 776 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 24ce73698c0143061c986cccc41cb4ad49d7c14f0dfd3d0135c206c2a03fc774 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r03.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r03.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r04.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | a92463bbb62d4d8d964d937c73d4b1a1e196158d949f845a95923f02d308850b |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r04.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r04.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r05.metadata.json | 775 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 76936cc1214b10cac1741da9727d52b207f22d085e6ffc046600e4bcf84b70c9 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r05.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/t16_r05.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_01.metadata.json | 237 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 207ea845f3967bdbf274530a725606419c166e2c82e27e7ec39a33003e9b196a |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_02.metadata.json | 240 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 88610f93ee87d2a4a359b5a13d0463e9effecda5a87f01f9d59a0cf7d2d01548 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_03.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 1700b8f8617b17c9c2f2d3cebf1e68c308773cde0ef834eb83d1507ce804f6d5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_04.metadata.json | 244 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 444f7afd12cc53c835a2a830cbd60544fe50a1f9cabd8099288481ed82a89703 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_server.log | 128 | 1 lines | dfbcd6e2e68c06b041487d8725b3a6a8e4c89b2093730f6a300e67373dfca6f6 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_01_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_01.metadata.json | 241 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 7bdf085f058c22c43fb31853e0226b6655fa9f9f650ef6a12455e7dca0b9d890 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_02.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 2c7ad06e65d59477f1a46a7b8d50192b563285d78398888b6329eb42c88cb608 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_03.metadata.json | 240 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | b3f9e21301dcf37860f0c0723f2ad20ad5acf7620938c848114a1e116aade864 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_04.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 8905b534b4663265724307f4234823935fdab8c3c7974276684e1beb1faaf6a4 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_server.log | 127 | 1 lines | e71d8d19f54853dded78e0e278bbc709a1646e0543dd236ceac18042be11c0c7 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_02_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_01.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 2e2e9954b2dedf89d1f81bf77989b98158b6835f7251ab1cd6adabb052f8227b |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_02.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 950fdea607938da5016f4754948786d4f213931a7baea1f2673ad1b0ec390c7f |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_03.metadata.json | 241 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 1edc3a9a051cfada208b13f5b3dd1dea5d2fdec94e17d200fb3c4bdd3c91b21f |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_04.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | f09af0b6950346bb11863cf0c8e5f7e09f7c0a26a3e5410fd41d9982ffeee93b |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_server.log | 128 | 1 lines | afc0b4d789c7f2388744672575ec9907b0b2ae33112fccd539aaef9c1883934b |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_04_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_01.metadata.json | 240 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 7de9203d167c7fd790fda96b5ccc2c0be996287f26ff4715ad9d5f8ee0bf4cec |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_02.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 5a5e6205dd2d3e85dea98027365cc08a9665512110e3d0d08139a2abe3cde3d9 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_03.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 2e5c67ea465e98415bd6e82daa0080a72c4bc7b64e396f9d493109a0c92236d9 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_04.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 0bade338da713ad8c6f1c56c4b89dfed0ee46872f2f032180892a71950be0a43 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_server.log | 128 | 1 lines | 0e73e35b25c48e0a62db77afe7bee0b78cf1749f2fb605637eb0f6d284852d15 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_08_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_01.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | a7528fa5926e9222e0004b5d246e3008589a35942dc544a3783cdef5fdf6d504 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_02.metadata.json | 239 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | a00225a904c60e1d5f2e7e8440468baa7a3d70edaa059e630770c4015dd1e052 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_03.metadata.json | 244 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 0c397b74d4d6d4a2fe1840ebc7193e4ea8d1491fcbbc081e83072e165280788b |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_04.metadata.json | 243 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 20115c87de4f96b7fb14b9ec4a120afa33bc63e8c86c991f3978282ffdfdde80 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_server.log | 128 | 1 lines | fea3485a8a4b86fe38423d7e4aaab93d5c4bfc162ebafca7fb318943d58780c9 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_12_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_01.metadata.json | 240 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 2b573ef2af9d31ee49bd907cb94901ff0d78e99a98451b433b58a82a3559f219 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_01.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | bfc6dc49da4dadeb78800b361dd9033f90ef47163549a83b5793ae4d4e541323 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_01.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_02.metadata.json | 245 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | 06aede1555090cb7c3a1a95b0832fccd23ced7c57b1b2384260e867a116a6483 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_02.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | ec876284989bfc710d3bf1f812f2878f5fa28bd2740967acd6c40798382d0361 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_02.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_03.metadata.json | 245 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | e0a5ddbc9b62532b6fe97f5ad74e12d06b6071e19af66b069a1af8252b0a383b |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_03.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | c0d5b9ca48cc33b09b91dc5ff8ed8de7a2dad07207852f49424db8588740ff97 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_03.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_04.metadata.json | 242 | 9 items, request_exit_code,http_status,done,generated_tokens,ttft_s,generation_s,peak_ram_mb,cpu_end_s,error | ac72cb0d06bc56396be5e6793fcab34536f6dfaa4c0ee88ad28e1605cc1dcd5e |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_04.request.json | 220 | 5 items, model,messages,max_tokens,temperature,stream | b3b0b4534f34b25ba16c8b71245103f212f88b144a20a0d5e30a0af44d683d34 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_cache_reset_04.sse | 304 | 3 events, DONE True | 225e2b7f36f3e470865594526c44dfd257805c241ed3462ed61d75971001afc5 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_server.log | 128 | 1 lines | c9a3fbd0009c4a9529cc8ca5fc84a5d08da899712c4579f357032fc43c8c565d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/raw/threads_16_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/report.md | 3113 | 61 lines | 431fcc68e8549dd53c066984949967a347f396487ad667a835d3769543248272 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/results.csv | 3941 | 31 lines | 4a7d31a5472ebd8e2aa80bf4b6e0d3e9e0bbbc1b2ca6d0c27af0ce2cafb00fe7 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/summary.json | 29481 | 3 items, metadata,thread_summary,runs | 335382325c2b0f58218c911443b495ed1c3ef81802f7011320b174867f013545 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/threads_mean_tps.svg | 4085 | 51 lines | 5e46e75c1d3cc70a295f2ddb06e9f0a6506214250aec17620204d92d869d0ab3 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/threads_median_tps.svg | 4087 | 51 lines | 696ea1663fe8c83c8b3ea2c04f93fad69fe1571ed6cfdce53ea00fa0848c392a |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/threads_ttft.svg | 2526 | 33 lines | fd9d8d2f37c76cb336636923497c004c4ae608758f322e2c223c8777ddb81bd7 |
| benchmarks/cpu_thread_sweep/runs/20261216T144552Z_b3706694/threads_variability.svg | 2544 | 33 lines | 4154bcb9612ac01dc48f651e00c0b3d5a5353119bb080102a3bfc453e9b9ae32 |
| benchmarks/cpu_thread_sweep/strict_benchmark.py | 32983 | 591 lines | b3b03e2209e12f8a9802c44e961c1881c99ad3454a9548ba0c42d3d3776565a8 |
| benchmarks/cuda_persistent_pipeline/compare_cpu_gpu.py | 9639 | 119 lines | 91bd8c33d2b4b566c7316ef248b6f2118d78688961c03cfd3f7645c62771e087 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r1.metadata.json | 758 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 8db1d020c8c4ac0ec3bd7acd7f5af9fab7123a29caef4d29e5a30edac9cabc82 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r2.metadata.json | 761 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 3664b94feffcd78b828f1ed0dbb3b8daec9115058c076edf0f49f6954642ab51 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r3.metadata.json | 760 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 422b1b2d492d280d22a6d258e3b8446e83b819bbd1b08954e6d0e8557f1f7524 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r4.metadata.json | 761 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | e1e78a8e308a53e83a584f9ee73101ccf424097b72eddb73b088ff7eedb0bce2 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r5.metadata.json | 761 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | cd37dd523c26c30a52236ca0994bd6eb2b879fbe9e6d7fdeaf545520622e30ff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_r5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset1.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset1.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_server.log | 128 | 1 lines | 9dcae68c0c9e29cdb8bee282134cf23ec49ecdf5ff4419b24359438eb30d5293 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/01_cpu8_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r1.metadata.json | 758 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | b6c6c52bee14c4740cd592523c66e6f125db27a2dac4ab04c1005658b0edf10a |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r2.metadata.json | 758 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | c614341f82820412b29ef33c378ec5868618c3c06fa209f95e6316b74eb9fe2d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r3.metadata.json | 757 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 1fb2697672a1c5b3fdf87cbb9b0471dc53a1f2c47fcd0e033d6f93f81a9fb781 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r4.metadata.json | 758 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 7cf495e1bcdf923769cf4ef03ae5c618aeb28535beb8707adffabf54c6918641 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r5.metadata.json | 758 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | b880080a589c3adc8e799e5034c94a070c7e1fc6b55851df8364af99fec83a10 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_r5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset1.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset1.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_server.log | 285 | 1 lines | e70c64b2b43815acc4ce714c864563797b8f1f63afb85baf98b5a6b3b76fc247 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/02_gpu_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r1.metadata.json | 765 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 5e6711fece1e39c908f7d1b8f1a13dd560bbf6e2319a57eee318190d4fb9bc74 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r2.metadata.json | 763 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 9ca4c5bb70ec0c23a4fdd7531db2396e990ec1ea476eb7942e3f779f6eedb915 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r3.metadata.json | 765 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 74f18a41a359cf6cead59dccf57bc264916ea3b7441ed39058e5d7193d10365b |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r4.metadata.json | 764 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 8f364e8368f3c66b4ce7fdd45f1b9aab81ecc7b65589fec32bdce41db6d1e5a6 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r5.metadata.json | 764 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | efa4fa4f02edd24fe64ba35113db005f271d32289d2118e0a6d3f4530057760c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_r5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset1.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset1.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_server.log | 128 | 1 lines | 49126a9d02db47f9181ed26f3f9be8dc23b188e0e49d1f4148027f840dc7de13 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/03_cpu12_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r1.metadata.json | 762 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | dd91913ef8e3471700f20089896dd432a4e3eabc879af52ef35fcfe5af4fd996 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r2.metadata.json | 761 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | a301246c5a5aa9c6d7a513fc39fb2a4b5a491c62b3f3f3236b416d6eead2da9e |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r3.metadata.json | 762 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 9522fbccfcbcc503ae0f031de4d3db2ca0e9ff77cd94347ec1b8fe8b7b4bacf1 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_r4.sse | 0 | 0 events, DONE False | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_reset1.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_reset1.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_server.log | 128 | 1 lines | d8b1fed83f8680b008afcd8ced06d0134e272d60f6665de6e3cafe33007b56a0 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T204845Z_2f0ad392/raw/04_cpu8_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/gpu_samples.csv | 22154 | 468 lines | b6e29c7cf9e5b1faaa6a950333a19626a970fa5ee8c488c0fc3ae44671d81ed0 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r1.metadata.json | 762 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 9746e8ea218dc8493f2dd8d0bc6e0b0fdd8f784c6259a9b62e79763cd5399afb |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r2.metadata.json | 762 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | c8cdf64b1e789a2eaf4b290e85fbf056ff8bb412e6d9d3f4123163e808decfb0 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r3.metadata.json | 762 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 4c8fd594f36b7a67a36e045be9ec8046a161c12f44ba13f12dcc8be4c964b202 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r4.metadata.json | 762 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | c36b1caf5cea4ac4ac45adc0b908958b444efb35da733544ebf07b6132292dd6 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r5.metadata.json | 761 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 3549c27aa5466cad2d2c4378126048cdf34975d4540d5bcc8208b795bc701b2a |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_r5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset1.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset1.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_server.log | 128 | 1 lines | 1dda2b5e008bacd6aa1c4c13efc49c4fb34012bde30bf3ae6f3c915448102f35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/01_cpu8_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r1.metadata.json | 758 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 8ab793fa4c2fbf76f5121c7f458ccef4037eade6bf52197e568c1307e750755c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r2.metadata.json | 757 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 26404063d7075643d77bdbf31142b9eb3edf4d54c48a9f047198d8c8907eb3bb |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r3.metadata.json | 758 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 4747b28c9891dcd59251c9e34fa04e04bfadb6ace2ad2dd5da9ddcbcd9cba0da |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r4.metadata.json | 757 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 8cc32630f44a7dc7bec082728d9b6136a4ca3640696d21b40eaaf9300f6cc968 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r5.metadata.json | 756 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | a1d12a44971170e30ee1fc3e4970e92f90cefea5fa58370d7935ca8108d0ab4f |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_r5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset1.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset1.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_server.log | 285 | 1 lines | c63ea3f73ad8763c022bbcb22059a4c57918d0cf5bfcaf314d840e6014a3acdf |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r1.metadata.json | 765 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 761ef697bac3074ffbf213c143c90ae22fff372cb44673406ecc703a14290c95 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r2.metadata.json | 764 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 9b7c6bab9a014c46ccac687c01467035b826afa1613d7e3a3a95a8fe821c81c8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r3.metadata.json | 764 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 61d0184a4c27b584e8a1903085ab945d850d0fdc71ef0ae4c6db2aef7ef701ee |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r4.metadata.json | 765 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | d1059ebdb2d646adc417440d132fe0b185611a06b2aaccbdeb381eece5bd34b8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r5.metadata.json | 765 | 21 items, run_id,threads,repetition,status,request_exit_code,http_status,server_exit_code,server_stopped_intentionally,model_loading_s,warmup_s | 77f2bd2f30de82b05e2dfbb7bdeeac6f65c4ba55f6fc95cb4d0f7102a10bea93 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_r5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset1.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset1.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_server.log | 128 | 1 lines | 6305298d2c8b327521b5d7b39c98a094242f3078f3d05c3292c147b16710b5ff |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_warmup.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/03_cpu12_warmup.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/report.md | 1357 | 18 lines | 30bce0c8aaadd813be92d2dd0b0e11e9a03be6a5788f56becaeb9d0ca98f1d00 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/results.csv | 2090 | 16 lines | 8e1cc9fff28f8f9f730d577b292c6948e0bf32132d547ef9bf8d221ade3c5733 |
| benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/summary.json | 14505 | 3 items, metadata,summary,runs | f922b58b334a66fb715cdd36f7be08af6fde3b970c10285a91461f79b8c49fc6 |
| benchmarks/cuda_persistent_pipeline_step8.md | 11166 | 82 lines | 7771b97de88eb09f9e35fc368fbb9e20bad5d19ec06e6836b460edca624e4aa1 |
| benchmarks/cuda_persistent_pipeline_validation.md | 3178 | 28 lines | f3d9729c81fc23c497992e33f30eb7615ca9ee66bff2a90ccb48058495bfea5d |
| benchmarks/flash_256_32.json | 15523 | 10 items, list | d4606db3e10291aeaeeb9c2cdfe8e5e6689c7ace9a79ea8fedf913276d9a6e97 |
| benchmarks/flash_640_16.json | 20570 | 14 items, list | 420c2e3f96815847f9523cb14d0e747c689a201669aadb32b8277a5c4efd183b |
| benchmarks/flash_640_48.json | 22895 | 14 items, list | 7a0edd3e2351a4bbbadc1694e516bce0a5c9911e1af31c6cc9c00c9b3967c044 |
| benchmarks/flash_compare.md | 1644 | 19 lines | 7378ade4e2ad798564f74b27615b9e3c8ee9f4e6e86900086d13049b887de36f |
| benchmarks/flash_compare.py | 2137 | 36 lines | a31934d156429329c3526452779c4cbdfcdeebb92786839836167539ecd9f6c8 |
| benchmarks/hybrid_local.json | 4690 | 8 items, model,prompt,token_limit,threads,warmup_index,runs,baseline,hybrid | 0b0befa77be54ebaf201716708739868093a36c412363f8c28a06e7b764a4151 |
| benchmarks/hybrid_local.py | 1854 | 41 lines | 92d947e4fb30bd7c9a7a31f7d85ac9209decc2b006c8ab0d37060a27cda6ca45 |
| benchmarks/mixtral_8x7b_results.jsonl | 5365 | 7 items, list | 6f48083bc5944b4b56023a9b8390fdbd9c1c24f41204bdbcf68965974a7bb9a1 |
| benchmarks/mixtral_8x7b_results.md | 2373 | 23 lines | a57fb7c5cf327ac3a03131f7f56662acf1edf1e5c6cd3832ce8ec9b2b0cf98eb |
| benchmarks/mtp_hybrid.json | 29582 | 28 items, list | 0493255359ff47e61b2de82e7abb50cf7642e488b78be26a88a00b09c9a2e299 |
| benchmarks/mtp_hybrid.md | 1631 | 19 lines | 2ea9b2c162997f4235131cb9fb22b0914281eeeb2d7491967500d94f95f45bcb |
| benchmarks/mtp_hybrid.py | 2803 | 45 lines | 8215246115eb6c73270347723e5f784f5e32b2679ccda9d29c3314b48e6a5375 |
| benchmarks/step10_compare.py | 4799 | 78 lines | 31dcf410e2b6df51c9b5950722cb760f1a800d757065a672b8fd052017652f74 |
| benchmarks/step10_prefetch_architecture_audit.md | 3476 | 37 lines | 5112eab5b749e0c2a24fa2674e30dbfb613a564050013a0978b35dcee6ff5b25 |
| benchmarks/step10_prefetch_report.md | 14344 | 104 lines | 478ddd2244dc02aa49829492fef4b084e0b8238e6a52980ff20330746f7e7a00 |
| benchmarks/step10_pressure.txt | 5663 | 81 lines | ab7ae77410aaf247650af74c29da6ca211dc7392ac487dd7b1f16bd4e3fb5bea |
| benchmarks/step10_pressure_final.txt | 6039 | 82 lines | 33bfbbee475e1ccdf275f3bf5fbf2c6bf7158a287f7e610666ab8215e7466133 |
| benchmarks/step10_runs/.gitignore | 13 | 1 lines | 08807b763d3a0ef7776594390e200b19d5b31af6fe78593600eb8018cd776343 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_030105/hybrid/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_030105/hybrid/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_030105/hybrid/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_030105/hybrid/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_030105/hybrid/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_030105/hybrid/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_030105/hybrid/8192_0.sse | 0 | 0 events, DONE False | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/step10_runs/20261217_030105/hybrid/args.json | 239 | 13 items, list | 8310d8cadb3fd341e4dbba795aaa9c85d5b9de7705382f58dc7d96c1bec6556d |
| benchmarks/step10_runs/20261217_030105/hybrid/gpu.csv | 379806 | 9995 lines | 70a388914fb21fce690d8ff399c83fdca8b418e4e5f7bd4abd7f4790dc20f3c8 |
| benchmarks/step10_runs/20261217_030105/hybrid/server.log | 4086 | 27 lines | 271ce54cc138354d1f1177e7b8af7c6b489f41db945404c971ff39e59b2b4ebf |
| benchmarks/step10_runs/20261217_030105/hybrid/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_030105/hybrid/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_030105/rows.json | 13514 | 25 items, list | 9909758bedfd3662c5dc261a11526fc63c005ad0dc39b7784f408a20df90d7b3 |
| benchmarks/step10_runs/20261217_042601/cpu/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/cpu/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/cpu/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/cpu/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/cpu/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/cpu/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/cpu/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/cpu/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/cpu/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/cpu/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/cpu/args.json | 238 | 13 items, list | af83866c9ff2ed2d885bf697ab42f23a6bc868404937524a3396f6be1f4859ee |
| benchmarks/step10_runs/20261217_042601/cpu/gpu.csv | 3528 | 98 lines | 688e9321e7072b867ed8709043e4a28ceeca588c5f8aba5120f4eaef0a728441 |
| benchmarks/step10_runs/20261217_042601/cpu/server.log | 917 | 7 lines | ac3f7e176cae73c0ba3a83782e72a8eb4c24938d67a6f9a81c25d329447022b0 |
| benchmarks/step10_runs/20261217_042601/cpu/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_042601/cpu/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_042601/off/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/off/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/off/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/off/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/off/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/off/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/off/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/off/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/off/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/off/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/off/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/off/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/off/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/off/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/off/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/off/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/off/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/off/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/off/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/off/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/off/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/off/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/off/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/off/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/off/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/off/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/off/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/off/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/off/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/off/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/off/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/off/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/off/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/off/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/off/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/off/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/off/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/off/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/off/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/off/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/off/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/off/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/off/8192_0.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/off/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/off/8192_1.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/off/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/off/8192_2.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/off/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/off/8192_3.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/off/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/off/8192_4.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/off/args.json | 404 | 21 items, list | 48f6076abc40ac1a1fb16a0767d98516c00faa57495d7dfde94b58dd2611ef78 |
| benchmarks/step10_runs/20261217_042601/off/gpu.csv | 110273 | 2902 lines | dbba4ebaab5b39bdbf28ab12a46f41f81469fcce417521f106b55df230826ef8 |
| benchmarks/step10_runs/20261217_042601/off/server.log | 15455 | 63 lines | 1aa2022c78499296309b9a9b8dcbf1594a214b49af8213fc4cc9adb9c093ae13 |
| benchmarks/step10_runs/20261217_042601/off/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_042601/off/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_042601/on/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/on/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/on/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/on/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/on/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/on/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/on/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/on/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/on/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_042601/on/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_042601/on/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/on/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/on/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/on/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/on/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/on/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/on/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/on/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/on/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/on/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/on/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/on/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/on/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/on/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/on/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/on/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/on/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/on/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/on/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_042601/on/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_042601/on/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/on/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/on/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/on/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/on/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_042601/on/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/on/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/on/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/on/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/on/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_042601/on/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_042601/on/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/on/8192_0.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/on/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/on/8192_1.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/on/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/on/8192_2.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/on/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/on/8192_3.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/on/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_042601/on/8192_4.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_042601/on/args.json | 402 | 21 items, list | c14958953f40e651284ea793d30a8a5dc0c10ce20e29520863c24b70802fb306 |
| benchmarks/step10_runs/20261217_042601/on/gpu.csv | 111792 | 2942 lines | fc0900aaecc82c2455ac8d30f79aae98821a6ce6c5594437f3fdeab8567f954d |
| benchmarks/step10_runs/20261217_042601/on/server.log | 15829 | 63 lines | a53e56a2242ed30b49932826e27419c0ac984044d46b1354e9e24414216f2a1e |
| benchmarks/step10_runs/20261217_042601/on/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_042601/on/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_off/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_off/args.json | 411 | 21 items, list | 18bae0acf7668b38be459caf39856875067128b309dc09c906ad8412c89e8e47 |
| benchmarks/step10_runs/20261217_042601/pressure_off/gpu.csv | 834 | 22 lines | 62eb18064705d60602b1f4030c2732f065b714710918f9740bd94fb6b5666542 |
| benchmarks/step10_runs/20261217_042601/pressure_off/server.log | 3244 | 13 lines | f173a41c61409337fabcff1be5b49e816312d3804bb137cd6b4a2db8a9e4d268 |
| benchmarks/step10_runs/20261217_042601/pressure_off/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_042601/pressure_off/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_042601/pressure_on/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_042601/pressure_on/args.json | 409 | 21 items, list | 953ee690ab6c0f176a842f61e36d458886bb524022adf69c74315739caab1d5f |
| benchmarks/step10_runs/20261217_042601/pressure_on/gpu.csv | 947 | 25 lines | aa14cc698aef81b99635866e871e8fb4a46076b42a2f06fc60564836b8c54cf9 |
| benchmarks/step10_runs/20261217_042601/pressure_on/server.log | 3394 | 13 lines | 43d4d9af595ebc0f08acb47ed6a0b23f4044f3ddada45e4007ddd0921c2c33b0 |
| benchmarks/step10_runs/20261217_042601/pressure_on/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_042601/pressure_on/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_042601/rows.json | 87948 | 75 items, list | 2d92206ea7f51239de940491176f26d546f9fde9cad2b91e191dbca743db841a |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step10_runs/20261217_051636/hybrid/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_051636/hybrid/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step10_runs/20261217_051636/hybrid/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step10_runs/20261217_051636/hybrid/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step10_runs/20261217_051636/hybrid/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_0.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_1.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_2.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_3.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step10_runs/20261217_051636/hybrid/8192_4.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step10_runs/20261217_051636/hybrid/args.json | 238 | 13 items, list | 0315046772bbc15586ea58e7a2caade794b24f703578c0df38bd1430c03c5b1f |
| benchmarks/step10_runs/20261217_051636/hybrid/gpu.csv | 382352 | 10062 lines | 84502078310add65ab66d2df110ac61c9f407b79344c3acbc33436394214ebee |
| benchmarks/step10_runs/20261217_051636/hybrid/server.log | 4826 | 32 lines | aecf449c38ac474c8a04a316dffe04395eb9f72cb33be6c0ff858ddfe78912dd |
| benchmarks/step10_runs/20261217_051636/hybrid/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_051636/hybrid/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_051636/rows.json | 16247 | 30 items, list | 9441abb9f43d1500e0b29270089b3c8f2bc7d3996821493c7f07b360ce132079 |
| benchmarks/step10_runs/20261217_064159/rows.json | 12483 | 10 items, list | f67a2889878cc8993950637fab4ed5fb3f8e7e007a1f9218604f97426187472f |
| benchmarks/step10_runs/20261217_064159/spill_off/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_off/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_off/args.json | 461 | 25 items, list | 2e3ba46dc454e3df5cfc86f2065154995379d41bb8d2d51b0cbc999ed557c64d |
| benchmarks/step10_runs/20261217_064159/spill_off/gpu.csv | 5962 | 157 lines | fc42d459bc9dc63ecc25daeb4af0200a960a28f3a0feb161cef12b8d547f8815 |
| benchmarks/step10_runs/20261217_064159/spill_off/server.log | 3265 | 13 lines | b0ad828d5e8484a182ba36dca3a53b8614b6243cccc4978b7132f542eefe67da |
| benchmarks/step10_runs/20261217_064159/spill_off/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_064159/spill_off/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_runs/20261217_064159/spill_on/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step10_runs/20261217_064159/spill_on/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step10_runs/20261217_064159/spill_on/args.json | 459 | 25 items, list | a4495db54af379965da2ea9dddebe0765d90929f124942df33462f18ec52ef9e |
| benchmarks/step10_runs/20261217_064159/spill_on/gpu.csv | 5166 | 136 lines | 88891c71ddf8a90b05b4fa870ba159a3a6ab67e7a8ab2a6658f1b63cd3152150 |
| benchmarks/step10_runs/20261217_064159/spill_on/server.log | 3583 | 13 lines | 58156972f1f08df9d0499b0455c4acd924100da5c516c1a9615b20d73624c746 |
| benchmarks/step10_runs/20261217_064159/spill_on/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step10_runs/20261217_064159/spill_on/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step10_summary.py | 1780 | 30 lines | 587ed8bb5986dcc48397dd7874921fb19bf27c0a7e310e20614047db7eeb9120 |
| benchmarks/step11_check.py | 1838 | 30 lines | 04f1ca0dea901c1fa253a3477c34a8e646b6fceaf78737c4258b3dc9833b9eaf |
| benchmarks/step11_compare.py | 5085 | 80 lines | a28c93aa99cc8dfffa19bbd36a1bc6e5f90eb65e9ab3ccb8cdd8ca10b2720313 |
| benchmarks/step11_prefill_architecture_audit.md | 2181 | 9 lines | d37bb9090858382ce8a17d8631d1d8da921635288a1b4e3daafdfc00eec967dc |
| benchmarks/step11_prefill_report.md | 4527 | 28 lines | ac0f0acdbfa7a86223678713c8da533299c2133bc7782cc123e8f22dd341f1b2 |
| benchmarks/step11_runs/.gitignore | 13 | 1 lines | 08807b763d3a0ef7776594390e200b19d5b31af6fe78593600eb8018cd776343 |
| benchmarks/step11_runs/20261217_072952/batch/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_072952/batch/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_072952/batch/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_072952/batch/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_072952/batch/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_072952/batch/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_072952/batch/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_072952/batch/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_072952/batch/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_072952/batch/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_072952/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_072952/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_072952/batch/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_072952/batch/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_072952/batch/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_072952/batch/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_072952/batch/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_072952/batch/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_072952/batch/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_072952/batch/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_072952/batch/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_072952/batch/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_072952/batch/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_072952/batch/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_072952/batch/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_072952/batch/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_072952/batch/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_072952/batch/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_072952/batch/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_072952/batch/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_072952/batch/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_072952/batch/4096_0.sse | 0 | 0 events, DONE False | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| benchmarks/step11_runs/20261217_072952/batch/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_072952/batch/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_072952/batch/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_072952/batch/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_072952/batch/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_072952/batch/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_072952/batch/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_072952/batch/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_072952/batch/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_072952/batch/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_072952/batch/args.json | 481 | 26 items, list | 0ead765ccfe7a71e3cb5348868b4d8a5522aa6920ec6ad0e3e7b0b9c091c36df |
| benchmarks/step11_runs/20261217_072952/batch/gpu.csv | 5773 | 152 lines | 8a68cd9c0573545ca4a1a025a2eaaa4266b038949fb4ea0b73932e69c0841c62 |
| benchmarks/step11_runs/20261217_072952/batch/server.log | 12203 | 64 lines | bdac45260bdadd8c9df4015d898191710c15776afb9c05da3489f5ed5ad34eaa |
| benchmarks/step11_runs/20261217_072952/batch/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step11_runs/20261217_072952/batch/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step11_runs/20261217_072952/rows.json | 28079 | 20 items, list | 422006093074c4a5e60d4949e42cc79cd58e44797bc2e938181cd18aea2c31a6 |
| benchmarks/step11_runs/20261217_073219/batch/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/batch/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/batch/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/batch/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/batch/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/batch/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/batch/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/batch/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/batch/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/batch/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/batch/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/batch/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/batch/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/batch/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/batch/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/batch/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/batch/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/batch/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/batch/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/batch/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/batch/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/batch/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/batch/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/batch/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/batch/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/batch/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/batch/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/batch/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/batch/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/batch/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/batch/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/batch/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/batch/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/batch/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/batch/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/batch/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/batch/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/batch/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/batch/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/batch/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/batch/8192_0.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/batch/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/batch/8192_1.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/batch/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/batch/8192_2.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/batch/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/batch/8192_3.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/batch/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/batch/8192_4.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/batch/args.json | 481 | 26 items, list | 8e274b45ac6ab4e051fef0422c3e5fd65122930f8ce0ce921c3df4d7d8e87823 |
| benchmarks/step11_runs/20261217_073219/batch/gpu.csv | 24164 | 636 lines | 0b5781d018c52d1ea392ab62c6d8e9cb50d38c4b3a759e738ed7287707ea5b28 |
| benchmarks/step11_runs/20261217_073219/batch/server.log | 17960 | 94 lines | 0cf1eea7c63a9f80da8116aa7c42dff5eaa312c5197960ca6d88a7830ac1d39d |
| benchmarks/step11_runs/20261217_073219/batch/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step11_runs/20261217_073219/batch/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step11_runs/20261217_073219/chunk/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step11_runs/20261217_073219/chunk/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step11_runs/20261217_073219/chunk/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/chunk/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/chunk/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/chunk/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/chunk/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/chunk/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/chunk/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/chunk/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/chunk/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_073219/chunk/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step11_runs/20261217_073219/chunk/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step11_runs/20261217_073219/chunk/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/chunk/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/chunk/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/chunk/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/chunk/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step11_runs/20261217_073219/chunk/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step11_runs/20261217_073219/chunk/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/chunk/8192_0.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/chunk/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/chunk/8192_1.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/chunk/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/chunk/8192_2.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/chunk/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/chunk/8192_3.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/chunk/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step11_runs/20261217_073219/chunk/8192_4.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step11_runs/20261217_073219/chunk/args.json | 480 | 26 items, list | b2ddb1081b5c67c8e489a619edc24f99755f3d2c7de89c598809f7fe0fedc42b |
| benchmarks/step11_runs/20261217_073219/chunk/gpu.csv | 30284 | 797 lines | a4d6a75db82fd82e6b5969759aef3f541e9f075651ec41d6ad1eaf37883569c8 |
| benchmarks/step11_runs/20261217_073219/chunk/server.log | 17969 | 94 lines | 1dbf58d85e6457bcc3811c815366bdc3c62c20cf2162ba35660e6acf928a80cf |
| benchmarks/step11_runs/20261217_073219/chunk/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step11_runs/20261217_073219/chunk/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step11_runs/20261217_073219/rows.json | 84383 | 60 items, list | aab8dbcc2c426b561549c30bcb7e9bfb8c7eb125394ede18d9e08c0b797c6ce1 |
| benchmarks/step11_runs/20261217_074428/reference/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/reference/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/reference/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/reference/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/reference/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/reference/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/reference/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/reference/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/reference/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/reference/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/reference/args.json | 490 | 26 items, list | 47c361d0a60cc6c4efb7852bdfe7135567149439e8c56b75d9073ee21cb08c5c |
| benchmarks/step11_runs/20261217_074428/reference/gpu.csv | 870 | 23 lines | a54191d40c1e28a7d4c0ed90809d1736f529c00117a1d54094a58f61b454a736 |
| benchmarks/step11_runs/20261217_074428/reference/server.log | 3678 | 19 lines | 51d124cbe3196b80d6173a00e9b26cbdf226d3d694a098f09accfc122e709f2f |
| benchmarks/step11_runs/20261217_074428/reference/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step11_runs/20261217_074428/reference/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step11_runs/20261217_074428/rows.json | 14297 | 10 items, list | 9a45b6d9601c007cafff69a4b8b8867a037d5cf7c66b1107b0347900c2c098e7 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074428/spill_on/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074428/spill_on/args.json | 533 | 30 items, list | c4b474c36fc682104be6751ca8d75e0d4f67928da6141b6444bc5d31d63ae06b |
| benchmarks/step11_runs/20261217_074428/spill_on/gpu.csv | 3035 | 80 lines | b62c2db0ec59e26c05d2c448fff807a0fbd33f732c84e5237c7194ee1158e6a2 |
| benchmarks/step11_runs/20261217_074428/spill_on/server.log | 4012 | 19 lines | 220bc6e5504889f2effedfb4105b32fe65cfe46e42e12dbdfdf70c8b193b840e |
| benchmarks/step11_runs/20261217_074428/spill_on/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step11_runs/20261217_074428/spill_on/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step11_runs/20261217_074549/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074549/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074549/batch/args.json | 480 | 26 items, list | 234ace04fb45dbeb9a35c11fc3f318a26004239329586fa14a1fa150ebfe18eb |
| benchmarks/step11_runs/20261217_074549/batch/gpu.csv | 262 | 7 lines | da036b64e9bcb5c762174e0189ed5e7fcda5a7c20280388de6202b5b2963f70c |
| benchmarks/step11_runs/20261217_074549/batch/server.log | 891 | 5 lines | 39d580346643c33b48860e428cc12bbc792f072bd49d859061fa20d573f07742 |
| benchmarks/step11_runs/20261217_074549/chunk/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074549/chunk/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074549/chunk/args.json | 480 | 26 items, list | c4100c9577582d61af8ec5ec7069ef007d22ca0ddecb1488f1c8d49eb7a3dfdf |
| benchmarks/step11_runs/20261217_074549/chunk/gpu.csv | 302 | 8 lines | 3767cb78855eb5bbd60dfb5dae2cc4216cc48ebbb76afad63e6164b4c763aea5 |
| benchmarks/step11_runs/20261217_074549/chunk/server.log | 892 | 5 lines | b95c434c81c6f314614300543193aa77cc250e1de8f22e13fd6c93f86a908260 |
| benchmarks/step11_runs/20261217_074549/reference/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074549/reference/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074549/reference/args.json | 490 | 26 items, list | 591dd0e7a91e63cd8b4f94cfd5add1e14423e66ec90484fc6625fd07ea6b9dbf |
| benchmarks/step11_runs/20261217_074549/reference/gpu.csv | 492 | 13 lines | 18ac68b21573c32fcd326085b78c509d429556024c313fbbccaafaf73ba38930 |
| benchmarks/step11_runs/20261217_074549/reference/server.log | 900 | 5 lines | 089ebea8cce0aa2f46b0860de80306c2e6f6127da9b8bba32c85970d710f45f0 |
| benchmarks/step11_runs/20261217_074549/rows.json | 4741 | 3 items, list | 51a6baed3d437b3fb69b30b73faa8e4d09818f502a4153fff7ecc9981cb75c1f |
| benchmarks/step11_runs/20261217_074603/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074603/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074603/batch/args.json | 481 | 26 items, list | 5fe2b67d2a00f493dbae7911a238b9fc43af89f1d2ca66d82072cffa7f392256 |
| benchmarks/step11_runs/20261217_074603/batch/gpu.csv | 302 | 8 lines | 831bcaa0f7a0ab86cc090d69c2910741252b3ac86c723c86ed870b0707f3a561 |
| benchmarks/step11_runs/20261217_074603/batch/server.log | 894 | 5 lines | 3c35d96f94d122e8694bfed00a2d9476abe4c31983b9714f9367a74e202a409d |
| benchmarks/step11_runs/20261217_074603/chunk/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074603/chunk/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074603/chunk/args.json | 480 | 26 items, list | 1b9fa92d9f297d52ea9543f0a0dcfbb384e2649ac72072dc5c925f4292191fbf |
| benchmarks/step11_runs/20261217_074603/chunk/gpu.csv | 302 | 8 lines | 0773a616684a664fe39818eedeb67d9b8028b89e5d0acc408fea133b3550f271 |
| benchmarks/step11_runs/20261217_074603/chunk/server.log | 892 | 5 lines | 7b6adc2080f0d07355b520470b2d60bc34a8117fdccec56182af4a046ed63992 |
| benchmarks/step11_runs/20261217_074603/reference/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074603/reference/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074603/reference/args.json | 490 | 26 items, list | 165c5bd89f30689a4a41a88d7ad7b3dd33f037e93ab65d55adfffd9a6e223866 |
| benchmarks/step11_runs/20261217_074603/reference/gpu.csv | 530 | 14 lines | 66bd32c47c22b4cd0161487c478bb5ae8bf04abe17476812a8b9251ca13e54ee |
| benchmarks/step11_runs/20261217_074603/reference/server.log | 902 | 5 lines | 217bdee2192a4d1dad2b02b5a34a1789038bb7854aee3a7dcf44508e6cb57a00 |
| benchmarks/step11_runs/20261217_074603/rows.json | 4745 | 3 items, list | 32e920d259780dd16d8ae543ecbf105a176513afc541c60cd65b532ce065543f |
| benchmarks/step11_runs/20261217_074619/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074619/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074619/batch/args.json | 481 | 26 items, list | 3e04b17c6eef7124de3677bfcf192d987b29fc10b6981ed7d7d4b6f1f4dec261 |
| benchmarks/step11_runs/20261217_074619/batch/gpu.csv | 263 | 7 lines | 0a1c9d2f10559b259adbca4550f5055b02483d5ead27091a9e31052af645b418 |
| benchmarks/step11_runs/20261217_074619/batch/server.log | 894 | 5 lines | 1c58aa3d7b7bfcbfc2199367e7bd0b10e24be205a5da6d010d7c9ed4353c64f9 |
| benchmarks/step11_runs/20261217_074619/chunk/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074619/chunk/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074619/chunk/args.json | 481 | 26 items, list | 757bfe5d3a56f1a20f260e51d15e8fb1a3a875b19799219c12de18e9b8a85293 |
| benchmarks/step11_runs/20261217_074619/chunk/gpu.csv | 302 | 8 lines | d152ad1287140fa843e02c17457f40ebad2035013ce4b999089f75606ddfe465 |
| benchmarks/step11_runs/20261217_074619/chunk/server.log | 894 | 5 lines | c73db506c661e9948b53a8b2c53951d8ba91c6c59b5bb84876522af31e9bda5c |
| benchmarks/step11_runs/20261217_074619/reference/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074619/reference/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074619/reference/args.json | 490 | 26 items, list | 3ad0f46f13b7d47d2a68b4d69a83f36eb98238c1a1f91519892047e265413e81 |
| benchmarks/step11_runs/20261217_074619/reference/gpu.csv | 530 | 14 lines | 41f0d871e63c09f78eb17f897ed6f2a91807d57c93b939f4255d490707e6fe39 |
| benchmarks/step11_runs/20261217_074619/reference/server.log | 902 | 5 lines | 239045d2c07a3c4123b1868f1a4ff74d0d70565f05a3aac38f8d116d828d715d |
| benchmarks/step11_runs/20261217_074619/rows.json | 4747 | 3 items, list | 57b07a06c988b994b848505c0f005604cc0b6e7ea26ec06e97a8b071d84f64ae |
| benchmarks/step11_runs/20261217_074633/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074633/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074633/batch/args.json | 481 | 26 items, list | 42aa81e5be2788d3f3e4605a4b0ef69db90f05061818343ab639024ebb2ddd5a |
| benchmarks/step11_runs/20261217_074633/batch/gpu.csv | 299 | 8 lines | 9eb7e51a216afa1505faf5bee92184ea979410b058bd10c6057c9b9724908c79 |
| benchmarks/step11_runs/20261217_074633/batch/server.log | 891 | 5 lines | ba6a2e94a50e61b5399682a66280866d77177f7e4f6918b1e1896a41c7619ccc |
| benchmarks/step11_runs/20261217_074633/chunk/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074633/chunk/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074633/chunk/args.json | 481 | 26 items, list | cb0acf4219309c5097798ee819f2f2e393bc0f31a39d21e90902e1611e43e389 |
| benchmarks/step11_runs/20261217_074633/chunk/gpu.csv | 302 | 8 lines | 27b9731066022893056e4ceeff79e75b84a3fc65fdc9b85a455e7b8b5e4e13ed |
| benchmarks/step11_runs/20261217_074633/chunk/server.log | 894 | 5 lines | 7ca7afc3b9f1387ff313a865feb5359c2ac50c6060a22b0ba732e7fcaab8f077 |
| benchmarks/step11_runs/20261217_074633/reference/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074633/reference/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074633/reference/args.json | 490 | 26 items, list | d3c2402a6c1582b87977dcc5399a76886dc5216d07ca169dad8c2de7e1911117 |
| benchmarks/step11_runs/20261217_074633/reference/gpu.csv | 566 | 15 lines | 7842a0670e7de7fe88a8dced9ab29ab4aadffd34f64d346cea3553d40b06fb10 |
| benchmarks/step11_runs/20261217_074633/reference/server.log | 902 | 5 lines | 387407e0f9b34ebbe90a49da160fc8c545bbd27f045869a5d2d17b13bdb90887 |
| benchmarks/step11_runs/20261217_074633/rows.json | 4747 | 3 items, list | e438b343bd7e51c54d8270b20a4c6e644ba05fd026569526f01a0bed12f51bc0 |
| benchmarks/step11_runs/20261217_074649/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074649/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074649/batch/args.json | 481 | 26 items, list | 191fa63f04535e26597c64213fc7e775c0b0ccfb6488ba299f45170ac1279bf9 |
| benchmarks/step11_runs/20261217_074649/batch/gpu.csv | 300 | 8 lines | 03d2008144c38146ec72547eb3cc6f00cf1ff0bff0e6d6a8685692a051a0771c |
| benchmarks/step11_runs/20261217_074649/batch/server.log | 894 | 5 lines | 71102ab3bc0277f1e9f950c22ff5f2bac564b574629a9a152910581fdcfe6a99 |
| benchmarks/step11_runs/20261217_074649/chunk/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074649/chunk/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074649/chunk/args.json | 481 | 26 items, list | 1c812388be3f48229441e2af1dd53d96ff2c7c5c3eebb75d308bc035143e78a7 |
| benchmarks/step11_runs/20261217_074649/chunk/gpu.csv | 340 | 9 lines | da3a9d80b253233b7f5b40971bc7f878fd139d3f2ddbdcd9e3537adba0d42396 |
| benchmarks/step11_runs/20261217_074649/chunk/server.log | 894 | 5 lines | 216db94d096988a06e73e4e6342dc2a775e88f712ca39a1b967618a4fbe422e7 |
| benchmarks/step11_runs/20261217_074649/reference/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074649/reference/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074649/reference/args.json | 490 | 26 items, list | 23a77bf6fdaa4323555ed151c34eee6dec855d0d7292309eccf86fc7cbb96955 |
| benchmarks/step11_runs/20261217_074649/reference/gpu.csv | 603 | 16 lines | f268e661c2d7238a06ca2e296b2c80855a8abc796c3ae070992e053eddc8e3a1 |
| benchmarks/step11_runs/20261217_074649/reference/server.log | 902 | 5 lines | fbbe79b9df8879a7d15650c6e7b2b5bc6348bf0d38653060beb8944d5a7c386e |
| benchmarks/step11_runs/20261217_074649/rows.json | 4746 | 3 items, list | 67adf1e325a23413b2f7e4081810d46d189849d3e9778a4425fee7a73591ccc0 |
| benchmarks/step11_runs/20261217_074723/batch/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074723/batch/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074723/batch/args.json | 481 | 26 items, list | 86eb2d2458df288f959246a1724afbfe0dd04016e6455e2ab88ac1c3a106815b |
| benchmarks/step11_runs/20261217_074723/batch/gpu.csv | 302 | 8 lines | 3fd3b478b70bedeaed16522dd013239cd984f90425c83b64dcbd94e90cc4268f |
| benchmarks/step11_runs/20261217_074723/batch/server.log | 894 | 5 lines | b27daae2877edf2355625c57db5ecdb92490400969e6cbd170a5af66dcf98e15 |
| benchmarks/step11_runs/20261217_074723/chunk/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074723/chunk/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074723/chunk/args.json | 481 | 26 items, list | 951cc38d64ee29d26105994b6fed7da1fad46b1c08639260820397b0b8064881 |
| benchmarks/step11_runs/20261217_074723/chunk/gpu.csv | 338 | 9 lines | 35be2c5f372b8410cf65ba1cb8612586279a09d9d25c11055c3f313e540a1d8a |
| benchmarks/step11_runs/20261217_074723/chunk/server.log | 894 | 5 lines | fd8f40fa28a0c43c52fd84d74c1f6858730ccf47c434e51848ae7fb310a9d1ef |
| benchmarks/step11_runs/20261217_074723/reference/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074723/reference/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074723/reference/args.json | 490 | 26 items, list | 3995c0c27da898aaeadb49066baf3c5069c5440c9690a94b3ac8d7e3a8551f08 |
| benchmarks/step11_runs/20261217_074723/reference/gpu.csv | 679 | 18 lines | 06237e2f5adae2771ba05296385f44a2f6646e1c1b85f1f91f12d39b40b890e2 |
| benchmarks/step11_runs/20261217_074723/reference/server.log | 901 | 5 lines | 87c10ef710f3dab9a61911d961e4f144c2de909d913b8b784141bd626ae5ec48 |
| benchmarks/step11_runs/20261217_074723/rows.json | 4745 | 3 items, list | 1036580b3f0b7a9fe13043e1a18e4c3e0bea5b3819a1cb220b9431a406fba0f9 |
| benchmarks/step11_runs/20261217_074741/cpu/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074741/cpu/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074741/cpu/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074741/cpu/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074741/cpu/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074741/cpu/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074741/cpu/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074741/cpu/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074741/cpu/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step11_runs/20261217_074741/cpu/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step11_runs/20261217_074741/cpu/args.json | 313 | 18 items, list | 71fb38018a48b9f00ea64f288d621f0e78a94522b78de64e2dd769c88a0fb795 |
| benchmarks/step11_runs/20261217_074741/cpu/gpu.csv | 3313 | 92 lines | 45e6cfb45cf3407d979f1001995a6b4c3e1b94acc5c2507d232b89ed93fd2c85 |
| benchmarks/step11_runs/20261217_074741/cpu/server.log | 1403 | 13 lines | 2626f4b2e67ff09fc4c6ae1affe19dd34f8b7fba597400c634f1797fd366d028 |
| benchmarks/step11_runs/20261217_074741/cpu/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step11_runs/20261217_074741/cpu/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step11_runs/20261217_074741/rows.json | 3695 | 5 items, list | 185d8ba1c785fabc8b4cee39f0bde879c8a1d88adc53a051027f69f3a4b448c1 |
| benchmarks/step11_runs/baseline.json | 46643 | 3 items, head,status,sha256 | 3c7e5fac829e42d6f1bf31eb5823c2c63b59bc3307f6357e1644fb14985aa50c |
| benchmarks/step11_runs/baseline.patch | 83797 | 1635 lines | 3dbd4b588b8e04434098f0e5d6e7bdb5290ba13bf8ca102203ae59d2c35159e2 |
| benchmarks/step11_runs/check/17.log | 712 | 8 lines | 8efea31048c876ca2f37a96416d1502b38ab702c78b67376812b28ceecebb48b |
| benchmarks/step11_runs/check/64.log | 717 | 8 lines | 401469794098f8ce6ad3c11cb55aa4f052912905bcbab9f7bc8bcbcad622a4c7 |
| benchmarks/step11_runs/check/on.log | 712 | 8 lines | a586785911bf52764479e4adb195de8f168d8e506786b662adf5cde228079f30 |
| benchmarks/step11_runs/check/plain.log | 612 | 8 lines | 8b1a25ea795ea60f0d8ddc29efe4b12fc22cb97fb338f40fdbc9f0e38191b678 |
| benchmarks/step11_runs/check/reference.log | 707 | 8 lines | 6e17158308a6d7dabd2556956b11fa23f51c9354f59a4fc62d5ea59841f82ba5 |
| benchmarks/step11_runs/check/results.json | 737 | 6 items, reference,64,17,on,spill,plain | 30b14661086bcdacb24a0bb11679d2f7d25bdc11c52040853ffea63c67819e36 |
| benchmarks/step11_runs/check/spill.log | 709 | 8 lines | c9cf1ecd93ff36dae7db364dd5bf1b1b499e851c636271541a577a9447fc4664 |
| benchmarks/step11_runs/summary.csv | 14708 | 26 lines | 91a0c1507821b9176d35898d1d29760eb35b5273e5dccff8280bae5b879dfea1 |
| benchmarks/step11_summary.py | 2828 | 45 lines | ad5d1e907912e72c82ebf1d11f36b4964ae4670d4c278d689a03f231eed34ca0 |
| benchmarks/step12_compare.py | 9289 | 127 lines | 72f85258e0affacada1fc67c7d07be10b33202d5d5b46edc824585f9fab21a53 |
| benchmarks/step12_runs/.gitignore | 20 | 2 lines | c651807dd3637e2722f88ded1fcbb4c63a8d8101fdb38536a56e26c9c385d9e8 |
| benchmarks/step12_runs/20261217_075132/exact/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075132/exact/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075132/exact/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075132/exact/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075132/exact/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075132/exact/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075132/exact/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075132/exact/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075132/exact/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075132/exact/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075132/exact/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075132/exact/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075132/exact/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075132/exact/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075132/exact/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075132/exact/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075132/exact/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075132/exact/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075132/exact/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075132/exact/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075132/exact/args.json | 506 | 28 items, list | b02ffe096b41dca27acf35805f21476ddc9a668ff11332292a85e2132092cf2c |
| benchmarks/step12_runs/20261217_075132/exact/gpu.csv | 910 | 24 lines | 2a192be193b2ea2347dac97c2dd70d152a42abf7040eccc579154f6bd98f47f5 |
| benchmarks/step12_runs/20261217_075132/exact/server.log | 6481 | 34 lines | 348776b5edd99d20adefeaabd0fcc4a440391ddeb37be94430d9a7f02beb73be |
| benchmarks/step12_runs/20261217_075132/exact/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_075132/exact/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step12_runs/20261217_075132/rows.json | 14419 | 10 items, list | e6fc161e24a0d3dd4acecd4f82448a8dc58b634b9ee102bf5f58b760cc11538d |
| benchmarks/step12_runs/20261217_075144/exact/128.bin | 7292976 | binary | 935e1b2e4ab59805448422ad9df145e0aba2ad6d75e28eb7c9a437fdb0d2fe9f |
| benchmarks/step12_runs/20261217_075144/exact/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075144/exact/128_0.sse | 2003 | 14 events, DONE True | 3839f3bbc7fd92b3d72d764fda8bad38fee027a4fd485a217a4ad3c0eb97ed58 |
| benchmarks/step12_runs/20261217_075144/exact/512.bin | 7292976 | binary | 9c75516302e61f919ef01829d81fa5717a5433133c2bb622061a537a921247e5 |
| benchmarks/step12_runs/20261217_075144/exact/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075144/exact/512_0.sse | 2003 | 14 events, DONE True | 3839f3bbc7fd92b3d72d764fda8bad38fee027a4fd485a217a4ad3c0eb97ed58 |
| benchmarks/step12_runs/20261217_075144/exact/args.json | 506 | 28 items, list | faf8f9a0b19bf74083008ad0e517c91b3f833a92239cc8d72af5292cb72d38e4 |
| benchmarks/step12_runs/20261217_075144/exact/gpu.csv | 756 | 20 lines | e5ab36b63d52e307595a96f7fb9a8f587d7457846c3835905b0e09e49498a96c |
| benchmarks/step12_runs/20261217_075144/exact/server.log | 2010 | 10 lines | 58c7d5b8fc14b1f460139afed175a40ab9b28e1c8c58cf6a2889d693590f2f21 |
| benchmarks/step12_runs/20261217_075144/exact/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_075144/exact/warm.sse | 1386 | 10 events, DONE True | a955484433d89a674e2a0c671fc79375d110868d5eb5051a797c17724c018f36 |
| benchmarks/step12_runs/20261217_075144/rows.json | 3128 | 2 items, list | 7d7e8c25d30ea4ce88328d79da63423752259b00d757b9d218c1531e182ebf71 |
| benchmarks/step12_runs/20261217_075339/recent/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075339/recent/128_0.sse | 2006 | 14 events, DONE True | d00408ea788f57dfda753038e7ef8cef89cc240f87e1191657d69a24df37ca9f |
| benchmarks/step12_runs/20261217_075339/recent/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075339/recent/128_1.sse | 2006 | 14 events, DONE True | d00408ea788f57dfda753038e7ef8cef89cc240f87e1191657d69a24df37ca9f |
| benchmarks/step12_runs/20261217_075339/recent/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075339/recent/128_2.sse | 2006 | 14 events, DONE True | d00408ea788f57dfda753038e7ef8cef89cc240f87e1191657d69a24df37ca9f |
| benchmarks/step12_runs/20261217_075339/recent/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075339/recent/128_3.sse | 2006 | 14 events, DONE True | d00408ea788f57dfda753038e7ef8cef89cc240f87e1191657d69a24df37ca9f |
| benchmarks/step12_runs/20261217_075339/recent/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075339/recent/128_4.sse | 2006 | 14 events, DONE True | d00408ea788f57dfda753038e7ef8cef89cc240f87e1191657d69a24df37ca9f |
| benchmarks/step12_runs/20261217_075339/recent/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075339/recent/512_0.sse | 1993 | 14 events, DONE True | 65e2d3316afdbdefaaf3da7e16ac76f03bf35647ace2420f58d810f1c97f1d69 |
| benchmarks/step12_runs/20261217_075339/recent/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075339/recent/512_1.sse | 1993 | 14 events, DONE True | 65e2d3316afdbdefaaf3da7e16ac76f03bf35647ace2420f58d810f1c97f1d69 |
| benchmarks/step12_runs/20261217_075339/recent/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075339/recent/512_2.sse | 1993 | 14 events, DONE True | 65e2d3316afdbdefaaf3da7e16ac76f03bf35647ace2420f58d810f1c97f1d69 |
| benchmarks/step12_runs/20261217_075339/recent/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075339/recent/512_3.sse | 1993 | 14 events, DONE True | 65e2d3316afdbdefaaf3da7e16ac76f03bf35647ace2420f58d810f1c97f1d69 |
| benchmarks/step12_runs/20261217_075339/recent/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075339/recent/512_4.sse | 1993 | 14 events, DONE True | 65e2d3316afdbdefaaf3da7e16ac76f03bf35647ace2420f58d810f1c97f1d69 |
| benchmarks/step12_runs/20261217_075339/recent/args.json | 627 | 35 items, list | e64ef2eba09e1f53deddee72e4d8d339309b3b7ac5b21221526a5e81b080f6d3 |
| benchmarks/step12_runs/20261217_075339/recent/gpu.csv | 908 | 24 lines | 95641881b5cdc4bd826f974999df505df6eb34c7061a4ea849cf03cc453ad36f |
| benchmarks/step12_runs/20261217_075339/recent/server.log | 7453 | 45 lines | 6d676ce32c09bac51fd51b8a9c91fa8b285e407aecb2a7b26f46057bf7e49193 |
| benchmarks/step12_runs/20261217_075339/recent/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_075339/recent/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step12_runs/20261217_075339/rows.json | 15892 | 10 items, list | da8346193e42ffab70e56f27e341113ff4ff34e4ca715640a8c52c6fcaf12667 |
| benchmarks/step12_runs/20261217_075450/importance/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075450/importance/128_0.sse | 2009 | 14 events, DONE True | d5b9178b6e296eef20326a866f689e8983bfa6220fa0d2dcb6b819710bdf98f1 |
| benchmarks/step12_runs/20261217_075450/importance/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075450/importance/128_1.sse | 2009 | 14 events, DONE True | d5b9178b6e296eef20326a866f689e8983bfa6220fa0d2dcb6b819710bdf98f1 |
| benchmarks/step12_runs/20261217_075450/importance/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075450/importance/128_2.sse | 2009 | 14 events, DONE True | d5b9178b6e296eef20326a866f689e8983bfa6220fa0d2dcb6b819710bdf98f1 |
| benchmarks/step12_runs/20261217_075450/importance/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075450/importance/128_3.sse | 2009 | 14 events, DONE True | d5b9178b6e296eef20326a866f689e8983bfa6220fa0d2dcb6b819710bdf98f1 |
| benchmarks/step12_runs/20261217_075450/importance/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075450/importance/128_4.sse | 2009 | 14 events, DONE True | d5b9178b6e296eef20326a866f689e8983bfa6220fa0d2dcb6b819710bdf98f1 |
| benchmarks/step12_runs/20261217_075450/importance/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075450/importance/512_0.sse | 1987 | 14 events, DONE True | 322601ceea0030e3e125d2ad0a0792e5ef4d7c829aae997c1431455a58aa4245 |
| benchmarks/step12_runs/20261217_075450/importance/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075450/importance/512_1.sse | 1987 | 14 events, DONE True | 322601ceea0030e3e125d2ad0a0792e5ef4d7c829aae997c1431455a58aa4245 |
| benchmarks/step12_runs/20261217_075450/importance/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075450/importance/512_2.sse | 1987 | 14 events, DONE True | 322601ceea0030e3e125d2ad0a0792e5ef4d7c829aae997c1431455a58aa4245 |
| benchmarks/step12_runs/20261217_075450/importance/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075450/importance/512_3.sse | 1987 | 14 events, DONE True | 322601ceea0030e3e125d2ad0a0792e5ef4d7c829aae997c1431455a58aa4245 |
| benchmarks/step12_runs/20261217_075450/importance/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075450/importance/512_4.sse | 1987 | 14 events, DONE True | 322601ceea0030e3e125d2ad0a0792e5ef4d7c829aae997c1431455a58aa4245 |
| benchmarks/step12_runs/20261217_075450/importance/args.json | 634 | 35 items, list | 13b49e58cded8a011ad9dc96976c02fbd45142a89855bd3377175d9d70297dae |
| benchmarks/step12_runs/20261217_075450/importance/gpu.csv | 908 | 24 lines | b10768cf5644a0de9563f187cfc1c64c0d77d58ccd87a0ab9467ad2952de4a04 |
| benchmarks/step12_runs/20261217_075450/importance/server.log | 7446 | 45 lines | 51dc63c03107b197a4e2b1e5f6102c01d1bed2eee434648b370cb144b8e452a1 |
| benchmarks/step12_runs/20261217_075450/importance/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_075450/importance/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step12_runs/20261217_075450/rows.json | 15918 | 10 items, list | 0e007a67bf8a8bac3a9ab7ceb0b5f90c1e05069a26e9c4ca38dd1ab0591dcc21 |
| benchmarks/step12_runs/20261217_075502/hybrid/args.json | 459 | 27 items, list | ff4c52e25305564c8284f0e452dcf2807d198a43e186a8741cd73bcb8d727754 |
| benchmarks/step12_runs/20261217_075502/hybrid/gpu.csv | 180 | 5 lines | 5123477e6e7a9dd43c25af82155053187238e0d229346b3fcccabfc04466a741 |
| benchmarks/step12_runs/20261217_075502/hybrid/server.log | 71 | 1 lines | a924f0ca4d7e8b278d7283e8d21270f3ea3e4527cd77c7ffe5776c034c2199e1 |
| benchmarks/step12_runs/20261217_075619/exact/1024.bin | 14585952 | binary | 81c6f272281ce442f0a42347a62ce48b4c79bdd8a84a52f0c80f87f2d422cf80 |
| benchmarks/step12_runs/20261217_075619/exact/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_075619/exact/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_075619/exact/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_075619/exact/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_075619/exact/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_075619/exact/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_075619/exact/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_075619/exact/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_075619/exact/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_075619/exact/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_075619/exact/1024_teacher.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | cc73b7c457b9b05cccadb94b04115ec0d127a8a96a114e443fec3c4fa28c3ab0 |
| benchmarks/step12_runs/20261217_075619/exact/1024_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_075619/exact/128.bin | 14585952 | binary | ec7b5ee65a1f4554083616d1562405938f60b5c96bae91c32cca9e8662e5fc5c |
| benchmarks/step12_runs/20261217_075619/exact/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075619/exact/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075619/exact/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075619/exact/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075619/exact/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075619/exact/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075619/exact/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075619/exact/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075619/exact/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_075619/exact/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_075619/exact/128_teacher.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | fda2bf8dcdba269b6bd2a620292ff49b2b24552a39843d864ca53efd2590bedb |
| benchmarks/step12_runs/20261217_075619/exact/128_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_075619/exact/2048.bin | 14585952 | binary | ab2102368befc40e3da84fd67a129a9510c3915984ae1318aa28f64944845ac2 |
| benchmarks/step12_runs/20261217_075619/exact/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_075619/exact/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_075619/exact/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_075619/exact/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_075619/exact/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_075619/exact/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_075619/exact/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_075619/exact/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_075619/exact/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_075619/exact/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_075619/exact/2048_teacher.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 6fd94df4b407e710d69d915e0179e00b1b10dbfcb83a5819225611cce5336fc2 |
| benchmarks/step12_runs/20261217_075619/exact/2048_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_075619/exact/4096.bin | 14585952 | binary | effe7fefd99efe59e5c8e368059896a2458e6db2000fbce85ac295d88707d1a5 |
| benchmarks/step12_runs/20261217_075619/exact/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_075619/exact/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_075619/exact/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_075619/exact/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_075619/exact/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_075619/exact/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/4096_teacher.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | ca9bf3af8ffe1df63f9d9c42b5a389c928e77b4d62560cef668e3c7b16ac29ad |
| benchmarks/step12_runs/20261217_075619/exact/4096_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_075619/exact/512.bin | 14585952 | binary | 6c5c30260a0a15032918a474f0a55da39b0772621edfafc912c354f9c777c5d5 |
| benchmarks/step12_runs/20261217_075619/exact/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075619/exact/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075619/exact/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075619/exact/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075619/exact/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_075619/exact/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_075619/exact/512_teacher.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | e9531fc960b261011c22c951f79b5c7399d58cb0bb61994f01171104b8ceabd4 |
| benchmarks/step12_runs/20261217_075619/exact/512_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_075619/exact/8192.bin | 14585952 | binary | 325c193f474af9f14d1c355358e2a7f88dd9c1cb137871fb57f78580cddd06f8 |
| benchmarks/step12_runs/20261217_075619/exact/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_075619/exact/8192_0.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_075619/exact/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_075619/exact/8192_1.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_075619/exact/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_075619/exact/8192_2.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_075619/exact/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_075619/exact/8192_3.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_075619/exact/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_075619/exact/8192_4.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_075619/exact/8192_teacher.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 3b4daef7add6103781ff2f324894e1e66aac34a95acdde794ee3815be2c13ae7 |
| benchmarks/step12_runs/20261217_075619/exact/8192_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_075619/exact/args.json | 626 | 35 items, list | beb5618e4662ebc0c67d2b09844ae746744f0950244523beeebc7bd278017742 |
| benchmarks/step12_runs/20261217_075619/exact/gpu.csv | 25038 | 659 lines | 8b82de77fd0968d9f1c77ac852e6e97ca08f14e68fb491e9ac1a13c1d1ab7e20 |
| benchmarks/step12_runs/20261217_075619/exact/server.log | 24421 | 149 lines | 5107bb3790c8fe023f4fc61ce5679d9f1f546d346ebb3848cbc36ad3c3b9354c |
| benchmarks/step12_runs/20261217_075619/exact/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_075619/exact/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step12_runs/20261217_075619/rows.json | 47689 | 30 items, list | 7c486c550e9fb4c8627c54524d5a55c7dde4127861d88016001484a07797d997 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024.bin | 14585952 | binary | 81c6f272281ce442f0a42347a62ce48b4c79bdd8a84a52f0c80f87f2d422cf80 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_teacher.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | cc73b7c457b9b05cccadb94b04115ec0d127a8a96a114e443fec3c4fa28c3ab0 |
| benchmarks/step12_runs/20261217_080152/exact_on/1024_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080152/exact_on/128.bin | 14585952 | binary | ec7b5ee65a1f4554083616d1562405938f60b5c96bae91c32cca9e8662e5fc5c |
| benchmarks/step12_runs/20261217_080152/exact_on/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_080152/exact_on/128_teacher.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | fda2bf8dcdba269b6bd2a620292ff49b2b24552a39843d864ca53efd2590bedb |
| benchmarks/step12_runs/20261217_080152/exact_on/128_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048.bin | 14585952 | binary | ab2102368befc40e3da84fd67a129a9510c3915984ae1318aa28f64944845ac2 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_teacher.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 6fd94df4b407e710d69d915e0179e00b1b10dbfcb83a5819225611cce5336fc2 |
| benchmarks/step12_runs/20261217_080152/exact_on/2048_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096.bin | 14585952 | binary | effe7fefd99efe59e5c8e368059896a2458e6db2000fbce85ac295d88707d1a5 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_teacher.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | ca9bf3af8ffe1df63f9d9c42b5a389c928e77b4d62560cef668e3c7b16ac29ad |
| benchmarks/step12_runs/20261217_080152/exact_on/4096_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080152/exact_on/512.bin | 14585952 | binary | 6c5c30260a0a15032918a474f0a55da39b0772621edfafc912c354f9c777c5d5 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_teacher.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | e9531fc960b261011c22c951f79b5c7399d58cb0bb61994f01171104b8ceabd4 |
| benchmarks/step12_runs/20261217_080152/exact_on/512_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192.bin | 14585952 | binary | 325c193f474af9f14d1c355358e2a7f88dd9c1cb137871fb57f78580cddd06f8 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_0.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_1.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_2.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_3.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_4.sse | 1984 | 14 events, DONE True | ad39707d1dc01898e83aa4c22cc0571ed70591f33b5831f55eb445e035435954 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_teacher.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 3b4daef7add6103781ff2f324894e1e66aac34a95acdde794ee3815be2c13ae7 |
| benchmarks/step12_runs/20261217_080152/exact_on/8192_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080152/exact_on/args.json | 629 | 35 items, list | 544c653c11ae495d4405d2eca8d7a03712caf379efb487409680db01cbf0e5f3 |
| benchmarks/step12_runs/20261217_080152/exact_on/gpu.csv | 25724 | 677 lines | 5ce23461890d3e28ebb0427f49d57bbacf998a59540a8e86fbf0d8e7afeba1e5 |
| benchmarks/step12_runs/20261217_080152/exact_on/server.log | 24792 | 149 lines | fa0f1c07fa36893b364473fe30251b068711a9c0b7e1b1d80dc421a69b66ffc8 |
| benchmarks/step12_runs/20261217_080152/exact_on/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_080152/exact_on/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step12_runs/20261217_080152/rows.json | 48065 | 30 items, list | 38c1f02765e3b4958f1269f073f547292766d61554394c05cad599575a63fb45 |
| benchmarks/step12_runs/20261217_080735/recent/1024.bin | 14585952 | binary | d119b255e54a6c968d34a181aab29186a39b284853be3ea32b425e1b519688f3 |
| benchmarks/step12_runs/20261217_080735/recent/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080735/recent/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080735/recent/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080735/recent/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080735/recent/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080735/recent/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080735/recent/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080735/recent/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080735/recent/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_080735/recent/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_080735/recent/1024_teacher.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | cc73b7c457b9b05cccadb94b04115ec0d127a8a96a114e443fec3c4fa28c3ab0 |
| benchmarks/step12_runs/20261217_080735/recent/1024_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080735/recent/128.bin | 14585952 | binary | 9ef0f29de249431a3c24217d1edf4cb38e64f6df8e148965fcb8573b0fde63ee |
| benchmarks/step12_runs/20261217_080735/recent/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080735/recent/128_0.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_080735/recent/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080735/recent/128_1.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_080735/recent/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080735/recent/128_2.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_080735/recent/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080735/recent/128_3.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_080735/recent/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_080735/recent/128_4.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_080735/recent/128_teacher.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | fda2bf8dcdba269b6bd2a620292ff49b2b24552a39843d864ca53efd2590bedb |
| benchmarks/step12_runs/20261217_080735/recent/128_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080735/recent/2048.bin | 14585952 | binary | ed8ffeedc3687be5aecf88eab45b458703eda0b0eea36a5c608993526712d30b |
| benchmarks/step12_runs/20261217_080735/recent/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080735/recent/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080735/recent/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080735/recent/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080735/recent/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080735/recent/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080735/recent/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080735/recent/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080735/recent/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_080735/recent/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_080735/recent/2048_teacher.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 6fd94df4b407e710d69d915e0179e00b1b10dbfcb83a5819225611cce5336fc2 |
| benchmarks/step12_runs/20261217_080735/recent/2048_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080735/recent/4096.bin | 14585952 | binary | 4a5abaf4b6f6866e425f62f02271ebb34dc99ceb49ef16ab2b5b47557479a500 |
| benchmarks/step12_runs/20261217_080735/recent/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080735/recent/4096_0.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_080735/recent/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080735/recent/4096_1.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_080735/recent/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080735/recent/4096_2.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_080735/recent/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080735/recent/4096_3.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_080735/recent/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_080735/recent/4096_4.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_080735/recent/4096_teacher.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | ca9bf3af8ffe1df63f9d9c42b5a389c928e77b4d62560cef668e3c7b16ac29ad |
| benchmarks/step12_runs/20261217_080735/recent/4096_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080735/recent/512.bin | 14585952 | binary | be5d949dd74c03ea5caaac2e21393872f8e7c4588812cfca8268476fc92ad8a6 |
| benchmarks/step12_runs/20261217_080735/recent/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080735/recent/512_0.sse | 2001 | 14 events, DONE True | ffdcd5bb30b3f4e461cade09524afcf5b3ece053a83f65e18fcfbc06ca941ce0 |
| benchmarks/step12_runs/20261217_080735/recent/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080735/recent/512_1.sse | 2001 | 14 events, DONE True | ffdcd5bb30b3f4e461cade09524afcf5b3ece053a83f65e18fcfbc06ca941ce0 |
| benchmarks/step12_runs/20261217_080735/recent/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080735/recent/512_2.sse | 2001 | 14 events, DONE True | ffdcd5bb30b3f4e461cade09524afcf5b3ece053a83f65e18fcfbc06ca941ce0 |
| benchmarks/step12_runs/20261217_080735/recent/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080735/recent/512_3.sse | 2001 | 14 events, DONE True | ffdcd5bb30b3f4e461cade09524afcf5b3ece053a83f65e18fcfbc06ca941ce0 |
| benchmarks/step12_runs/20261217_080735/recent/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_080735/recent/512_4.sse | 2001 | 14 events, DONE True | ffdcd5bb30b3f4e461cade09524afcf5b3ece053a83f65e18fcfbc06ca941ce0 |
| benchmarks/step12_runs/20261217_080735/recent/512_teacher.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | e9531fc960b261011c22c951f79b5c7399d58cb0bb61994f01171104b8ceabd4 |
| benchmarks/step12_runs/20261217_080735/recent/512_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080735/recent/8192.bin | 14585952 | binary | b297807727b050a781f3eb9a36aa413e923c6503ccabc76dc20800548a4a0310 |
| benchmarks/step12_runs/20261217_080735/recent/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080735/recent/8192_0.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_080735/recent/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080735/recent/8192_1.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_080735/recent/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080735/recent/8192_2.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_080735/recent/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080735/recent/8192_3.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_080735/recent/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_080735/recent/8192_4.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_080735/recent/8192_teacher.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 3b4daef7add6103781ff2f324894e1e66aac34a95acdde794ee3815be2c13ae7 |
| benchmarks/step12_runs/20261217_080735/recent/8192_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_080735/recent/args.json | 629 | 35 items, list | 6a14b6499b00d127a615087db95080f1c2d0f04e285b0b3aa0d048bd365ada14 |
| benchmarks/step12_runs/20261217_080735/recent/gpu.csv | 24051 | 633 lines | ea6146c32dde80f405425dac7059af8c2a94c434ca6901776cad8adc6df17ee8 |
| benchmarks/step12_runs/20261217_080735/recent/server.log | 24679 | 149 lines | ec351b90840d3b41c76cc89ab99ea36442be35d432f936f4faaa83000973421a |
| benchmarks/step12_runs/20261217_080735/recent/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_080735/recent/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_080735/rows.json | 47862 | 30 items, list | 70c3b870f1867319265587ceb33e5c70f69616fbf26c56f1439d488de3d3c937 |
| benchmarks/step12_runs/20261217_081256/importance/1024.bin | 14585952 | binary | 16b0af5b4a168bf569d254f510c6da10ee9872b9adf415176c9bf8dd100e6988 |
| benchmarks/step12_runs/20261217_081256/importance/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081256/importance/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081256/importance/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081256/importance/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081256/importance/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081256/importance/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081256/importance/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081256/importance/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081256/importance/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081256/importance/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081256/importance/1024_teacher.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | cc73b7c457b9b05cccadb94b04115ec0d127a8a96a114e443fec3c4fa28c3ab0 |
| benchmarks/step12_runs/20261217_081256/importance/1024_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081256/importance/128.bin | 14585952 | binary | 9d224a949b10c7e19c018475be991f4bc3427c5e6f505fe716cb87b7f5fc534e |
| benchmarks/step12_runs/20261217_081256/importance/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081256/importance/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081256/importance/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081256/importance/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081256/importance/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081256/importance/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081256/importance/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081256/importance/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081256/importance/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081256/importance/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081256/importance/128_teacher.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | fda2bf8dcdba269b6bd2a620292ff49b2b24552a39843d864ca53efd2590bedb |
| benchmarks/step12_runs/20261217_081256/importance/128_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081256/importance/2048.bin | 14585952 | binary | 7e4ca46d58881fdce93395392752221eeab96099f62c79f55c2e0e37fef0d35f |
| benchmarks/step12_runs/20261217_081256/importance/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081256/importance/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081256/importance/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081256/importance/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081256/importance/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081256/importance/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081256/importance/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081256/importance/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081256/importance/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081256/importance/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081256/importance/2048_teacher.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 6fd94df4b407e710d69d915e0179e00b1b10dbfcb83a5819225611cce5336fc2 |
| benchmarks/step12_runs/20261217_081256/importance/2048_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081256/importance/4096.bin | 14585952 | binary | 86f76c09fc40ffee2da509ccd74a933c8bdd4fdb9ec82ec818746f8c6a1c79bd |
| benchmarks/step12_runs/20261217_081256/importance/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081256/importance/4096_0.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081256/importance/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081256/importance/4096_1.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081256/importance/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081256/importance/4096_2.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081256/importance/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081256/importance/4096_3.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081256/importance/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081256/importance/4096_4.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081256/importance/4096_teacher.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | ca9bf3af8ffe1df63f9d9c42b5a389c928e77b4d62560cef668e3c7b16ac29ad |
| benchmarks/step12_runs/20261217_081256/importance/4096_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081256/importance/512.bin | 14585952 | binary | d1873a0195adb8b9942161d43b65d5428e942052726c03d9d863fab456aba353 |
| benchmarks/step12_runs/20261217_081256/importance/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081256/importance/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081256/importance/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081256/importance/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081256/importance/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081256/importance/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081256/importance/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081256/importance/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081256/importance/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081256/importance/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081256/importance/512_teacher.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | e9531fc960b261011c22c951f79b5c7399d58cb0bb61994f01171104b8ceabd4 |
| benchmarks/step12_runs/20261217_081256/importance/512_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081256/importance/8192.bin | 14585952 | binary | 3db31a6b25e4753d3e83d866ab4822758320ea1934d81dde7cc279398a6b0e58 |
| benchmarks/step12_runs/20261217_081256/importance/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081256/importance/8192_0.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081256/importance/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081256/importance/8192_1.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081256/importance/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081256/importance/8192_2.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081256/importance/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081256/importance/8192_3.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081256/importance/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081256/importance/8192_4.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081256/importance/8192_teacher.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 3b4daef7add6103781ff2f324894e1e66aac34a95acdde794ee3815be2c13ae7 |
| benchmarks/step12_runs/20261217_081256/importance/8192_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081256/importance/args.json | 637 | 35 items, list | 7c6e8510a37e560290f561ee48d7940a0ce638164133a094ec09cbc14910275d |
| benchmarks/step12_runs/20261217_081256/importance/gpu.csv | 24088 | 634 lines | 2684cfff9850c79bedc547662cb93d8dfea95c2f1a816f90f6f6623c8288006a |
| benchmarks/step12_runs/20261217_081256/importance/server.log | 24675 | 149 lines | ead40b5cc04811ea002c3391fbedfdc39ceaa3fdf19ed8c23bbddac0327d8cd5 |
| benchmarks/step12_runs/20261217_081256/importance/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_081256/importance/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_081256/rows.json | 47970 | 30 items, list | cba3d6e4b7a9f2de8258ae0c411dc096aa54c40b170744b1110be47fab9e4fd2 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024.bin | 14585952 | binary | 16b0af5b4a168bf569d254f510c6da10ee9872b9adf415176c9bf8dd100e6988 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_teacher.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | cc73b7c457b9b05cccadb94b04115ec0d127a8a96a114e443fec3c4fa28c3ab0 |
| benchmarks/step12_runs/20261217_081817/hybrid/1024_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081817/hybrid/128.bin | 14585952 | binary | bfe2ca39fd1cce59a4fc142bc2c1dc325d851ee3eec23386a2f56ea8c68ebd6a |
| benchmarks/step12_runs/20261217_081817/hybrid/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_081817/hybrid/128_teacher.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | fda2bf8dcdba269b6bd2a620292ff49b2b24552a39843d864ca53efd2590bedb |
| benchmarks/step12_runs/20261217_081817/hybrid/128_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048.bin | 14585952 | binary | 92faff10df7cbd008580d9d1f603a6edb5823d916eaed96330f919caa0ca4fbe |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_0.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_1.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_2.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_3.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_4.sse | 1986 | 14 events, DONE True | 72fdc01119a88eae83a5e18665b91f512d626b73da922cf10429e46dd99e3c97 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_teacher.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 6fd94df4b407e710d69d915e0179e00b1b10dbfcb83a5819225611cce5336fc2 |
| benchmarks/step12_runs/20261217_081817/hybrid/2048_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081817/hybrid/4096.bin | 14585952 | binary | cb79e7dadd818cc96154e48c241fa12c5b4f9316ecb17680730c19d3df691fad |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_0.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_1.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_2.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_3.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_4.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_teacher.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | ca9bf3af8ffe1df63f9d9c42b5a389c928e77b4d62560cef668e3c7b16ac29ad |
| benchmarks/step12_runs/20261217_081817/hybrid/4096_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081817/hybrid/512.bin | 14585952 | binary | 18935de449140dfb362a97ae7bfb07a9092aab82f6d4dbabb89ea6ea43feb4b4 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_teacher.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | e9531fc960b261011c22c951f79b5c7399d58cb0bb61994f01171104b8ceabd4 |
| benchmarks/step12_runs/20261217_081817/hybrid/512_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081817/hybrid/8192.bin | 14585952 | binary | e20476440fc39fa898889e22f4b756396dfcd0b17a87d5e012480cf172fa468f |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_0.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_1.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_2.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_3.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_4.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_teacher.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 3b4daef7add6103781ff2f324894e1e66aac34a95acdde794ee3815be2c13ae7 |
| benchmarks/step12_runs/20261217_081817/hybrid/8192_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_081817/hybrid/args.json | 629 | 35 items, list | de605d4ea9d93091a93c148cc2f255d308d3391b9052794a53636410c1e5c9f5 |
| benchmarks/step12_runs/20261217_081817/hybrid/gpu.csv | 24240 | 638 lines | 4b8c70018c98d6d5fbb58e5576173deebfaf2bb7def26af503163b8812e38cd0 |
| benchmarks/step12_runs/20261217_081817/hybrid/server.log | 24678 | 149 lines | 82da49847c8b6a137fabd435d84c0d4070e003fced6c5667069c6f8c2c02155f |
| benchmarks/step12_runs/20261217_081817/hybrid/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_081817/hybrid/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_081817/rows.json | 47856 | 30 items, list | c280971589611ac3aa5bfe53290ee05488ef376b138c530984aa890b27fee22f |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024.bin | 14585952 | binary | 914169b4a25dcf92857d59ae6376ed654ff2edc6a930ce8f6beed753cd90f017 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_0.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_0.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_1.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_1.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_2.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_2.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_3.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_3.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_4.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | 57d73c0b11b6fd88d7193ef0526255504e29d6ff7b7ce6c838b3195fa9d92c33 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_4.sse | 1992 | 14 events, DONE True | 9be9ed11d69f368554ab212dd1839e409b8bebf5c7325eb83ed03d6c1c4cebf2 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_teacher.json | 2292 | 5 items, model,messages,temperature,max_tokens,stream | cc73b7c457b9b05cccadb94b04115ec0d127a8a96a114e443fec3c4fa28c3ab0 |
| benchmarks/step12_runs/20261217_082340/hybrid25/1024_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128.bin | 14585952 | binary | 093b804554ab9e54b2daaac65f4a5810fc9904f6cf6b067b2fc668c42113eec9 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_0.sse | 2004 | 14 events, DONE True | abe8ff0abe8277f1a0410c660e7218715eaa5481e5aaf635e54024ec8a9422b3 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_1.sse | 2004 | 14 events, DONE True | abe8ff0abe8277f1a0410c660e7218715eaa5481e5aaf635e54024ec8a9422b3 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_2.sse | 2004 | 14 events, DONE True | abe8ff0abe8277f1a0410c660e7218715eaa5481e5aaf635e54024ec8a9422b3 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_3.sse | 2004 | 14 events, DONE True | abe8ff0abe8277f1a0410c660e7218715eaa5481e5aaf635e54024ec8a9422b3 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_4.sse | 2004 | 14 events, DONE True | abe8ff0abe8277f1a0410c660e7218715eaa5481e5aaf635e54024ec8a9422b3 |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_teacher.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | fda2bf8dcdba269b6bd2a620292ff49b2b24552a39843d864ca53efd2590bedb |
| benchmarks/step12_runs/20261217_082340/hybrid25/128_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048.bin | 14585952 | binary | 1f47e68204714eb7cc4317a108ebd62c3b76ddc8d285d0040eb3308fcb69aa54 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_0.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_0.sse | 1982 | 14 events, DONE True | 293a3809f957e773228c3d3bf1115b1ea098021bb3aa87714fcc49e9910595a4 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_1.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_1.sse | 1982 | 14 events, DONE True | 293a3809f957e773228c3d3bf1115b1ea098021bb3aa87714fcc49e9910595a4 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_2.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_2.sse | 1982 | 14 events, DONE True | 293a3809f957e773228c3d3bf1115b1ea098021bb3aa87714fcc49e9910595a4 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_3.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_3.sse | 1982 | 14 events, DONE True | 293a3809f957e773228c3d3bf1115b1ea098021bb3aa87714fcc49e9910595a4 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_4.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 4661ea5b7cf95faebbdc94fa4f83c47f1f37217bf31af26d5acab2678a9bca43 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_4.sse | 1982 | 14 events, DONE True | 293a3809f957e773228c3d3bf1115b1ea098021bb3aa87714fcc49e9910595a4 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_teacher.json | 4340 | 5 items, model,messages,temperature,max_tokens,stream | 6fd94df4b407e710d69d915e0179e00b1b10dbfcb83a5819225611cce5336fc2 |
| benchmarks/step12_runs/20261217_082340/hybrid25/2048_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096.bin | 14585952 | binary | 52daeb46735b62bdf14f5b7c759a7cd3f931f15f1dbe922d052d94d1f19ea24c |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_0.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_0.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_1.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_1.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_2.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_2.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_3.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_3.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_4.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | 7ee2b86d916f96ae2839822d967cff99ee1a92735e7cc1845fb2bfd79e345112 |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_4.sse | 1980 | 14 events, DONE True | 85837c76eb867f4b52550bbff1a1ac03748f6a95ae7799ba056a028d8e8a7fbb |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_teacher.json | 8436 | 5 items, model,messages,temperature,max_tokens,stream | ca9bf3af8ffe1df63f9d9c42b5a389c928e77b4d62560cef668e3c7b16ac29ad |
| benchmarks/step12_runs/20261217_082340/hybrid25/4096_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512.bin | 14585952 | binary | 0bb6370973d5fcf4e483463d410262f254b5c039d6595cd52e104ff6a90aeb96 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_0.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_0.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_1.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_1.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_2.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_2.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_3.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_3.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_4.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | a85523163740c02b07c94c3a55ee5948c54387af3bea4e80638d8760b8706279 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_4.sse | 1990 | 14 events, DONE True | 6eafaeb0ec13fc8c3997d81a475522a9641c388acc9fe6565e73cf206fc98a78 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_teacher.json | 1268 | 5 items, model,messages,temperature,max_tokens,stream | e9531fc960b261011c22c951f79b5c7399d58cb0bb61994f01171104b8ceabd4 |
| benchmarks/step12_runs/20261217_082340/hybrid25/512_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192.bin | 14585952 | binary | 6aa9e8a3ffcb47e021c37d062de97d0a3ba9dc24874871c5359b0fa1ca2d1c29 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_0.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_0.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_1.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_1.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_2.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_2.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_3.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_3.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_4.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 6fb108674cadf168836b07e37e44e2ccf5b85b169510fc66aba16147ec586ceb |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_4.sse | 1982 | 14 events, DONE True | f627055b5b5441bfbef4e24c3ba3b057814256cf99561014c1c32518e8955f77 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_teacher.json | 16628 | 5 items, model,messages,temperature,max_tokens,stream | 3b4daef7add6103781ff2f324894e1e66aac34a95acdde794ee3815be2c13ae7 |
| benchmarks/step12_runs/20261217_082340/hybrid25/8192_teacher.sse | 3838 | 26 events, DONE True | 9f9abaddc3144e8880a41c1f63ccb3992c8c1981d133249a4ec00e610ae36747 |
| benchmarks/step12_runs/20261217_082340/hybrid25/args.json | 631 | 35 items, list | 925a1a48be80aa2b49be4edfa9e111a8812c64fac3d0292c71dc56643a0cd1f5 |
| benchmarks/step12_runs/20261217_082340/hybrid25/gpu.csv | 23406 | 616 lines | e38acf6425f1bc1cb0c86522217d7d61efeccdedc7bd85044872c3486ff1d12d |
| benchmarks/step12_runs/20261217_082340/hybrid25/server.log | 24622 | 149 lines | 70cb70d9c58bfd662c8d19d6c99a470762da5cf189296e3676495b51e83a9454 |
| benchmarks/step12_runs/20261217_082340/hybrid25/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_082340/hybrid25/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_082340/rows.json | 47870 | 30 items, list | 3be27df7c53c030f22739d5dfc676d0310878ec88ea0759704032d9cd1a19790 |
| benchmarks/step12_runs/20261217_082858/rows.json | 8049 | 5 items, list | a764a9f0a6494ffc2d004f0f173e8c67d4c05db6ef5c80a52a111bc9fe14911b |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082858/spill_exact/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082858/spill_exact/args.json | 684 | 39 items, list | 468af500123080e34b6ec9011856e4b8757869521bc6befdd1fdbd0581b46392 |
| benchmarks/step12_runs/20261217_082858/spill_exact/gpu.csv | 3720 | 98 lines | 561685850ad2ee5e376ea98554d2d57020f87b5afc37eb413fe91d961de37550 |
| benchmarks/step12_runs/20261217_082858/spill_exact/server.log | 4294 | 25 lines | 713d19e2e08ed9577bdd438ec1dd361302308f78f1b51ba78c50ede23d3364d5 |
| benchmarks/step12_runs/20261217_082858/spill_exact/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_082858/spill_exact/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step12_runs/20261217_082948/rows.json | 8227 | 5 items, list | bd8690d5750334b6d49da62a47cc679657e0a8e7b260c03c894550ec67e36a89 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/args.json | 685 | 39 items, list | 886e0e8985e568e5d18eea16ba6567e668493abc8acf9d89c42bb35f05b1832b |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/gpu.csv | 3074 | 81 lines | 8190eb7b5dfca19ae9319e57add40d6e0659d32f2bcc89b3eb3fe68e1ac0fd2b |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/server.log | 4535 | 25 lines | 17f4c25c7ccf04ec5de71489113f742ed98d1552d031560537c7edda0ef4b1ba |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_082948/spill_exact_on/warm.sse | 1370 | 10 events, DONE True | 684a1391eee5a6e6fda65dd3683c97849cb98cf431a34adf3edbf5ad09b7441e |
| benchmarks/step12_runs/20261217_083029/rows.json | 8042 | 5 items, list | f06dfa05eb0cbf5c418db76dc8fafe436ccac60343885be3b241b03065343e1f |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_0.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_1.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_2.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_3.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083029/spill_recent/128_4.sse | 2002 | 14 events, DONE True | c09338e93cf9647217cc1c4400070bd0a10b7da4e73dfb58c09cf84f8e4fa6be |
| benchmarks/step12_runs/20261217_083029/spill_recent/args.json | 685 | 39 items, list | 3919e1aeef8527bc5725a3fc9e74642c22fa56de2863fe86d773bc83485eb2e3 |
| benchmarks/step12_runs/20261217_083029/spill_recent/gpu.csv | 2049 | 54 lines | 04a554e8d963ca6632d3eabfe3f0916947f13fff386966dd82416faea69cb55a |
| benchmarks/step12_runs/20261217_083029/spill_recent/server.log | 4307 | 25 lines | 7f1c7350dbe0569797762a2b5e01d6328a053020032579cc7ef75018b2a62280 |
| benchmarks/step12_runs/20261217_083029/spill_recent/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_083029/spill_recent/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_083057/rows.json | 8071 | 5 items, list | 6c2afea8fb3f106183adac7d499f413a484f93f66b0c746d526aa2a7e9b2eaae |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083057/spill_importance/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083057/spill_importance/args.json | 694 | 39 items, list | ed250a97e3b2ab7499b0bb00476a280d046a05f85fa5ecb1db3187d6d949e328 |
| benchmarks/step12_runs/20261217_083057/spill_importance/gpu.csv | 2048 | 54 lines | 0733af8be378655758091dd9990c9439b8529d90a1fbc1eab10d83be78a1237f |
| benchmarks/step12_runs/20261217_083057/spill_importance/server.log | 4307 | 25 lines | b3f4f2808d63a70a8f9f9c9e94ea3718780250683f02530ac9c2fadbe96b4e82 |
| benchmarks/step12_runs/20261217_083057/spill_importance/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_083057/spill_importance/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_083125/rows.json | 8054 | 5 items, list | 7f1074606b7a3d67a7f7bee600e6d3d872881d5c87764476254c0e0c078182df |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/args.json | 686 | 39 items, list | fbe2f7576f249fc2c8b0881e1cb0bf8eb988216803dc9c25522f64dfe8040d78 |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/gpu.csv | 2048 | 54 lines | 324e88b56d942ce9c371b7b1824c69823bc73aee94cfe4cd72ba83c8f0430e9e |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/server.log | 4308 | 25 lines | 4c95300f10de7bd4086dfff5f2e533c2ec8dc1b30ef15b356388289c05e88bcc |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_083125/spill_hybrid/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_083152/rows.json | 8248 | 5 items, list | a94776d5c12825bc385e89f62c2134db1d259532663cbbb24aa857b16cd07c3f |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_0.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_0.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_1.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_1.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_2.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_2.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_3.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_3.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_4.json | 500 | 5 items, model,messages,temperature,max_tokens,stream | af2f913c45369f191f468032aa195135f505849b50925bda860165d418d144a8 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/128_4.sse | 2011 | 14 events, DONE True | bacaf674e34d21962729adb673715d37cc23cc447af6721648bea359a58ae1f3 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/args.json | 688 | 39 items, list | 89b54ee80137aa95656f97276ad5e23aa4aca2d2be97dc408447f622f38779bf |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/gpu.csv | 1630 | 43 lines | 1783d85a7dfec16b453ddf60cdef96825a3fa1d3467a3a897015dcb2454bf05b |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/server.log | 4538 | 25 lines | ab160d296290d56d63abc14ad6d4b1c072aadd1d891f8c0480e2309aac1845c8 |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/warm.json | 347 | 5 items, model,messages,temperature,max_tokens,stream | 8fdb4305e68e4fa4b204eb26725234e7c33740e3e513d10525ce5d2fd1efac0c |
| benchmarks/step12_runs/20261217_083152/spill_hybrid_on/warm.sse | 1383 | 10 events, DONE True | b931cfd0e94f40d07b2b91aa44c4efdd8cb224d6d86cfedd4ce65d94e5d25c19 |
| benchmarks/step12_runs/20261217_083242/exact/args.json | 627 | 35 items, list | 1559b0e8024bc99fbe38c348648064235b3973af863c14924befea67cf15ccad |
| benchmarks/step12_runs/20261217_083242/exact/gpu.csv | 2048 | 54 lines | 4674d52d2828286bc0bdfce194c85a11f30efc9fdf6acefbac4859613b3d353b |
| benchmarks/step12_runs/20261217_083242/exact/server.log | 5471 | 33 lines | 7aee96b6a9eef2241697cb9ab193be3a82aa568d6d446443acaa759d2b8ee6aa |
| benchmarks/step12_runs/20261217_083242/exact/task0_0.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083242/exact/task0_0.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083242/exact/task0_1.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083242/exact/task0_1.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083242/exact/task1_0.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083242/exact/task1_0.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083242/exact/task1_1.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083242/exact/task1_1.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083242/exact/task2_0.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083242/exact/task2_0.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083242/exact/task2_1.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083242/exact/task2_1.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083242/exact/task3_0.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083242/exact/task3_0.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083242/exact/task3_1.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083242/exact/task3_1.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083242/exact/tasks.json | 799 | 8 items, list | 4263d5285abad996d8d9b5d6f88883b971ff2330e3737949ed807ef420d5cdc9 |
| benchmarks/step12_runs/20261217_083310/recent/args.json | 629 | 35 items, list | 656e95d31d7d3e4274b78ff09dd2fd265ebe72f604971faae01336b83d1a25ba |
| benchmarks/step12_runs/20261217_083310/recent/gpu.csv | 2162 | 57 lines | 3c895a3571dcef40c3eeff557d417dd66ba3c1798e658e4f2df7a8927d07b7d0 |
| benchmarks/step12_runs/20261217_083310/recent/server.log | 5540 | 33 lines | ada5f8e1dac6e0873ef2fb5412a855c8273b7c171fdaab45c132bec33a222bb5 |
| benchmarks/step12_runs/20261217_083310/recent/task0_0.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083310/recent/task0_0.sse | 453 | 4 events, DONE True | 83225348473dd90d810f510f95830c8a44f13fe61bd3f132c82c2ddb7ca23533 |
| benchmarks/step12_runs/20261217_083310/recent/task0_1.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083310/recent/task0_1.sse | 453 | 4 events, DONE True | 83225348473dd90d810f510f95830c8a44f13fe61bd3f132c82c2ddb7ca23533 |
| benchmarks/step12_runs/20261217_083310/recent/task1_0.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083310/recent/task1_0.sse | 450 | 4 events, DONE True | b7507dfb22a9091fb869018a9f2ba5f4dbce4f58f2fd395bf75e4c50740912f4 |
| benchmarks/step12_runs/20261217_083310/recent/task1_1.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083310/recent/task1_1.sse | 450 | 4 events, DONE True | b7507dfb22a9091fb869018a9f2ba5f4dbce4f58f2fd395bf75e4c50740912f4 |
| benchmarks/step12_runs/20261217_083310/recent/task2_0.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083310/recent/task2_0.sse | 1940 | 14 events, DONE True | fd9f32f04e5914a4ca66ccea7825d49c4b7308ea6ecf8dd6e50e473576d9d8b0 |
| benchmarks/step12_runs/20261217_083310/recent/task2_1.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083310/recent/task2_1.sse | 1940 | 14 events, DONE True | fd9f32f04e5914a4ca66ccea7825d49c4b7308ea6ecf8dd6e50e473576d9d8b0 |
| benchmarks/step12_runs/20261217_083310/recent/task3_0.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083310/recent/task3_0.sse | 454 | 4 events, DONE True | 082776a56eea314181d009920ec1b97f2c585c32717e1ce3a5d4ddfa83ba189e |
| benchmarks/step12_runs/20261217_083310/recent/task3_1.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083310/recent/task3_1.sse | 454 | 4 events, DONE True | 082776a56eea314181d009920ec1b97f2c585c32717e1ce3a5d4ddfa83ba189e |
| benchmarks/step12_runs/20261217_083310/recent/tasks.json | 827 | 8 items, list | 020049eca7d63066444a915cf0c12e4458b00f09be3c690b1c1797f12f993586 |
| benchmarks/step12_runs/20261217_083338/importance/args.json | 637 | 35 items, list | deb056e0863f54441417d65e40b67313756db0cdbb5ef31adb05d9bdac197063 |
| benchmarks/step12_runs/20261217_083338/importance/gpu.csv | 2085 | 55 lines | 05e3a54ab4b95eb87e19f133c8414ad72ab823287cac08601d16f5e58b933da0 |
| benchmarks/step12_runs/20261217_083338/importance/server.log | 5534 | 33 lines | 3c13922c3bbc336655797674f023fc764d733e0440156e5a376f3507d322042e |
| benchmarks/step12_runs/20261217_083338/importance/task0_0.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083338/importance/task0_0.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083338/importance/task0_1.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083338/importance/task0_1.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083338/importance/task1_0.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083338/importance/task1_0.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083338/importance/task1_1.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083338/importance/task1_1.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083338/importance/task2_0.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083338/importance/task2_0.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083338/importance/task2_1.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083338/importance/task2_1.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083338/importance/task3_0.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083338/importance/task3_0.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083338/importance/task3_1.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083338/importance/task3_1.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083338/importance/tasks.json | 799 | 8 items, list | 4263d5285abad996d8d9b5d6f88883b971ff2330e3737949ed807ef420d5cdc9 |
| benchmarks/step12_runs/20261217_083406/hybrid/args.json | 629 | 35 items, list | 07666c66d6694b18f95afd3ecee9a957251240aac54436e9724ee232f0863a96 |
| benchmarks/step12_runs/20261217_083406/hybrid/gpu.csv | 2087 | 55 lines | 57331eea605067922bd9df9b95cce52d1221904119f8d8921e9697286ce5ee58 |
| benchmarks/step12_runs/20261217_083406/hybrid/server.log | 5534 | 33 lines | 9240e28e605c284ec6712284c63a8c7baa20e72e78c480acf73b2afe2e4b97ce |
| benchmarks/step12_runs/20261217_083406/hybrid/task0_0.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083406/hybrid/task0_0.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083406/hybrid/task0_1.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083406/hybrid/task0_1.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083406/hybrid/task1_0.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083406/hybrid/task1_0.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083406/hybrid/task1_1.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083406/hybrid/task1_1.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083406/hybrid/task2_0.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083406/hybrid/task2_0.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083406/hybrid/task2_1.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083406/hybrid/task2_1.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083406/hybrid/task3_0.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083406/hybrid/task3_0.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083406/hybrid/task3_1.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083406/hybrid/task3_1.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083406/hybrid/tasks.json | 799 | 8 items, list | 4263d5285abad996d8d9b5d6f88883b971ff2330e3737949ed807ef420d5cdc9 |
| benchmarks/step12_runs/20261217_083434/hybrid25/args.json | 631 | 35 items, list | 32b0e605e2a98b5c85beaf9f783a527159d13d3da6ef0c97712d458d7c3b13f0 |
| benchmarks/step12_runs/20261217_083434/hybrid25/gpu.csv | 2085 | 55 lines | 8231517709ed5683595497acba70d17f547c05aa867cf450bb2a494764a1bb02 |
| benchmarks/step12_runs/20261217_083434/hybrid25/server.log | 5522 | 33 lines | 64c568e3333a4d99f312ca3f2eb5601784c131c351c59af394a76ce401b601f4 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task0_0.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task0_0.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task0_1.json | 1117 | 5 items, model,messages,temperature,max_tokens,stream | 0f61332bb2aec9b12be30a84dcad1f78b9c2d8d21a312d8bea3f95f575db3bb1 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task0_1.sse | 453 | 4 events, DONE True | 6535eb7c1eb917a31a48bd28fc5d70b7834c262cb53fc2d67b866c7870f0b272 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task1_0.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task1_0.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083434/hybrid25/task1_1.json | 1142 | 5 items, model,messages,temperature,max_tokens,stream | 2ce6a8a5685585316e887f28319e42529fcf3f557dfba1e90d85e391e53e89f4 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task1_1.sse | 450 | 4 events, DONE True | 9c351e1c21e3733414fd0b829251eaf5f0f8f92b63b64ec1c2d1433dbf367b3b |
| benchmarks/step12_runs/20261217_083434/hybrid25/task2_0.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task2_0.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083434/hybrid25/task2_1.json | 1112 | 5 items, model,messages,temperature,max_tokens,stream | 01960434238bc83e7899317b78724d6a64e5bc8301de2933ea9455ce046c0794 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task2_1.sse | 450 | 4 events, DONE True | 1e43ba893406b9155327ab93e19c77930b97fa3c96a3bbbfdffe96f555bcc82b |
| benchmarks/step12_runs/20261217_083434/hybrid25/task3_0.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083434/hybrid25/task3_0.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083434/hybrid25/task3_1.json | 1126 | 5 items, model,messages,temperature,max_tokens,stream | a2be7a98651f58d2d5fceadd1f0299a8a2d1b974b859d234c6f4abd021f84eef |
| benchmarks/step12_runs/20261217_083434/hybrid25/task3_1.sse | 602 | 5 events, DONE True | 92ce0342f1d039082dbc68d4463b50fe2abd2b3d1f9b76c9fb94c61e7c1a3a24 |
| benchmarks/step12_runs/20261217_083434/hybrid25/tasks.json | 799 | 8 items, list | 4263d5285abad996d8d9b5d6f88883b971ff2330e3737949ed807ef420d5cdc9 |
| benchmarks/step12_runs/20261217_083510/probe0exact/args.json | 633 | 35 items, list | eb09c1f97f6b04674d68a45387280a5ebc69b734db6c5efa82110b6d79f56faf |
| benchmarks/step12_runs/20261217_083510/probe0exact/gpu.csv | 300 | 8 lines | d822fe616321020f83e891e00d4f4b84523f4d545423f31337b08dbd9624a71d |
| benchmarks/step12_runs/20261217_083510/probe0exact/passage.json | 609 | 5 items, model,messages,temperature,max_tokens,stream | 5dcda29f83df789d226bca95eb329c02b00abbe07513bae98f6d90641605641a |
| benchmarks/step12_runs/20261217_083510/probe0exact/passage.sse | 3829 | 26 events, DONE True | 52509ad4a365e4b89c11d30dbd0a2f323e6c09ec8d2145ffc0ecf6e76558e4ad |
| benchmarks/step12_runs/20261217_083510/probe0exact/probe.json | 1394 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 7b752fbcddf2739cef86bb1ceb3fb5565bfaf214bacf630d736d79e612cd17a3 |
| benchmarks/step12_runs/20261217_083510/probe0exact/server.log | 942 | 5 lines | 381f81f71b93f36f389705b5f81f32bd4d1277619a5b04862bbcd11de62123ae |
| benchmarks/step12_runs/20261217_083510/probe0exact/trace.bin | 14585952 | binary | 184013b4510380b9435becee82196873e08ad4144c44100854041282aa00463c |
| benchmarks/step12_runs/20261217_083514/probe0recent/args.json | 635 | 35 items, list | ae672e1d5289d0fb813cdd7c49b21e8fccf8a216a201e5c1ceb03f527b1d28ae |
| benchmarks/step12_runs/20261217_083514/probe0recent/gpu.csv | 337 | 9 lines | ce76e8823109bdac6e2113ee767d1bfadf8618abc14f6f738e0e1f6c413cb17a |
| benchmarks/step12_runs/20261217_083514/probe0recent/passage.json | 609 | 5 items, model,messages,temperature,max_tokens,stream | 5dcda29f83df789d226bca95eb329c02b00abbe07513bae98f6d90641605641a |
| benchmarks/step12_runs/20261217_083514/probe0recent/passage.sse | 3829 | 26 events, DONE True | 52509ad4a365e4b89c11d30dbd0a2f323e6c09ec8d2145ffc0ecf6e76558e4ad |
| benchmarks/step12_runs/20261217_083514/probe0recent/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 6ebc6bcef0008ca3ef270beb8f9443432cde7ae4cb548688b743ff5015c49d22 |
| benchmarks/step12_runs/20261217_083514/probe0recent/server.log | 950 | 5 lines | 3209540231f550c5289dbefbca8a9fe86b48f375f8f23749824acc7591e216cd |
| benchmarks/step12_runs/20261217_083514/probe0recent/trace.bin | 14585952 | binary | ac6d441e271bec7a1d6a658c0d084f6b1a2cdf1076a802f4adfaf03135c6082c |
| benchmarks/step12_runs/20261217_083519/probe0importance/args.json | 643 | 35 items, list | 3c1d41e1a4cb511f2aa1ce124ae2d855a8611cf0955208d5a6c079a574daec68 |
| benchmarks/step12_runs/20261217_083519/probe0importance/gpu.csv | 300 | 8 lines | 7660dbbd87f53f6368bc0464768583816b8abb61c24d47c10afaf77064ad7d1a |
| benchmarks/step12_runs/20261217_083519/probe0importance/passage.json | 609 | 5 items, model,messages,temperature,max_tokens,stream | 5dcda29f83df789d226bca95eb329c02b00abbe07513bae98f6d90641605641a |
| benchmarks/step12_runs/20261217_083519/probe0importance/passage.sse | 3829 | 26 events, DONE True | 52509ad4a365e4b89c11d30dbd0a2f323e6c09ec8d2145ffc0ecf6e76558e4ad |
| benchmarks/step12_runs/20261217_083519/probe0importance/probe.json | 1398 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | c8c04728fc4bea9267a8712f3cbab3bf1e8087af2579573ab4485583f9eadb01 |
| benchmarks/step12_runs/20261217_083519/probe0importance/server.log | 950 | 5 lines | 8a4fd377756b401b8587d34015365b5cccf5aa92c3e52731c2a3a82334554677 |
| benchmarks/step12_runs/20261217_083519/probe0importance/trace.bin | 14585952 | binary | 706de5d202b3b250b2b904da24ee2742332f79e619197f5a19e3789e93e965ca |
| benchmarks/step12_runs/20261217_083523/probe0hybrid/args.json | 635 | 35 items, list | d71cc78d1587adbdee2033c7ba34a0232b3ff8a6531435316d18a6cc13e3aae7 |
| benchmarks/step12_runs/20261217_083523/probe0hybrid/gpu.csv | 300 | 8 lines | 60b3db8e08eadf26bfb00d804b79a8c47f7a6be10253d9dd3b7ee19c59bd5827 |
| benchmarks/step12_runs/20261217_083523/probe0hybrid/passage.json | 609 | 5 items, model,messages,temperature,max_tokens,stream | 5dcda29f83df789d226bca95eb329c02b00abbe07513bae98f6d90641605641a |
| benchmarks/step12_runs/20261217_083523/probe0hybrid/passage.sse | 3829 | 26 events, DONE True | 52509ad4a365e4b89c11d30dbd0a2f323e6c09ec8d2145ffc0ecf6e76558e4ad |
| benchmarks/step12_runs/20261217_083523/probe0hybrid/probe.json | 1400 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | b8530b53f8b54c5a7841c545f5cecefc0208b68e5ea22ba1dad767c0b9a16ac4 |
| benchmarks/step12_runs/20261217_083523/probe0hybrid/server.log | 950 | 5 lines | 4fbfab1fe2f348e8b6a5125691327f938f94a9675b893b651f1093ef6fb53304 |
| benchmarks/step12_runs/20261217_083523/probe0hybrid/trace.bin | 14585952 | binary | 1f07c07ddc92b6264983b28176a28ea97dc99f6ce95f1b799993e1cb8f639caf |
| benchmarks/step12_runs/20261217_083527/probe0hybrid25/args.json | 637 | 35 items, list | 8799f50e07647beaca149c4a9d178446bed9648b7dbd385185ce762e06571953 |
| benchmarks/step12_runs/20261217_083527/probe0hybrid25/gpu.csv | 299 | 8 lines | 32176b0985fe29bfbbd137716a4d30de713f534b2763e8e33610a12793cbf42c |
| benchmarks/step12_runs/20261217_083527/probe0hybrid25/passage.json | 609 | 5 items, model,messages,temperature,max_tokens,stream | 5dcda29f83df789d226bca95eb329c02b00abbe07513bae98f6d90641605641a |
| benchmarks/step12_runs/20261217_083527/probe0hybrid25/passage.sse | 3829 | 26 events, DONE True | 52509ad4a365e4b89c11d30dbd0a2f323e6c09ec8d2145ffc0ecf6e76558e4ad |
| benchmarks/step12_runs/20261217_083527/probe0hybrid25/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 088b67cdbe33e5652ec5a28a419caa9deef232fb4b8c79ed0c132ee3d23bc983 |
| benchmarks/step12_runs/20261217_083527/probe0hybrid25/server.log | 949 | 5 lines | 5140aee3b6250cff44e8e57eb27efad65eda72103e18869ff1388725abc10b9f |
| benchmarks/step12_runs/20261217_083527/probe0hybrid25/trace.bin | 14585952 | binary | 067df378729765e0f014ef754adaef999696d1c8b859ab721913ddeaf3c81fa8 |
| benchmarks/step12_runs/20261217_083531/probe1exact/args.json | 633 | 35 items, list | 98344082ff1f747ff5ef8216410396c256d937f55d4f4593800ecb27a2ef2777 |
| benchmarks/step12_runs/20261217_083531/probe1exact/gpu.csv | 300 | 8 lines | a717d2d518d052a9c32ee5cf508cca9935834aa61abd4306db9ead83b7062f0d |
| benchmarks/step12_runs/20261217_083531/probe1exact/passage.json | 608 | 5 items, model,messages,temperature,max_tokens,stream | 42a5bd2bff6c25dbca59fa6d3ee08609e2a106a15cf3c195e0372f97680a8a3b |
| benchmarks/step12_runs/20261217_083531/probe1exact/passage.sse | 3820 | 26 events, DONE True | 718b181f29adfe3b2d40d108cbc6a98197153aba60d183c07136ca6fdc0bc791 |
| benchmarks/step12_runs/20261217_083531/probe1exact/probe.json | 1390 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | fc9e59739ffaa30cebd147d001ce2c1d4da6c1c4d1ac7723c8eb8d59d72676ec |
| benchmarks/step12_runs/20261217_083531/probe1exact/server.log | 942 | 5 lines | c33736547227f5a22cd14dc109b9f229e79a994672ff9fb731f233dcb6d2a621 |
| benchmarks/step12_runs/20261217_083531/probe1exact/trace.bin | 14585952 | binary | 72155c0042921741b6f3297faeaad8fba3c4135286b403105041fd1b316e10f1 |
| benchmarks/step12_runs/20261217_083535/probe1recent/args.json | 635 | 35 items, list | eb47821a7133315bd7eb1f37202774c3d81ce9ac1a08d98a3b34518bb08c786c |
| benchmarks/step12_runs/20261217_083535/probe1recent/gpu.csv | 300 | 8 lines | 989da8998d9fb7c75cdc6df7281f683a8af548cfd09a9b6531d29dda95cabdc0 |
| benchmarks/step12_runs/20261217_083535/probe1recent/passage.json | 608 | 5 items, model,messages,temperature,max_tokens,stream | 42a5bd2bff6c25dbca59fa6d3ee08609e2a106a15cf3c195e0372f97680a8a3b |
| benchmarks/step12_runs/20261217_083535/probe1recent/passage.sse | 3820 | 26 events, DONE True | 718b181f29adfe3b2d40d108cbc6a98197153aba60d183c07136ca6fdc0bc791 |
| benchmarks/step12_runs/20261217_083535/probe1recent/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 5c2f6deb83b50ba7e8b117a79521e13b628d9798c121dbd66f2618185abd082d |
| benchmarks/step12_runs/20261217_083535/probe1recent/server.log | 950 | 5 lines | b80d770be9de8b2bc588becfc34ab3805325888636c62ce2fefa3ee4b48b220a |
| benchmarks/step12_runs/20261217_083535/probe1recent/trace.bin | 14585952 | binary | 24ea0d86a5b5a250dc4fec6cbca4d5087edce22722682c575f77595f72581f84 |
| benchmarks/step12_runs/20261217_083539/probe1importance/args.json | 643 | 35 items, list | 4cca627f1472d83a5e5a1ffe7ce13bb033d5d1883a0d6786f1a42cd66c9fdb38 |
| benchmarks/step12_runs/20261217_083539/probe1importance/gpu.csv | 337 | 9 lines | 9624c38ea23aeb4e6e5a34552352c6e21e820e30cc47793deaaabd4d4935e036 |
| benchmarks/step12_runs/20261217_083539/probe1importance/passage.json | 608 | 5 items, model,messages,temperature,max_tokens,stream | 42a5bd2bff6c25dbca59fa6d3ee08609e2a106a15cf3c195e0372f97680a8a3b |
| benchmarks/step12_runs/20261217_083539/probe1importance/passage.sse | 3820 | 26 events, DONE True | 718b181f29adfe3b2d40d108cbc6a98197153aba60d183c07136ca6fdc0bc791 |
| benchmarks/step12_runs/20261217_083539/probe1importance/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 42746966617979304ea5ada52aa5ba93e0dc3013da9a419bfddd5e22fb658391 |
| benchmarks/step12_runs/20261217_083539/probe1importance/server.log | 950 | 5 lines | 94cf4d344198d4229f065bb14fe79a243d43da0c1677d5033cc49a8602292d8f |
| benchmarks/step12_runs/20261217_083539/probe1importance/trace.bin | 14585952 | binary | 8491a8aa4fce090b0566f4a2c5514a8d48b1fd4feaf187ac264634e5da3a5cb6 |
| benchmarks/step12_runs/20261217_083543/probe1hybrid/args.json | 635 | 35 items, list | 071fec312d93ea4905c05b842e046085a07f5c760feee9622c383273fe0c114c |
| benchmarks/step12_runs/20261217_083543/probe1hybrid/gpu.csv | 299 | 8 lines | 82148f9b5839c94b503a067aa55ad179812bdd041939a771612d885df473c3ab |
| benchmarks/step12_runs/20261217_083543/probe1hybrid/passage.json | 608 | 5 items, model,messages,temperature,max_tokens,stream | 42a5bd2bff6c25dbca59fa6d3ee08609e2a106a15cf3c195e0372f97680a8a3b |
| benchmarks/step12_runs/20261217_083543/probe1hybrid/passage.sse | 3820 | 26 events, DONE True | 718b181f29adfe3b2d40d108cbc6a98197153aba60d183c07136ca6fdc0bc791 |
| benchmarks/step12_runs/20261217_083543/probe1hybrid/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 5100d2fbd1de83a237e5f4779e68f37e694f1ce758b6f2da060a17dc6c09db06 |
| benchmarks/step12_runs/20261217_083543/probe1hybrid/server.log | 950 | 5 lines | 6d2288ee4c79f3674dbbd84430428de4951f54c37be35d11b9bff9a30e6a7208 |
| benchmarks/step12_runs/20261217_083543/probe1hybrid/trace.bin | 14585952 | binary | 21c70bf942acc9e55369ac8579e84ca20934befb95e35480081a99270d41d538 |
| benchmarks/step12_runs/20261217_083547/probe1hybrid25/args.json | 637 | 35 items, list | e88d507ea3de5444f7706c9053f0df2341afbb4e5908d7bf9cb6150a39a1d340 |
| benchmarks/step12_runs/20261217_083547/probe1hybrid25/gpu.csv | 337 | 9 lines | c8be48439580873eb632297a8205e284ce98214d0557a3d4bf227b785a10a21c |
| benchmarks/step12_runs/20261217_083547/probe1hybrid25/passage.json | 608 | 5 items, model,messages,temperature,max_tokens,stream | 42a5bd2bff6c25dbca59fa6d3ee08609e2a106a15cf3c195e0372f97680a8a3b |
| benchmarks/step12_runs/20261217_083547/probe1hybrid25/passage.sse | 3820 | 26 events, DONE True | 718b181f29adfe3b2d40d108cbc6a98197153aba60d183c07136ca6fdc0bc791 |
| benchmarks/step12_runs/20261217_083547/probe1hybrid25/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 62cbcedeffbc08f6d10d6000d857134fef8848fda193f1ade41c278ea7d5c8d1 |
| benchmarks/step12_runs/20261217_083547/probe1hybrid25/server.log | 949 | 5 lines | f8beebf3e72013cf578f6e48335c566ae730736f0521a502f5840fedc0f143ed |
| benchmarks/step12_runs/20261217_083547/probe1hybrid25/trace.bin | 14585952 | binary | d115a829d2356ea783010a8d6321268da6faae5ca6106a925ffe26f77d312b6e |
| benchmarks/step12_runs/20261217_083552/probe2exact/args.json | 633 | 35 items, list | dfdcdb24419559724603b151e6d5c3bf3e875a2c29ac1eacf1ec9bbcf061c49a |
| benchmarks/step12_runs/20261217_083552/probe2exact/gpu.csv | 337 | 9 lines | f76af527dc75a3e98ece040d4456d597e8dd89b5d8b156ead0180294f84c7b2b |
| benchmarks/step12_runs/20261217_083552/probe2exact/passage.json | 634 | 5 items, model,messages,temperature,max_tokens,stream | 684b894a285330c6a7dc3df6e2e2e9a8bd7983cd8672bd96b18e0477f6a3cdca |
| benchmarks/step12_runs/20261217_083552/probe2exact/passage.sse | 3828 | 26 events, DONE True | b19729047bfb1c2a40a8c9a58d91aaa87e27ac254ea70b84423cbfd387fe293e |
| benchmarks/step12_runs/20261217_083552/probe2exact/probe.json | 1392 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 2e96ff70a902d684f1189089f026bc9460a85793e95d380b46b0b342d78620aa |
| benchmarks/step12_runs/20261217_083552/probe2exact/server.log | 942 | 5 lines | 99d1f1d87ebfc47601f2d32dcd86602583d81774f0f9e65750ae316d4fd5c9af |
| benchmarks/step12_runs/20261217_083552/probe2exact/trace.bin | 14585952 | binary | cd911cf1bcd5b5ca2a61e12ed8da52e03b03d1044b3b879b5b765cb22f23effc |
| benchmarks/step12_runs/20261217_083556/probe2recent/args.json | 635 | 35 items, list | 691e1f64a798424e359dffb8c2ff9ad24f125b3b9d8f872a55615de5982a9a7b |
| benchmarks/step12_runs/20261217_083556/probe2recent/gpu.csv | 300 | 8 lines | ccc533f9a1f75a8fbf9ba1e61533e41f385c2c0fb2cf3b34923a26fc99f7a271 |
| benchmarks/step12_runs/20261217_083556/probe2recent/passage.json | 634 | 5 items, model,messages,temperature,max_tokens,stream | 684b894a285330c6a7dc3df6e2e2e9a8bd7983cd8672bd96b18e0477f6a3cdca |
| benchmarks/step12_runs/20261217_083556/probe2recent/passage.sse | 3828 | 26 events, DONE True | b19729047bfb1c2a40a8c9a58d91aaa87e27ac254ea70b84423cbfd387fe293e |
| benchmarks/step12_runs/20261217_083556/probe2recent/probe.json | 1396 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 63e31561da0457c69e30cc8ba0f340892a5af11be3f9f75ede9e3e76e7c8ac97 |
| benchmarks/step12_runs/20261217_083556/probe2recent/server.log | 949 | 5 lines | 9d1e45593f3ece9971f8c05cff717a4f5e777a90159e4b18bcac247c80220ada |
| benchmarks/step12_runs/20261217_083556/probe2recent/trace.bin | 14585952 | binary | 25f2fb55f8f6686b420570d843373907741b8a410a54c9e388921da234d35b4c |
| benchmarks/step12_runs/20261217_083600/probe2importance/args.json | 643 | 35 items, list | c9d376b57c92d06786309ad097f3cd7312da05fb6004d836aea30997745685ee |
| benchmarks/step12_runs/20261217_083600/probe2importance/gpu.csv | 299 | 8 lines | f6c6cd75d9332fd70f004c7c9a0f69db5896ca83440bbae0d431e16845ee5527 |
| benchmarks/step12_runs/20261217_083600/probe2importance/passage.json | 634 | 5 items, model,messages,temperature,max_tokens,stream | 684b894a285330c6a7dc3df6e2e2e9a8bd7983cd8672bd96b18e0477f6a3cdca |
| benchmarks/step12_runs/20261217_083600/probe2importance/passage.sse | 3828 | 26 events, DONE True | b19729047bfb1c2a40a8c9a58d91aaa87e27ac254ea70b84423cbfd387fe293e |
| benchmarks/step12_runs/20261217_083600/probe2importance/probe.json | 1397 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 83893e16c280c91ac3834a93592d3a6f6fe21fb7a7d75bfdef196fed4624bef6 |
| benchmarks/step12_runs/20261217_083600/probe2importance/server.log | 948 | 5 lines | baa7399b68678a7565afca9a44be716367fb964c563c556116ee6b75aed277e0 |
| benchmarks/step12_runs/20261217_083600/probe2importance/trace.bin | 14585952 | binary | 64d988fbc5c3672444c5d420eacab55891bdb3cfbef6c7cf8984ff616fa31b4a |
| benchmarks/step12_runs/20261217_083604/probe2hybrid/args.json | 635 | 35 items, list | 30484841d8bc9677f7dc812d6a2da94c67e38d0d2fef05c12e146dfc15122e6e |
| benchmarks/step12_runs/20261217_083604/probe2hybrid/gpu.csv | 299 | 8 lines | fad11635ead000c1675ff6e05b585afc3ffe83d5b9e666d9413ddc87fe9a45f5 |
| benchmarks/step12_runs/20261217_083604/probe2hybrid/passage.json | 634 | 5 items, model,messages,temperature,max_tokens,stream | 684b894a285330c6a7dc3df6e2e2e9a8bd7983cd8672bd96b18e0477f6a3cdca |
| benchmarks/step12_runs/20261217_083604/probe2hybrid/passage.sse | 3828 | 26 events, DONE True | b19729047bfb1c2a40a8c9a58d91aaa87e27ac254ea70b84423cbfd387fe293e |
| benchmarks/step12_runs/20261217_083604/probe2hybrid/probe.json | 1398 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 3a9d3f0d56a4d674faf54f93f2e696a590a049e39e338406096690a25c170e92 |
| benchmarks/step12_runs/20261217_083604/probe2hybrid/server.log | 949 | 5 lines | 9f12a6aa09b108306912afb5819feae94f15d8403d176d969b8fbf37bbb776c6 |
| benchmarks/step12_runs/20261217_083604/probe2hybrid/trace.bin | 14585952 | binary | cbab9072f3b59d0a45240ea34f1f5a35d7c6db735761c58ad9cb24594540ac54 |
| benchmarks/step12_runs/20261217_083608/probe2hybrid25/args.json | 637 | 35 items, list | a7f7863ce7771ee02569ddb13246f9aba951635ed38f5b78a41d7a36f06105c1 |
| benchmarks/step12_runs/20261217_083608/probe2hybrid25/gpu.csv | 299 | 8 lines | b6cdd741dd509527da8571a9922181c8922d71519b763abb64962dcee693edf9 |
| benchmarks/step12_runs/20261217_083608/probe2hybrid25/passage.json | 634 | 5 items, model,messages,temperature,max_tokens,stream | 684b894a285330c6a7dc3df6e2e2e9a8bd7983cd8672bd96b18e0477f6a3cdca |
| benchmarks/step12_runs/20261217_083608/probe2hybrid25/passage.sse | 3828 | 26 events, DONE True | b19729047bfb1c2a40a8c9a58d91aaa87e27ac254ea70b84423cbfd387fe293e |
| benchmarks/step12_runs/20261217_083608/probe2hybrid25/probe.json | 1398 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 521c5661bc8ae5004853761adba742c8f293380d661c1426c5cf8a37198845fe |
| benchmarks/step12_runs/20261217_083608/probe2hybrid25/server.log | 949 | 5 lines | 40015d95132f5f2592c79eab36ff1cedcf073d0b9ad7245d1c175ecce1724504 |
| benchmarks/step12_runs/20261217_083608/probe2hybrid25/trace.bin | 14585952 | binary | d3c983848a860cd0072f094fd2c270e5e5ef67a3a4be4c58ee16e93c5d843ef6 |
| benchmarks/step12_runs/20261217_083612/probe3exact/args.json | 633 | 35 items, list | 157994d16d9ac01c7041b54dafe549db2dbc4ef840de0474dddfc4f40157eebd |
| benchmarks/step12_runs/20261217_083612/probe3exact/gpu.csv | 299 | 8 lines | 5ad52a7bc8f44a1efa4b642ddefb18bdabe1a0debdbd81a5f594a979db718ac6 |
| benchmarks/step12_runs/20261217_083612/probe3exact/passage.json | 622 | 5 items, model,messages,temperature,max_tokens,stream | 637518f554dcac64c549cc6e1ef7f74ba9c82c31980361f6f79f5526ee246007 |
| benchmarks/step12_runs/20261217_083612/probe3exact/passage.sse | 3826 | 26 events, DONE True | 90e287878b777097adf40e11c15719d2d543c1b528d769ecbc6d776cbe01aa09 |
| benchmarks/step12_runs/20261217_083612/probe3exact/probe.json | 1387 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 58e84db9c89e460012710bd8d44b9c5a94ef9d2deb612e09489ddac15c7ec8c3 |
| benchmarks/step12_runs/20261217_083612/probe3exact/server.log | 942 | 5 lines | 381a1ca459c5a3ac7caf2ac018a6b110bbb31098e7a532f48d90a17edab0bf87 |
| benchmarks/step12_runs/20261217_083612/probe3exact/trace.bin | 14585952 | binary | 5fb35501a7ca3e65c738d4548d5ddd374160d4381647706a9b13428dce836ca8 |
| benchmarks/step12_runs/20261217_083617/probe3recent/args.json | 635 | 35 items, list | 461e727943d0ab6ff1fadd6f29d75b3d4131e5186d23b4f9d28a61fd0cb69c80 |
| benchmarks/step12_runs/20261217_083617/probe3recent/gpu.csv | 299 | 8 lines | b49ad637549e9215d2ffe251537eb1a922e56299330c77184f429ebf922d44d7 |
| benchmarks/step12_runs/20261217_083617/probe3recent/passage.json | 622 | 5 items, model,messages,temperature,max_tokens,stream | 637518f554dcac64c549cc6e1ef7f74ba9c82c31980361f6f79f5526ee246007 |
| benchmarks/step12_runs/20261217_083617/probe3recent/passage.sse | 3826 | 26 events, DONE True | 90e287878b777097adf40e11c15719d2d543c1b528d769ecbc6d776cbe01aa09 |
| benchmarks/step12_runs/20261217_083617/probe3recent/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 46db6cec9d1a5dbb871b373d6c91b47621b97bc2008423260b08cdb083df1fc9 |
| benchmarks/step12_runs/20261217_083617/probe3recent/server.log | 949 | 5 lines | d94c736f726b3aa5dab0e75c452523748aec501554f55e892ed0d371bdbc1abb |
| benchmarks/step12_runs/20261217_083617/probe3recent/trace.bin | 14585952 | binary | a960a844fa36f66455ef9e31137df10854aaa01a960a8fc613cb0736206bd71e |
| benchmarks/step12_runs/20261217_083621/probe3importance/args.json | 643 | 35 items, list | 9c86b35d40c7029072c6fc9bf1487b181652ffe07e9b776755676fe73e743f98 |
| benchmarks/step12_runs/20261217_083621/probe3importance/gpu.csv | 299 | 8 lines | d8f6583d84ca3aa8a750b1d8723ad3d47c26c238efc58fbaea3f1dffaf84aafc |
| benchmarks/step12_runs/20261217_083621/probe3importance/passage.json | 622 | 5 items, model,messages,temperature,max_tokens,stream | 637518f554dcac64c549cc6e1ef7f74ba9c82c31980361f6f79f5526ee246007 |
| benchmarks/step12_runs/20261217_083621/probe3importance/passage.sse | 3826 | 26 events, DONE True | 90e287878b777097adf40e11c15719d2d543c1b528d769ecbc6d776cbe01aa09 |
| benchmarks/step12_runs/20261217_083621/probe3importance/probe.json | 1398 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | b5ee92d04dc80256dc8f7785112cf0bb2933aaba22b76d80ce2159aed1a99bc7 |
| benchmarks/step12_runs/20261217_083621/probe3importance/server.log | 949 | 5 lines | dfc35828276bd3c7855b6471c378b3f046d93e43a64c7f31373e5241c566a1a0 |
| benchmarks/step12_runs/20261217_083621/probe3importance/trace.bin | 14585952 | binary | dc16a2d96edf06efe1d8bfd2ca27686656e219ad01f1ac98466f6eb2714e7328 |
| benchmarks/step12_runs/20261217_083625/probe3hybrid/args.json | 635 | 35 items, list | 0ca0c5c2c289f86381005d4f061cec692e0edb065d66d52eceda5f0b8aac626f |
| benchmarks/step12_runs/20261217_083625/probe3hybrid/gpu.csv | 299 | 8 lines | ce7ddf736a624b8646a7af38d0fa5926f72fadf10045b4c14f88ce23ede13cdd |
| benchmarks/step12_runs/20261217_083625/probe3hybrid/passage.json | 622 | 5 items, model,messages,temperature,max_tokens,stream | 637518f554dcac64c549cc6e1ef7f74ba9c82c31980361f6f79f5526ee246007 |
| benchmarks/step12_runs/20261217_083625/probe3hybrid/passage.sse | 3826 | 26 events, DONE True | 90e287878b777097adf40e11c15719d2d543c1b528d769ecbc6d776cbe01aa09 |
| benchmarks/step12_runs/20261217_083625/probe3hybrid/probe.json | 1400 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | b99e42f8d393bffbe83a45666691f9e66ff325f78860f3821e8460c918f22daf |
| benchmarks/step12_runs/20261217_083625/probe3hybrid/server.log | 950 | 5 lines | 8b6c27b2277f9b014f98ab70cd8d9f5352d05c3abe4abac6dcd2547e5dddf66f |
| benchmarks/step12_runs/20261217_083625/probe3hybrid/trace.bin | 14585952 | binary | 2aed622c1288d10a885a5a6584b60a44eca114245c87f600b33f0ccf5ab0a6ce |
| benchmarks/step12_runs/20261217_083629/probe3hybrid25/args.json | 637 | 35 items, list | 04cd573532b9c9e3b374c0a00e65fb01db9576d2c05f2d5a4ec4e9dca2f92a5f |
| benchmarks/step12_runs/20261217_083629/probe3hybrid25/gpu.csv | 299 | 8 lines | a694307b123e7f08c282ef7b572429b4655d10c6f58d858578534866ea45e303 |
| benchmarks/step12_runs/20261217_083629/probe3hybrid25/passage.json | 622 | 5 items, model,messages,temperature,max_tokens,stream | 637518f554dcac64c549cc6e1ef7f74ba9c82c31980361f6f79f5526ee246007 |
| benchmarks/step12_runs/20261217_083629/probe3hybrid25/passage.sse | 3826 | 26 events, DONE True | 90e287878b777097adf40e11c15719d2d543c1b528d769ecbc6d776cbe01aa09 |
| benchmarks/step12_runs/20261217_083629/probe3hybrid25/probe.json | 1399 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | 0bb96da105e28c8f594f3ad9812e0dabad5483997965855155ee21130ddbf784 |
| benchmarks/step12_runs/20261217_083629/probe3hybrid25/server.log | 949 | 5 lines | a09428c100260cdaaf30189976e3ec8f60c310c50937b1e4e4e2d6fefe8de047 |
| benchmarks/step12_runs/20261217_083629/probe3hybrid25/trace.bin | 14585952 | binary | 1a9f29059785591c05b6bd05c458fe76e1b0fd10dde6718e44057ba92a12d999 |
| benchmarks/step12_runs/20261217_083712/full/args.json | 628 | 35 items, list | 29f7cd267021f0c39368f80e168f7b1dbb0050b6d9b57f5bcb130c0177df93f3 |
| benchmarks/step12_runs/20261217_083712/full/gpu.csv | 264 | 7 lines | d905351ef8b3bef9fe0871ffbe62d874ed0948271170b373f886183ff283b8e5 |
| benchmarks/step12_runs/20261217_083712/full/passage.json | 609 | 5 items, model,messages,temperature,max_tokens,stream | 5dcda29f83df789d226bca95eb329c02b00abbe07513bae98f6d90641605641a |
| benchmarks/step12_runs/20261217_083712/full/passage.sse | 3829 | 26 events, DONE True | 52509ad4a365e4b89c11d30dbd0a2f323e6c09ec8d2145ffc0ecf6e76558e4ad |
| benchmarks/step12_runs/20261217_083712/full/probe.json | 1391 | 21 items, length,prompt,prompt_s,h2d,d2h,hits,lookups,direct,staging_ms,attention_ms | c520413f9ded7a3dcea8c21eb0a61f5ec8162865497df6fdb778d203ff1ed3e2 |
| benchmarks/step12_runs/20261217_083712/full/server.log | 947 | 5 lines | 9fb141644dc1ddc7fb5081667bc240687796c2d73b4e0b82f1083535c5997e98 |
| benchmarks/step12_runs/20261217_083712/full/trace.bin | 14585952 | binary | 184013b4510380b9435becee82196873e08ad4144c44100854041282aa00463c |
| benchmarks/step12_runs/cpu_exact.log | 28 | 1 lines | de9547709f49f78fed423ba2003b16e26589739852d4be76be7f18b6a6d66499 |
| benchmarks/step12_runs/cpu_hybrid.log | 28 | 1 lines | de9547709f49f78fed423ba2003b16e26589739852d4be76be7f18b6a6d66499 |
| benchmarks/step12_runs/performance.csv | 44784 | 43 lines | 2cbc9f86d8cd416f01bd486ac4c078209b5be852ed9d0c5f7145de9b9245fc33 |
| benchmarks/step12_runs/probes.json | 2091 | 20 items, list | 4105c993516308867895d9891c1853f82bbd1a891eccb8b291a28f80e3f8a18d |
| benchmarks/step12_runs/quality.csv | 3589 | 37 lines | 373ca1a207aa8afacef8a02f2484662946bb7dc315f7ce35456de9cc4b7cf4a2 |
| benchmarks/step12_sparse_kv_architecture_audit.md | 2985 | 13 lines | f66ed57528f2434758d843c632d10ebbf1c2eaa92e96bb3cb746b619f6a08210 |
| benchmarks/step12_sparse_kv_report.md | 8133 | 63 lines | 08277253b4f55b9ac870c10059de3547a400ff0db1bbd864b11027304935cf03 |
| benchmarks/step12_summary.py | 4133 | 69 lines | d1188fccd7065ba6d9a70e902115bf21c7bdd2ae624c53ba3443051aee8b2163 |
| benchmarks/step12_sweep.py | 851 | 18 lines | f252da9b064e65fe6fce0cc24dc49f0bc39fb085626e19ebad5a5a238c845ba2 |
| benchmarks/step8_metrics.txt | 5925 | 87 lines | 4e85f78315164453135b29f692fbc2feae94e3a178f1e1e7c0da3c6d7f004aa6 |
| benchmarks/step9_capacity.py | 1371 | 27 lines | 2f53cb9eb028edf7905b5c574486c34ef66e28c7a5695e455cfde152a2926551 |
| benchmarks/step9_capacity.txt | 648 | 6 lines | 09f8f60bec4e8140cd75725000f0ab4743da48ceb310f0dae9b60c2ef3499e1d |
| benchmarks/step9_compare.py | 3760 | 66 lines | 2f125160916d9d8bed985d02c15233af0be1e7a233f82959dbc8566dd4fbe981 |
| benchmarks/step9_gpu_resident_kv_report.md | 9499 | 78 lines | 23b1ce71054b3839d4b495ba6302186922871981c8a877317735c202492c5071 |
| benchmarks/step9_metrics.txt | 6306 | 87 lines | c424df4bb3983fa2f5d366b9490a51c64bbfe193306e97917177d69cbd65c689 |
| benchmarks/step9_pressure.txt | 5617 | 81 lines | b3dd9dc4f49392c2c9eb1d051d5a9053a5c6deb176423d771721e82fd010744a |
| benchmarks/step9_runs/20261217_024416/cpu8/args.json | 273 | 17 items, list | 2a79d8fcfbb558e034184260db656d40e77cb307098be32063e625c8ea19a46d |
| benchmarks/step9_runs/20261217_024416/cpu8/gpu.csv | 15951 | 409 lines | b4f26880fd693c1b443e5e35d1709bca4ee2792cbb178bfdfee3aff9a814b7a9 |
| benchmarks/step9_runs/20261217_024416/cpu8/reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/step9_runs/20261217_024416/cpu8/reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/cpu8/reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/step9_runs/20261217_024416/cpu8/reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/cpu8/reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/step9_runs/20261217_024416/cpu8/reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/cpu8/reset5.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/step9_runs/20261217_024416/cpu8/reset5.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/cpu8/run1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/cpu8/run1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/cpu8/run2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/cpu8/run2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/cpu8/run3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/cpu8/run3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/cpu8/run4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/cpu8/run4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/cpu8/run5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/cpu8/run5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/cpu8/server.log | 1376 | 11 lines | 10feeca7802352f1240caf4ada56c35df7e038c6dbec648e2b1b43e0d1e0c657 |
| benchmarks/step9_runs/20261217_024416/cpu8/summary.json | 395 | 17 items, decode_tok_s,ttft_s,prompt_tps,h2d,d2h,attention_ms_per_layer,staging_ms,hits,lookups,reads | 3841933fd79fb2b1e2fd25c0d1374142fba72a6c4b5656c4aaa3ebc86960dd70 |
| benchmarks/step9_runs/20261217_024416/cpu8/warm.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/step9_runs/20261217_024416/cpu8/warm.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/step9_runs/20261217_024416/flash_cpu/args.json | 368 | 20 items, list | 6a71b3e82f69ed715d6d014f2e84698666504ae5363b9e2ce282836629912c7f |
| benchmarks/step9_runs/20261217_024416/flash_cpu/gpu.csv | 5495 | 131 lines | a8391f74f9638872f2c5edb0c2d787b2d312272b8b24bcebc3f04e6081a72989 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset5.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/step9_runs/20261217_024416/flash_cpu/reset5.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/flash_cpu/run5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/server.log | 1679 | 11 lines | 69546bc0101522a46c8b1ef1218f35596b4aaa25ab5d97b83a9d68141e4692e3 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/summary.json | 407 | 17 items, decode_tok_s,ttft_s,prompt_tps,h2d,d2h,attention_ms_per_layer,staging_ms,hits,lookups,reads | 34f408ff18cffdb8bfad5c2cc687c62dde5db2a3e2b7947f22cb26be471756bd |
| benchmarks/step9_runs/20261217_024416/flash_cpu/warm.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/step9_runs/20261217_024416/flash_cpu/warm.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/step9_runs/20261217_024416/hybrid/args.json | 274 | 17 items, list | c3fc284d07085d415441f04cad99ee06001da42906b53745144117b3d24aa34a |
| benchmarks/step9_runs/20261217_024416/hybrid/gpu.csv | 4025 | 96 lines | 301ddbb25c76f1fbb9572b629ac8eb20c587fdebd9a050c700906091fd9e38de |
| benchmarks/step9_runs/20261217_024416/hybrid/reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/step9_runs/20261217_024416/hybrid/reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/hybrid/reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/step9_runs/20261217_024416/hybrid/reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/hybrid/reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/step9_runs/20261217_024416/hybrid/reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/hybrid/reset5.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/step9_runs/20261217_024416/hybrid/reset5.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/hybrid/run1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/hybrid/run1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/hybrid/run2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/hybrid/run2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/hybrid/run3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/hybrid/run3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/hybrid/run4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/hybrid/run4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/hybrid/run5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/hybrid/run5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/hybrid/server.log | 1678 | 11 lines | c36dc17243523697a337a61e6669529d37217f12e88fd4833f3383dfe2bd0074 |
| benchmarks/step9_runs/20261217_024416/hybrid/summary.json | 407 | 17 items, decode_tok_s,ttft_s,prompt_tps,h2d,d2h,attention_ms_per_layer,staging_ms,hits,lookups,reads | 80a568228e4bcf8439909c650ddf8b87177598de8510ad39a0280c13f2514ad2 |
| benchmarks/step9_runs/20261217_024416/hybrid/warm.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/step9_runs/20261217_024416/hybrid/warm.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/step9_runs/20261217_024416/metrics.json | 17586 | 20 items, list | 686294aead9409a4fb8e24e785c482d8e96dad186877123d3d48b657b820d0a7 |
| benchmarks/step9_runs/20261217_024416/resident/args.json | 368 | 20 items, list | d0e8bf312a029b71fd4f11cb123bb4f49699311cf7498f40b3472d5486de9d89 |
| benchmarks/step9_runs/20261217_024416/resident/gpu.csv | 4570 | 109 lines | d73774183fc337853ec83bb33ffeb2f9b4bd43c320af30f1105ec00576843997 |
| benchmarks/step9_runs/20261217_024416/resident/reset2.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | b9d9ee207d7eecf41f5bb61aa9f9ae7cd9a644e4a9a6a582825bea2b4ac580f8 |
| benchmarks/step9_runs/20261217_024416/resident/reset2.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/resident/reset3.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | da4db378f033f904d277cd99732758e669f705f69a94c5f9b30c0db38e3f5d26 |
| benchmarks/step9_runs/20261217_024416/resident/reset3.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/resident/reset4.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | 69bdd57878088b014c7cedf0eeefb7dc2dff948b2587cbd3be8621a810aed38c |
| benchmarks/step9_runs/20261217_024416/resident/reset4.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/resident/reset5.request.json | 213 | 5 items, model,messages,max_tokens,temperature,stream | f201c72e32415dc7408a9ed871a3db66f7ec8d79e765b0b7f6b27603aaea1fff |
| benchmarks/step9_runs/20261217_024416/resident/reset5.sse | 303 | 3 events, DONE True | 3242883733d9d540e76f56a29df2307d8c37305c1ccf9e48b071f748029fbf35 |
| benchmarks/step9_runs/20261217_024416/resident/run1.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/resident/run1.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/resident/run2.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/resident/run2.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/resident/run3.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/resident/run3.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/resident/run4.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/resident/run4.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/resident/run5.request.json | 401 | 5 items, model,messages,max_tokens,temperature,stream | a2b2a707e1ef3ac8ba01fd1e77674143ff01539db0901336749659f080e85c6d |
| benchmarks/step9_runs/20261217_024416/resident/run5.sse | 9913 | 66 events, DONE True | 6eef476267cb82431a7ce385284a90879541edaeaa14c69cec51f74213203885 |
| benchmarks/step9_runs/20261217_024416/resident/server.log | 1794 | 11 lines | 266b40ed868f7d7a3ac29316b5f44d01b0b5a2caafe3b457131cd37f8c6bf506 |
| benchmarks/step9_runs/20261217_024416/resident/summary.json | 421 | 17 items, decode_tok_s,ttft_s,prompt_tps,h2d,d2h,attention_ms_per_layer,staging_ms,hits,lookups,reads | 8506ad994d911d02e2bc1852c871d3889f7246a8a5b8d77a65bb2274825edd74 |
| benchmarks/step9_runs/20261217_024416/resident/warm.request.json | 417 | 5 items, model,messages,max_tokens,temperature,stream | b105c3051f107f2b154c2a30c9c06c12f611b4a1259dcbd6712d3fb3dffc8668 |
| benchmarks/step9_runs/20261217_024416/resident/warm.sse | 2605 | 18 events, DONE True | 8c3788e39ef9d31c5ce41d89965f27ecae11cb44e6405c53a45b27ebb8b12b6d |
| benchmarks/step9_runs/20261217_024416/runs.csv | 2489 | 21 lines | ff28331727f5be1fb810558b6f36d1b7b3744a35cbbc354b62d42ff80ea497d4 |
| benchmarks/validate_cuda.py | 2161 | 51 lines | 034b7a0c4eff5584ab6eff83f3bf151be69576115ccb37d9be2e20e045ad7f5c |
| benchmarks/verification/.gitignore | 10 | 1 lines | c023df87a256cbcce0224d8b129fe5109acc036b6dc1dfebee2043f5aab32341 |
| benchmarks/verification/20261217_092901/config.json | 834 | 3 items, pid,args,exe_sha256 | 83f070d74a6c45e2d15be0016cb2f25cb8acfab4bf66d7a8968da5c8b5dfca61 |
| benchmarks/verification/20261217_092901/gpu.csv | 200584 | 3657 lines | 337aeb7c8d7a6e252de2d9ccbad338a1c31a84e875c1f89ad2454fb5f2427ede |
| benchmarks/verification/20261217_092901/memory.csv | 3558 | 23 lines | 15c3b8dda3e39b6c7562849ceae77d3217a9052d5769c20437c8eeffbc509fe4 |
| benchmarks/verification/20261217_092901/process.csv | 24102 | 927 lines | 71ef924cfa75ba8bd8ffcd09d90871c1631a25b65f81472b362696258aefede0 |
| benchmarks/verification/20261217_092901/rows.json | 18069 | 22 items, list | 1dbcfb480f571de3ec27966965bc9610f85c03fd2d2b6028d77a3290f2e3341d |
| benchmarks/verification/20261217_092901/server.log | 7609 | 67 lines | 689ce94d950e18ffff2060bb96cff9a85070999562b609f0f37260c2927ff5a3 |
| benchmarks/verification/README.md | 5915 | 35 lines | 4b4d1f2ec5ccc9b7f1fb5c7f44a33a5e82654d1b91569878274d406f937efee4 |
| benchmarks/verification/pair.json | 15406 | 2 items, before,after | f68124cffb4a08432aae054e72a170c54bf14a52f10d95ebc9b7315b31d64b8e |
| benchmarks/verification/routes.json | 4025 | 14 items, qwen3_GGUF_cpu,qwen3_GGUF_gpu,gemma2_probe,gemma3_probe,qwen3moe_probe,mixtral_probe,llama_probe,gpt-oss_probe,Qwen3,Qwen3MoE | b710decc82f49e15b6957ee640cf35217ebc5eb8ba3e0b5ee604b0ace976ccd8 |
| benchmarks/verify_long.py | 3726 | 67 lines | c79bc6f14886d80218c69a05e8e1abd327971d5007b45765be9d2bb0eb93f75f |
| benchmarks/verify_memory.py | 1979 | 37 lines | 244882bd8f56fedc704c8793928bc9b34c450e1daa27406bd01d831f45257430 |
| benchmarks/verify_pair.py | 2404 | 40 lines | 629a1c854f3fb8ece7c9158bad741541351cabe8b595da2b3ed65657f0c26dbe |
| benchmarks/verify_routes.py | 1468 | 30 lines | ff82f47618bbe273b8fb7249ae19117c9c2b5242d4c6fa3809d7df33dd95ab6f |
| benchmarks/weight_stream.py | 4793 | 106 lines | 74cb8413e491211d1ee360c1463259a0cd19efce2bb36c37dd0506e573e759ed |
| build_engine.ps1 | 651 | 22 lines | aeeef2406d119b8b5e99d509ff6a3d30a24dc8446865a91c5087f9f12de644d5 |
| core/architecture/architecture_descriptor.hpp | 1418 | 40 lines | 51b8c59ea965ff800a9b5a4b5bb3db37a44af653b79bc9533c4b82ae344b358a |
| core/architecture/architecture_detector.cpp | 4573 | 90 lines | 9dec7fecf348287d56156a576f4ea0c98ef1a0e5efb6f71a51f67c5fd738d59d |
| core/architecture/architecture_detector.hpp | 502 | 20 lines | d82e0a17a86f79d5594eaeb2d237312070b3820d114c82eef745bb3305492b1b |
| core/architecture/architecture_extension.hpp | 755 | 20 lines | 5e191c9d0e39fbcddceb4c1dc1de0fd4ff7a070f164c22634e83b87fe7735263 |
| core/architecture/architecture_registry.cpp | 25536 | 417 lines | f244e10acee44edf44cedc46f63212ddfa3fe72fa9df6891289dd6763f6e0cb2 |
| core/architecture/architecture_registry.hpp | 1703 | 46 lines | bce4e759328936193187553ffad7729d72811dd91e71df2e01b6a87b48c5de34 |
| core/architecture/architecture_types.hpp | 2877 | 126 lines | 31bd3479ec054fd4a04dc8c11e38219d707a470868382434a3f405a3f84c1ee1 |
| core/architecture/architecture_validator.cpp | 14020 | 245 lines | 78b5661c74661b63feefbe2196617d9ffeebee86ca9b3a24924f6654ebe4e57a |
| core/architecture/architecture_validator.hpp | 567 | 18 lines | c5fca77dbaae0f0c088c3b18ea2177a7c287d0d63c485b89aa6f1b4c866405cc |
| core/architecture/model_compatibility.cpp | 10616 | 191 lines | dfb20b580f9859bc7882b6818aa4c7fe313617f6cab8de0342150c81240ec3dd |
| core/architecture/model_compatibility.hpp | 1407 | 41 lines | 9345cfb63ebadf2d463844052b06d81aba78cc9a771d19e3116ccaa87ab0438b |
| core/architecture/operator_registry.cpp | 5336 | 65 lines | e6457c77db04e81c47d026402df6631b4ed72eeed2b31ef0c26425b56f6b7b0f |
| core/architecture/operator_registry.hpp | 759 | 29 lines | 5cbfdc3fe4d4037e11d0d85d87c3f579bdd10e8600306788f06402f33798e462 |
| core/extra_quant.hpp | 2482 | 77 lines | 1697b54d12f3440ede31eef23f8598dfc7f107ea7d5ce872809b4276b6d75c07 |
| core/kv_cache/kv_allocator.hpp | 1332 | 61 lines | 8dc49a6a55e108ec9bf5d71c2b7825be35bc2bd23504a43adaa1c16bc1293d7d |
| core/kv_cache/kv_block_manager.cpp | 5541 | 168 lines | 4ba28d4daac0e8cb54494d5e2592223fb38b9366e32af4f2c45848b4a0f70d59 |
| core/kv_cache/kv_block_manager.hpp | 3088 | 94 lines | fa24fdd6ef4c593d19a6bc826c863cabfbbf6348a6fe361f56580d01c5f8db90 |
| core/kv_cache/kv_cache_storage.hpp | 4313 | 110 lines | c29332886efadddab6d546d72ecbcc874bbf20af309d55ab309b6c86a7669c75 |
| core/kv_cache/kv_index.hpp | 1994 | 74 lines | 78686d9cb331758e653e5cfd3cf7fa911370c37c96a10cd15928bd3d41b77f50 |
| core/memory/memory_tier_manager.cpp | 3969 | 120 lines | f08d48d8781a8d2c09318b63e61ceae59d0551b08be42da1d948a0f4895d9cb0 |
| core/memory/memory_tier_manager.hpp | 1971 | 69 lines | 1bd3bcfe3b413a6f57766fd8406fba0bc6a281ee01e98201c686f264e72aefee |
| core/moe/adapters/mixtral_router.cpp | 1428 | 40 lines | 2c19173a700c66ae36a0f6fac97f68998682ac94aa990ed7f4202ce50b1b511d |
| core/moe/adapters/mixtral_router.hpp | 449 | 20 lines | c562dbb91add521a2880cf2bf5e667a0901a9853d73c00480e79ff6149a99aa7 |
| core/moe/adapters/qwen3_moe_router.cpp | 1343 | 39 lines | 08869da3af71f17d3639a1ac470740911c9c45cdc1085dfa613ef33f27e76832 |
| core/moe/adapters/qwen3_moe_router.hpp | 450 | 20 lines | bb3d737cc4710f78a2a96ce06bb2a41784cb55736eae2799881b2c773eb18bb9 |
| core/moe/moe_aggregate.hpp | 975 | 23 lines | 4e9c7ff92093937bf8b0a8c7a117135c4d3903eb95cc072b6204600a6908d564 |
| core/moe/moe_config.cpp | 3603 | 99 lines | cf02c799fd6ac52f75467f95aaf2432d0c6b8c76dc2f0b4408b3efc767c5a38a |
| core/moe/moe_config.hpp | 378 | 13 lines | b3d5ccafbe872d0a51886d42658cd549f847832f510420134b7c6473a6a03340 |
| core/moe/moe_dispatch_plan.hpp | 626 | 23 lines | 7dc75735af84c369b7184196e94b3525e51e2c6fcb68708ac740cac5c372477c |
| core/moe/moe_dispatcher.cpp | 11150 | 258 lines | 348cb3dd2c7203511fddfc8374e7f5846a371df000e8d256210a683288a50f02 |
| core/moe/moe_dispatcher.hpp | 666 | 24 lines | 6aaaf1bb15de3fea2e0ff4d016c3da879427f88d932b277409ed15333aafd038 |
| core/moe/moe_executor_cpu.cpp | 2966 | 64 lines | a1cad4ad190736f82307373b094989ed2d86e5c3604d0bdc9e2dba867dcae93f |
| core/moe/moe_executor_cpu.hpp | 887 | 25 lines | d8b43adeee60c56e4c44cbacdde95f7b4d543dddd356d167aa81e9f686855b2c |
| core/moe/moe_router.cpp | 5641 | 141 lines | 8093bd704bb1dc6451b4e8255d4f9c3cbbaaecdedd316558307ee07459cd7f65 |
| core/moe/moe_router.hpp | 1143 | 38 lines | 6e0a47e44158e1bbfd94e5f6ac7cc095cff11ecfeafae42521ef7c6bc63e925f |
| core/moe/moe_routing_result.hpp | 40 | 4 lines | 3e209e9d2ca5de92138a52656df7960687d2e7d6e89119731650c054a7b32629 |
| core/moe/moe_streamed_experts.cpp | 4698 | 85 lines | 7b36b3259c2001964b5d66be1176b8dceaa13b914d4e9ff28c01e3046425cbec |
| core/moe/moe_streamed_experts.hpp | 994 | 23 lines | f3e61abc46a13dd0b4270475da6106394e231298e51d67f6a820c86665a2953b |
| core/moe/moe_types.hpp | 2213 | 84 lines | e985b85e9e42e86f02e3897933a30452d17aecf853067d436fe143976583354f |
| core/moe/routing/routing_normalizer.cpp | 3810 | 108 lines | bc84aa6fae21d5d208e63e5aeb3c07d71e6fbc0ba4b2413245a6f3492caed87e |
| core/moe/routing/routing_normalizer.hpp | 47 | 4 lines | b380b8f1cbf5b48ea6dcd7469e85cfc2ff1b207fb110fd41363d272160dddbc8 |
| core/moe/routing/routing_strategy.hpp | 650 | 25 lines | 0967e9f9aba063fae5741b3ebebe2f2d6b65db20a6611347bdc75cc7ffd58c61 |
| core/moe/routing/topk_selector.cpp | 2020 | 57 lines | fb32e2c9cb5c97a3665b1991f46a4b7a4a0d4d2505e29d45706509ac4b6543f2 |
| core/moe/routing/topk_selector.hpp | 536 | 20 lines | 9ede114c6fead8fa9446f90f0ec463bfed04f71da427b7f0c0950f0e5e3d4538 |
| core/native/branches.hpp | 9630 | 213 lines | e64cb8dcf8430f5a780109b4866c8a8ce5fdaaab237371d1ae32b5cf346579c4 |
| core/native/cli.hpp | 9461 | 209 lines | 9f880aec4e03f3f0a49f83baa1cac8184bb10d2e6316e0c9f4aee71abca7ef4a |
| core/native/decoder.hpp | 11995 | 243 lines | c790bfd176602565f031091d1ad4e1665701dc1f5d8b3bf8549c2ab2bffcbbda |
| core/native/hybrid.hpp | 11219 | 275 lines | 97a0367153ab830196dd68cd895050183e3f63d40d195555e89c4498b0cf2b1f |
| core/native/multi_token.hpp | 3738 | 90 lines | 36199eacf9b03ba6a75480551a3ef547a5fa72142b757f80f35d88f30eb676cc |
| core/native/packed_dot.hpp | 1952 | 45 lines | 8af82b3754fe8cc0eb922be62b6b1ca27f51d07bb0aa5d9ba09aeb3ef4206197 |
| core/native/tensors.hpp | 7710 | 168 lines | 42a4c3d51f4524d52e3edee799db0654b50fbe92e390863f6920caea1d6e6652 |
| core/native/vision.hpp | 5816 | 123 lines | e9782a633b00a88b3162134dff87df97cf280c24452cb990f4407bf87f54cad2 |
| core/weights/gguf.hpp | 38161 | 936 lines | 60f73f933d59d75d4099b01a9f645a48a52dcae426066c1e663c1434ede528e8 |
| core/weights/projection_cache.hpp | 2674 | 71 lines | 7acbf6bad09d16b902dda3c6c1f894bceeb954c8cf7c94d7fb9f0831d786f4d7 |
| core/weights/weight_stream.hpp | 3803 | 108 lines | f2407ccfda2e7c09b8691c4ed26b6385b66f6e533324d0d0190d3acb42c443dc |
| docs/architecture_registry/ARCHITECTURE_EXTENSION_GUIDE.md | 2008 | 18 lines | 0a4e8a94915a205e491ee6d9f0bd211751a29d49e5ce67963f0efeabe7907c13 |
| docs/architecture_registry/ARCHITECTURE_REGISTRY.md | 1627 | 20 lines | ba563e1ba17bd1ba31003899f1a08e94092032a27fe10a482c1d477add3ea647 |
| docs/architecture_registry/COMPATIBILITY_SYSTEM.md | 548 | 3 lines | 6025413daf87bef1bbbdb63924182ee84f07522f463ea9610ed3adf451ab9148 |
| docs/architecture_registry/HYBRID_EXPERTS.md | 4345 | 34 lines | b08331657d01310a943670b4a6062e28fe9a16771f04975119ad12152001d7fe |
| docs/architecture_registry/MODEL_SUPPORT_REPORT.md | 3663 | 56 lines | 895e721aafd63ae3db244f17dbdfd9aa159f9e00cfc7fe35c4d7ca075dd8c13c |
| docs/architecture_registry/NATIVE_CPU_PREVIEW.md | 4951 | 59 lines | bdb1adc2b9514cbf04e068449e9ea4113a86c129f6d2bab20e2b0df2d0df62bb |
| docs/architecture_registry/NATIVE_ONLY_AUDIT.md | 5860 | 66 lines | 93e672ad7e66fec3c388319cb222199e49c63b6c7320355fb3a740134b52a6d5 |
| docs/architecture_registry/PHASE13_AUDIT.md | 10737 | 74 lines | eea985a2e3733b4a86eb795ea3cf248b050937fea74f058387db240605fe7fd9 |
| docs/architecture_registry/PHASE14_MOE_AUDIT.md | 15021 | 89 lines | ae9b0a322aef137dadfd12732f6c202166f3a211ea6b51a4d37e2368e2e318b3 |
| docs/architecture_registry/PHASE14_MOE_DESIGN.md | 28155 | 214 lines | 0c5a82dfc223990af63cc86ace151b08ed3544ca993695703cd978ae19a038ce |
| docs/architecture_registry/PHASE14_MOE_PLAN.md | 8057 | 72 lines | b64f8c2e50d39d40fbab529978e945b2773dd5b80ccae581e93a2067693c9928 |
| docs/architecture_registry/PHASE14_MOE_STEP2_ROUTER.md | 10094 | 123 lines | 487eece7d787a043384ec90614ae90ea73cf4f5028bfbef06adba6cb7507a7fb |
| docs/architecture_registry/PHASE14_MOE_STEP3_DISPATCHER.md | 6541 | 98 lines | 95a4d282381c034817031e19d5a0564bb919027d8f914f215d7c6e7926b534a2 |
| docs/architecture_registry/PHASE14_MOE_STEP4_EXECUTOR.md | 1894 | 11 lines | d1ed848fed748c5d2b2a4089b66b89d1c412b6c9addf17e611fa3a6a85aeea23 |
| docs/architecture_registry/PHASE14_MOE_TEST_PLAN.md | 12296 | 123 lines | f5116486f6b003a1e039f3e7ccf939a146a04d2a5ef4931825ccbe1a33f41466 |
| docs/architecture_registry/TESTING_GUIDE.md | 1939 | 36 lines | bd2295d73954ba5729823354cd2fede14690ad09d52025036301c88af40ebf13 |
| docs/architecture_registry/WEIGHT_STREAMING.md | 4205 | 26 lines | dcc7d1f46deeeed1d535d76c2c4dccbf44b00dbfaa10d74fdd8b612353e0be65 |
| docs/architecture_registry/compatibility.json | 34016 | 3 items, schema_version,source,architectures | a2b8734ba417636da62b46eea874749c423d3fdfb4028809822fc3f85e889e0a |
| docs/architecture_registry/generate_phase14_images.py | 9667 | 162 lines | a05e5577b4d88d2b858570be2420be385f9486034d283067b5cb3ded74f1916a |
| docs/architecture_registry/images/phase14_architecture_routing.svg | 4033 | 34 lines | 471fdb2171baa50ef9a6d48dc72ea9f6a455b6cf49e87e549e69ef9fe4396843 |
| docs/architecture_registry/images/phase14_decode_baseline.svg | 3052 | 33 lines | 82becc702b7622d28bf59091511074c63674bded981c944d8cdb456a2659e06a |
| docs/architecture_registry/images/phase14_prefill_baseline.svg | 4619 | 53 lines | 334da27be0ce2e5405ec188477876e99cd29a02da750029f0cd9b18875c104cf |
| docs/architecture_registry/images/phase14_sparse_quality_tradeoff.svg | 3025 | 31 lines | a2a211909951d3db37acfc08d1a70d3f238ae1c4c0619c367d89c6d66ce4e79c |
| storage/bhrama_flash_kv/async_io.cpp | 11373 | 314 lines | ba4c67007e484cbdeb7a3e1e7dbd828b1631214715f5dc734e25817250929650 |
| storage/bhrama_flash_kv/async_io.hpp | 4096 | 139 lines | 3d157c8de7ce475b7f4a2925c4a1a3700d1e251e3bdd0e1a2870b6c463e1e00e |
| storage/bhrama_flash_kv/eviction_manager.cpp | 5261 | 153 lines | f52925be3a6144c8d769bdbc785e949f20dbbfd0dce2fb04c1c23f2dc3ffdb2b |
| storage/bhrama_flash_kv/eviction_manager.hpp | 1368 | 49 lines | 5fcaee6edea3c350f6fff026b41344b2b4b845ec99554199cc695efb124d6a37 |
| storage/bhrama_flash_kv/flash_kv.cpp | 32659 | 737 lines | a677642d2380ff2c29220bf63b6a6243577cd1ec3046f940a9ade32c8e0d77a6 |
| storage/bhrama_flash_kv/flash_kv.hpp | 4118 | 113 lines | fd8aec0c3a35fa9bf57d5b4e165db7c0c54a674336bc289f8c94754690b3636b |
| storage/bhrama_flash_kv/flash_kv_format.hpp | 1711 | 61 lines | 8b8b98cc30f369bbc8510db6f56575e140c0b3fb94cc1c7be5c9d9ba497ef728 |
| storage/bhrama_flash_kv/prefetch_engine.cpp | 16575 | 431 lines | 55b02fbbf6d2118664d36cc9a8dac1cd6f1f82763b6f7d90c9e802d74f55a7fd |
| storage/bhrama_flash_kv/prefetch_engine.hpp | 4670 | 138 lines | 85a5f45d9c14278411a2e3a674f2cbed3854f789e37c37e97d8cc3969c39d184 |
| storage/bhrama_flash_kv/selection.hpp | 1844 | 51 lines | cb72df3ad93f813bd2b53f512f5f349fc634d7a0b6f10bfaa5d493bc9f208e7f |
| storage/bhrama_flash_kv/ssd_backend.cpp | 7691 | 221 lines | 3b7e496db5786c0aea5f9161f9fbb25c3ae43e0f8e17f68babe5a5bbf5af22bb |
| storage/bhrama_flash_kv/ssd_backend.hpp | 1748 | 57 lines | c51f3024decdf83de9fea16bc6d77941c606f02522f37ccd1b9cd61742e6f1fb |
| test_bhrama_engine.py | 8132 | 225 lines | bdf527ce064a2f5e6fe3b4b33d5d9bece629d92016145f54b70ef25e9a02e32f |
| tests/compat_http.py | 2220 | 59 lines | 0775a07b1255166b6ebf496eb00f6a13015a64a82cab5491e75cc12dc692dedf |
| tests/compat_loader.py | 1260 | 33 lines | 0da8f8e17bae5d74e2bc722658b5ed05fe04b94db3a38e1eb009915cd6d0a139 |
| tests/compat_quant.py | 3374 | 81 lines | ec9852ae6d7e6011dc6e31fe502407246b43a9467b115fd3dd62c0f667d1dd6b |
| tests/native_hybrid.py | 4730 | 109 lines | 27be759d5a8bfc4f9da83c386318913bd2a0aac9dd1502e276c0ff226e31eca7 |
| tests/native_reference.py | 9510 | 208 lines | 1b6eca56142372cc0c0fd5ea03c3aaba2f22dc619175c8153027d862d4439e72 |
| tests/native_vision.py | 1494 | 36 lines | fc99f02ff554814a0a89b3d77c121a3a90450d12c630496a6ed34804b2520542 |
| tests/test_architecture_framework.cpp | 11813 | 216 lines | 72ede870fc8b141334d5c47fe46e229afd6681afbfb413044a3fa1799c53235f |
| tests/test_async_io.cpp | 5284 | 129 lines | 4aec04ed6d3f255105defb870d09a5132121e44a67ad22ef1c6ffd55be18e991 |
| tests/test_cuda_attention.cpp | 14706 | 310 lines | 56e2c865ddccacf7d9a712acebf3ccc36a4a6c81bde4c54aec3202e13527f718 |
| tests/test_cuda_execution.cpp | 6889 | 125 lines | 211eceb71e5dc2deceac9f93f3e86a7e5ba34cff6a126b15a70f7a4f134f05e2 |
| tests/test_cuda_kv_transfer.cpp | 6617 | 138 lines | e33ad7f46a98fc6d4e6c3138ebb2e9819e57bdd4861497d32473e767cbb8917a |
| tests/test_eviction_manager.cpp | 4288 | 115 lines | 3147246865b7a46d1bdd514a96f2b85978aaa99a4eae82d9bba5a1779e3d5c92 |
| tests/test_flash_kv_cache_storage.cpp | 3790 | 97 lines | 359a9e06e5e71b9a07603986fc67ab5e1367f5ae61bc7f4180191574d5453213 |
| tests/test_kv_block_manager.cpp | 2431 | 73 lines | 99c1912f721914964880764180a686d245fc78ef133adf7bebb7cae02223f5c1 |
| tests/test_kv_cache_storage.cpp | 3023 | 73 lines | e46c6f620b5fa49611d38a9fcde6dcb6bdaa24cf487df9622f7dff8495585595 |
| tests/test_memory_tier_manager.cpp | 1965 | 55 lines | 2719fbb08bc575d9b744e449779af413e6faf1abe7b9347953f11839feb4a922 |
| tests/test_moe_dispatcher.cpp | 11235 | 277 lines | f1751c5a5837c6ce91339af9a231d7cefe66661aaa04a8ed4c88ec268d422cd6 |
| tests/test_moe_expert_cpu.cpp | 3131 | 76 lines | cc887ccb8b4e8950ffafe78655f5476bf89778ab3efbd560e010f289e2f1df14 |
| tests/test_moe_router.cpp | 13940 | 317 lines | a77a4cefa768a81d60aec4be85e6dc2487f2931d28c69caf948d2c6d094764cc |
| tests/test_native_packed.cpp | 1147 | 32 lines | a55c555ee4d1f3e0a4804b9bf722d4537723003b41479e83ed2d146f25faeb51 |
| tests/test_prefetch_engine.cpp | 6962 | 178 lines | d1b1f0fb6e8cbc4a0d68fcad0b64d5be95283931006745dc513ab597ea60defe |
| tests/test_selection.cpp | 957 | 26 lines | fd8ede88f84ef320fdc828565d18384ff35cb0a72fd0735c1831fd519ed33165 |
| tests/test_ssd_backend.cpp | 7021 | 165 lines | 0a4d0c0ab31ed624aa6746cda21eaed1a8fb36c1131028702b94c4de7a2c688a |
| tests/test_weight_stream.cpp | 4167 | 93 lines | 9f172996dd3131a39c98d7b930c9acc170afa87ef808f31d4b6d1c7050e21096 |

