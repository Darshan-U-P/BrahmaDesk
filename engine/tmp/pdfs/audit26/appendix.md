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

