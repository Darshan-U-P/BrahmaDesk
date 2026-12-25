# BhramaEngine reliability audit

# 28  Reliability audit   /   1 of 7

Static findings, ordered by severity. Seven high, ten medium and two low. No critical defect was established. High denotes potential lifetime, availability, exposure or silent correctness impact. Medium covers conditional failure and reliability risks. Low identifies performance or validation gaps. No reproduction attempts were made.

## F01   High   /   Connection handlers can outlive the server

Source: BhramaEngine.cpp 2468-2522 / run_server, handle_client

Each accepted socket gets a detached thread borrowing engine, alias and a stack-local inference mutex. A failed accept ends the loop without a drain. A pending worker can still access destroyed synchronization or model state.

**Condition**  Inspect shutdown with an in-progress generation and pending connections. No failure was induced.

**Recommendation**  Use owned workers, signal stop, close or cancel sockets and join before destroying inference state or cleaning up WinSock.

## F02   High   /   Address parsing can widen the listening scope

Source: BhramaEngine.cpp 2483-2488 / run_server

The IPv4 sockaddr starts zeroed. The conversion result from inet_pton is ignored. A host value that fails numeric conversion can leave the wildcard address for bind, contrary to local-only intent.

**Condition**  Non-numeric or invalid host configuration on Windows. Default numeric loopback avoids this case.

**Recommendation**  Require successful conversion, reject invalid hosts and report the bound address. Keep loopback as the default.

# 28  Reliability audit   /   2 of 7

## F03   High   /   Request lifetime and memory lack bounds

Source: BhramaEngine.cpp 2347-2422, 2514 / handle_client and run_server

The receive loop accumulates raw data until framing completes. No header budget, body budget or read deadline is visible. Thread creation is unbounded. A stalled connection retains a thread and socket.

**Condition**  Review large legitimate prompts, interrupted body reads and many simultaneous clients. No stress test run.

**Recommendation**  Use bounded admission, strict length parsing with checked additions, timeouts, maximum JSON depth and a single close owner. Reject incomplete frames.

## F04   High   /   Derived weight cache can silently become stale

Source: BhramaEngine.cpp 916-966 / TransformerEngine::build_and_sync_caches

The BCA1 path key combines path, file length and context. The header checks dimensions. Two equal-length revisions with the same shapes can therefore share old FP32 norms, biases and rotary tables even if weights or RoPE settings differ.

**Condition**  An in-place model replacement with unchanged size and a reused SSD cache directory. This path is optional.

**Recommendation**  Bind cache entries to content identity, conversion version and all numerical parameters. Verify integrity and rebuild on mismatch.

## F05   High   /   Pool callbacks lack an exception-safe completion barrier

Source: BhramaEngine.cpp 672-724, 748-820 / PersistentThreadPool

parallel_for publishes a pointer to a borrowed callable and executes slice zero before waiting. If that call unwinds, other workers can still reference the callable. An uncaught worker exception can also terminate the process.

**Condition**  A throwing range operation under parallel dispatch. Allocation in a worker is one possible trigger. Normal non-throwing work does not show this failure.

**Recommendation**  Capture exceptions in every slice, unconditionally signal completion, join the generation before unwinding and rethrow on the caller.

# 28  Reliability audit   /   3 of 7

## F06   High   /   Closing a GGUF leaves stale tensor descriptors

Source: core/weights/gguf.hpp 695-721, 916-930 / GGUFFile::close, load and parse

close releases the backing mapping and clears base and size, but the tensor and metadata maps, alignment and conflict vector survive. Subsequent load checks existing tensor names for duplicates. Old descriptors can still hold addresses in the previous view.

**Condition**  Reusing one GGUFFile for two models, or looking up a tensor after close. A fresh owner per process avoids common exposure.

**Recommendation**  Clear parsed state and reset defaults on close. Parse into a fresh temporary and publish only on success. Test same-file reload, different-file reload and failed reload.

## F07   High   /   Mapping ownership can be copied implicitly

Source: core/weights/gguf.hpp 695-782 / GGUFFile

The class has a destructor and owns native handles and a raw mapped pointer. It does not declare deleted copying or define ownership-safe copy behavior. The compiler-generated copy can duplicate handle values and descriptor pointers without duplicating storage ownership.

**Condition**  Copy by value in a future integration. No existing hot-path copy was established.

**Recommendation**  Delete copy operations. Supply a correct move operation only if needed, and ensure tensor descriptors stay tied to the live owner. Add compile-time ownership checks.

## F08   Medium   /   Pool construction has a partial-start failure path

Source: BhramaEngine.cpp 599-636 / PersistentThreadPool constructor and resize

A loop appends joinable threads. If thread creation throws during construction, destruction of the partially filled thread vector may terminate before the pool destructor can join them.

**Condition**  Thread resource exhaustion during initialization. No injection performed.

**Recommendation**  Use RAII joining threads or guard partial initialization with stop, notification and join on failure.

# 28  Reliability audit   /   4 of 7

## F09   Medium   /   Block replacement has a crash window

Source: storage/bhrama_flash_kv/ssd_backend.cpp 72-134 / SSDStorageBackend::write_block

A temporary file is written first, but an existing destination is removed before rename. Between these operations there is no valid old name. A rename error can leave metadata and disk contents inconsistent.

**Condition**  Repeat write to an existing block followed by a file-system error. Fresh IDs avoid replacement.

**Recommendation**  Use platform-supported atomic replacement, retain the prior entry on failure, reconcile metadata on reopening and test interrupted writes.

## F10   Medium   /   Directory ownership is implicit

Source: storage/bhrama_flash_kv/ssd_backend.cpp 14-70 / initialize, block_path

Block filenames derive from block IDs. Startup scans existing records and removes leftover temporary files. The mutex belongs to one backend object and does not establish cross-process ownership.

**Condition**  Two engines share a cache directory, or one starts during another writer’s temporary-file phase.

**Recommendation**  Use per-instance subdirectories or exclusive directory ownership. Scope recovery to the correct model and session. The comparison script already uses temporary directories.

## F11   Medium   /   Slow output serializes unrelated generations

Source: BhramaEngine.cpp 2185, 2324-2336, 2420-2445 / generate and handle_client

The HTTP inference lock covers streaming sends. The engine KV lock is also held while the callback sends token data. Delayed socket progress extends both critical sections. This is a liveness risk, not a demonstrated lock cycle.

**Condition**  A slow receiver while another client requests generation.

**Recommendation**  Use bounded response queues, write deadlines and cancellation propagation. Keep model state single-owner even when isolating transport.

# 28  Reliability audit   /   5 of 7

## F12   Medium   /   A stream can signal both failure and completion

Source: BhramaEngine.cpp 2430-2443 / handle_client

The streaming path emits an error event on generation failure then continues into the final completion sequence. Consumers interpreting the terminal sequence alone may retain partial text as success.

**Condition**  An exception after the event-stream headers were sent.

**Recommendation**  Define disjoint terminal states, stop on error, and assert client behavior for generation failure, cancellation and successful EOS separately.

## F13   Medium   /   Metadata recursion has no clear depth budget

Source: core/weights/gguf.hpp 793-889 / GGUFFile::skip_or_read_value and parser

Length checks bound individual strings. Nested array metadata is parsed recursively and retained elements can grow multiple vectors. File-size validation alone does not bound call depth or decoded memory.

**Condition**  Deep or very large metadata arrays in an incompatible checkpoint. Static review only.

**Recommendation**  Reject unsupported nesting, bound counts against remaining bytes and establish a total decoded-metadata budget before allocation.

## F14   Medium   /   Global CUDA workspace limits isolation

Source: BhramaEngine_cuda.cu / alloc_scratch, alloc_activations, free_scratch; BhramaEngine.cpp / release_gpu

Scratch pointers and activation slots are shared at translation-unit scope. Reallocation or release affects other owners. Per-engine mutexes cannot protect multiple independent engines sharing these slots.

**Condition**  Embedding multiple active engine instances in one process. The normal single-model CLI reduces exposure.

**Recommendation**  Move the workspace, stream and profiling state into an instance-owned RAII context with explicit operation completion before release.

# 28  Reliability audit   /   6 of 7

## F15   Medium   /   Asynchronous queue depth is not a total memory limit

Source: storage/bhrama_flash_kv/async_io.cpp 36-57, 110-178 / enqueue, wait, complete_request

Admission counts queued items. Results live in a request map until consumed. The queued count alone cannot constrain in-flight buffers or completed results retained by a caller.

**Condition**  Long-lived clients that submit without consuming results. Managed prefetch has additional limits.

**Recommendation**  Track outstanding bytes across all states, require an explicit consume policy and add an abandoned-request test with high-water counters.

## F16   Medium   /   Prompt truncation retains the oldest prefix

Source: BhramaEngine.cpp 2200-2221 / TransformerEngine::generate

max_prompt caps the token count at context minus one and constructs history from the beginning. Long chats can lose the newest instruction. A nearly full prompt may allow only one generated token.

**Condition**  A conversation longer than the context window with a new question at the end.

**Recommendation**  Make limits explicit. Reserve output space and retain recent complete turns alongside the system message, or return a clear context error.

## F17   Medium   /   Preview output can accept unmatched draft semantics

Source: core/native/multi_token.hpp / MultiToken constructor, propose and verified_embedding

Auxiliary heads are identified by name and matrix shape. A model with no matching head switches to history lookup. Treating these results as learned prediction obscures the execution path. Sequential validation preserves greedy output but does not skip full forwards.

**Condition**  A request for depth four on the archived Llama checkpoint. Logs show prompt-lookup.

**Recommendation**  Expose the actual draft provider and verification cost in structured output. Require explicit head metadata for trained models and separate throughput reports.

# 28  Reliability audit   /   7 of 7

## F18   Low   /   Weight residency can thrash

Source: core/native/hybrid.hpp / Hybrid::prepare, predict and execute

Whole-matrix LRU admission can evict projections just before the next scan. Last-token guesses can add reads when routes change. The 256 MiB dense run recorded zero GPU weight hits. Dense execution generated no expert guesses.

**Condition**  Archived 32-token run and the separate generated expert stress fixture. Their traffic must be interpreted independently.

**Recommendation**  Compare fixed admission, frequency-aware residency and selective bypass under identical prompts. Disable speculation if marginal transfers outweigh saved waits.

## F19   Low   /   Numeric equivalence remains model-specific

Source: core/architecture/architecture_registry.cpp / Qwen3 descriptor; core/native/decoder.hpp / forward

The registry records a real Qwen3 disagreement. Preview greedy checks and small FP32 fixtures cannot establish tokenizer or quantized parity for that family. The exact cause is unresolved.

**Condition**  Recorded Qwen3 0.6B greedy mismatch. This is historical evidence, not a new reproduction.

**Recommendation**  Compare token IDs, positional transforms, layer outputs and logits against a pinned reference with per-format tolerances. Keep the validation gate closed.



## Limits of static inspection

No general leak-free, race-free or deadlock-free guarantee is warranted. In particular, allocator high-water behavior, event failures, concurrent device ownership and abandoned requests require instrumentation. Header validation, scoped block pins, cache resets, checksum checks and worker joins already mitigate some failures.


