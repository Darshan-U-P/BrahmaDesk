#pragma once
#include "multi_token.hpp"
namespace bhrama::native {
inline int run(int argc, char **argv) {
    try {
        S path, prompt, image, projector, ids, archive;
        bool trace = false, streaming = false, reference=false, explicit_vram=false, group_experts=false;
        StreamOptions opts;
        flash_kv::BhramaFlashKVConfig kvconfig;
        bool prefetch=true, bench=false, batch_prefill_attention=false, batch_prefill_output_projection=false;
        bool cuda_projections=false, parallel_router=false;
        int mtp = 1;
        bool bench_no_timing = false, bench_decode_only = false;
        bool parallel_decode=false, fast_logits=false;
        int count = 32, threads = 6;
        for (int i = 2; i < argc; ++i) {
            S arg = argv[i];
            if(arg=="--reference-prefill"){ reference=true;continue; }
            if(arg=="--group-prefill-experts"){ group_experts=true;continue; }
            if(arg=="--group-decode-experts"){ opts.group_decode=true;continue; }
            if(arg=="--mapped-decode-staging"){ opts.mapped_decode=true;continue; }
            if(arg=="--parallel-decode-router"){ parallel_decode=true;continue; }
            if(arg=="--fast-logit-check"){ fast_logits=true;continue; }
            if(arg=="--cuda-prefill-projections"){ cuda_projections=true;continue; }
            if(arg=="--parallel-prefill-router"){ parallel_router=true;continue; }
            if(arg=="--prompt-expert-residency"){ opts.prompt_residency=true;continue; }
            if(arg=="--shared-attention-softmax"){ kvconfig.shared_softmax=true;continue; }
            if(arg=="--expert-vram-mb")explicit_vram=true;
            if(arg=="--profile-weights"){ opts.profile=true; continue; }
            if(arg=="--kv-timeline"){kvconfig.lookahead.trace=true;continue;}
            if (arg == "--bench-no-stage-timing") { bench = true; bench_no_timing = true; continue; }
            if (arg == "--bench-decode-stage-timing") { bench = true; bench_decode_only = true; continue; }
            if (arg == "--bench-flash") {
                bench=true;
                continue;
            }
            if (arg == "--batch-prefill-attention") {
                batch_prefill_attention=true;
                continue;
            }
            if (arg == "--fused-moe-gate-up") {
                opts.fused_moe_gate_up=true;
                streaming=true;
                continue;
            }
            if (arg == "--batch-prefill-output-projection") {
                batch_prefill_output_projection=true;
                continue;
            }
            if (arg == "--stream-ffn" || arg == "--no-expert-prefetch") {
                streaming = true;
                if (arg == "--no-expert-prefetch")
                    opts.predict = false;
                continue;
            }
            if (arg == "--prompt-stdin") {
                std::getline(std::cin, prompt, '\0');
                continue;
            }
            if (arg == "--trace-logits") {
                trace = true;
                continue;
            }
            check(i + 1 < argc, "missing value for " + arg);
            S value = argv[++i];
            if (arg=="--kv-policy" || arg=="--kv-min" || arg=="--kv-max" || arg=="--kv-margin-ms" || arg=="--kv-frequency" || arg=="--kv-recent" || arg=="--kv-progression") {
                check(kvconfig.prediction.option(arg,value),"Invalid "+arg);
                continue;
            }
            if(arg=="--placement") {
                check(value=="fixed" || value=="auto" || value=="mapped","expected fixed|auto|mapped");
                opts.placement=value=="auto"?Placement::Auto:value=="mapped"?Placement::Mapped:Placement::Fixed;
                streaming=true;
                continue;
            }
            if(arg=="--weight-host-admission"){
                check(value=="always" || value=="adaptive","expected always|adaptive");
                opts.adaptive_host=value=="adaptive";
                continue;
            }
            if(arg=="--flash-weight"){
                opts.mode=weights::parse_mode(value);streaming=true;continue;
            }
            if(arg=="--weight-margin-ms"||arg=="--shared-host-mb"||arg=="--shared-vram-mb"){
                size_t end=0;
                double n=std::stod(value,&end);
                check(end==value.size()&&std::isfinite(n)&&n>=0&&n<=1048576,"invalid resource option");
                if(arg=="--weight-margin-ms")opts.margin=n;
                else {
                    check(std::floor(n)==n&&n>0,"expected positive MiB");
                    (arg=="--shared-host-mb"?opts.limit.host:opts.limit.device)=size_t(n)<<20;
                }
                continue;
            }
            if(arg=="--kv-archive"){check(!value.empty(),"empty KV archive path");archive=value;continue;}
            if (arg == "--kv-prefetch") {
                check(kvconfig.lookahead.parse(value),"expected --kv-prefetch on|off|lookahead|async|batch|pipeline|adaptive");
                prefetch=value!="off";
                continue;
            }
            if (arg == "--flash-kv-dir") {
                check(!value.empty(), "empty FlashKV directory");
                kvconfig.enabled = streaming = true;
                kvconfig.cache_directory = value;

                continue;
            }
            if(arg=="--kv-prefetch-max-inflight"){
                int n=std::stoi(value);
                check(n>=1 && n<=4096,"bad prefetch queue limit");
                kvconfig.prefetch_inflight=n;
                continue;
            }
            if(arg=="--kv-pinned-mb" || arg=="--kv-prefetch-vram-mb" || arg=="--kv-reserve-mb" ||
               arg=="--kv-prefetch-ram-mb" || arg=="--kv-block-size"){
                int n=std::stoi(value);
                check(n>0 && n<=16384,"bad pipeline limit");
                size_t bytes=size_t(n)<<20;
                if(arg=="--kv-pinned-mb")kvconfig.lookahead.pinned=bytes;
                else if(arg=="--kv-reserve-mb")kvconfig.lookahead.reserve=bytes;
                else if(arg=="--kv-prefetch-vram-mb")kvconfig.prefetch_vram=bytes;
                else if(arg=="--kv-prefetch-ram-mb")kvconfig.prefetch_ram=bytes;
                else {check(n<=256,"bad block size");kvconfig.block_size_tokens=n;}
                continue;
            }
            if (arg == "--kv-ram-mb" || arg == "--kv-vram-mb") {
                int n = std::stoi(value);
                check(n > 0 && n <= 16384, "bad KV budget");
                (arg == "--kv-ram-mb" ? kvconfig.ram_budget_bytes : kvconfig.vram_budget_bytes) = size_t(n)
                                                                                                  << 20;
                continue;
            }
            if (arg == "--weight-stream-mb" || arg == "--weight-cache-mb" || arg == "--expert-vram-mb") {
                streaming = true;
                size_t end = 0;
                int n = std::stoi(value, &end);
                check(end == value.size() && n >= 0 && n <= 16384, "invalid streaming budget");
                size_t bytes = size_t(n) << 20;
                if (arg == "--weight-stream-mb") {
                    check(n && n <= 2048, "invalid tile budget");
                    opts.staging = bytes;
                } else if (arg == "--weight-cache-mb")
                    opts.ram = bytes;
                else
                    opts.vram = bytes;
            } else if (arg == "-m")
                path = value;
            else if (arg == "--prompt" || arg == "-p")
                prompt = value;
            else if (arg == "--image")
                image = value;
            else if (arg == "--mmproj")
                projector = value;
            else if (arg == "--token-ids")
                ids = value;
            else if(arg=="--token-ids-file"){
                std::ifstream file(value);
                check(bool(file),"cannot read token ID file");
                std::getline(file,ids,'\0');
            }
            else if (arg == "-n")
                count = std::stoi(value);
            else if (arg == "--mtp")
                mtp = std::stoi(value);
            else if (arg == "-t")
                threads = std::stoi(value);
            else
                throw std::runtime_error("unknown option: " + arg);
        }
        check(!path.empty() && threads > 0 && threads <= 64 && count > 0 && count <= 4096,
              "expected -m MODEL -p PROMPT [-t 1..64] [-n 1..4096]");
        check(image.empty() == projector.empty(), "supply both --image and --mmproj");
        opts.measure=bench;
        check(!(bench_no_timing && bench_decode_only), "choose only one benchmark stage-timing mode");
        if(opts.placement==Placement::Mapped) {
            check(!opts.limit.host,"mapped placement requires an unconstrained host working set");
            opts.vram=kvconfig.vram_budget_bytes=0;
        }
        if(opts.placement==Placement::Auto) {
            opts.mode=WeightMode::Full;
            size_t free=0;
#ifdef BHRAMA_USE_CUDA
            if(!explicit_vram)opts.vram=2048ull<<20;
            if(opts.vram && !bhrama_cuda::init(&free,nullptr,nullptr,0))free=0;
#endif
            size_t reserve=(128ull<<20)+kvconfig.vram_budget_bytes+(prefetch?kvconfig.prefetch_vram:0);
            if(opts.limit.device)free=std::min(free,opts.limit.device);
            opts.vram=free>reserve?std::min(opts.vram,free-reserve):0;
            if(opts.vram<opts.staging/2)opts.vram=0;
            if(!opts.vram)kvconfig.vram_budget_bytes=kvconfig.prefetch_vram=0;
            std::cerr<<"plan available_device="<<free<<" reserved_headroom="<<reserve
                     <<" choice="<<(opts.vram?"calibrate_expert_chains":"cpu_no_device_budget")<<"\n";
        }
        bool pipeline=kvconfig.lookahead.mode!=kv::PredictionConfig::Mode::Legacy && kvconfig.vram_budget_bytes;
        if(pipeline)kvconfig.lookahead.reserve+=opts.vram;
        auto budget = std::make_shared<StreamBudget>(opts.limit.host,opts.limit.device);
        opts.budget = kvconfig.budget = budget;
        StreamBudget::Lease caches(*budget,{opts.ram,0,opts.vram});
        StreamBudget::Lease staging(*budget,{opts.pinned()?0:opts.staging,opts.pinned()?opts.staging:0,
                                             opts.vram?12ull<<20:0});
        StreamBudget::Lease kv(*budget,kvconfig.enabled ?
            StreamBudget::Allocation{kvconfig.ram_budget_bytes,kvconfig.vram_budget_bytes?256ull<<20:0,
                                     kvconfig.vram_budget_bytes} : StreamBudget::Allocation{});
        StreamBudget::Lease forecast(*budget,kvconfig.enabled && prefetch ?
            StreamBudget::Allocation{kvconfig.prefetch_ram,pipeline?kvconfig.lookahead.pinned:0,kvconfig.prefetch_vram} : StreamBudget::Allocation{});
        check(!cuda_projections || (group_experts && batch_prefill_attention && !batch_prefill_output_projection),
              "--cuda-prefill-projections requires grouped experts and batched CUDA attention");
        StreamBudget::Lease projections(*budget,{0,0,cuda_projections ? Hybrid::projection_budget : 0});
        auto request=weights::clock_ms();
        PersistentThreadPool pool(threads);
        Decoder model(path, pool, streaming ? &opts : nullptr);
        auto ready=weights::clock_ms();
        model.timing.active=bench && !bench_no_timing && !bench_decode_only;
        check(!batch_prefill_attention || (kvconfig.enabled && kvconfig.vram_budget_bytes),
              "--batch-prefill-attention requires CUDA FlashKV (--flash-kv-dir and --kv-vram-mb)");
        model.batch_prefill_attention=batch_prefill_attention;
        check(!group_experts || (model.arch=="qwen3moe" && model.hybrid && !reference &&
              opts.placement==Placement::Fixed && opts.mode==WeightMode::Full && opts.vram &&
              !opts.fused_moe_gate_up && !model.number("leading_dense_block_count")),
              "--group-prefill-experts requires native Qwen3 MoE fixed CUDA FlashWeight full without fusion");
        model.group_prefill_experts=group_experts;
        check(!kvconfig.shared_softmax || (kvconfig.enabled && kvconfig.vram_budget_bytes),
              "--shared-attention-softmax requires CUDA FlashKV");
        check(!parallel_router || group_experts, "--parallel-prefill-router requires grouped experts");
        check(!opts.prompt_residency || group_experts, "--prompt-expert-residency requires grouped experts");
        check(!opts.mapped_decode || (group_experts && !opts.limit.host && !opts.profile),
              "--mapped-decode-staging requires grouped prefill, event-based weights and an unconstrained host mapping");
        check(!opts.group_decode || (group_experts && opts.prompt_residency && !opts.profile),
              "--group-decode-experts requires grouped prefill, prompt residency and event-based weights");
        model.parallel_prefill_router=parallel_router;
        model.cuda_prefill_projections=cuda_projections;
        model.batch_prefill_output_projection=batch_prefill_output_projection;
        auto &tok = model.tokenizer;
        std::cerr << (opts.vram ? "Experimental native hybrid | " : "Experimental native CPU | ")
                  << model.arch << " | greedy generation\n";
        std::vector<int> input;
        V visual;
        auto append = [&](S s) {
            auto a = tok.encode(s, false);
            input.insert(input.end(), a.begin(), a.end());
        };
        auto special = [&](S s) {
            check(tok.token_to_id.contains(s), "missing token " + s);
            input.push_back(tok.token_to_id.at(s));
        };
        if (!ids.empty()) {
            check(image.empty() && prompt.empty(), "--token-ids requires text-only ID input");
            std::replace(ids.begin(), ids.end(), ',', ' ');
            std::istringstream stream(ids);
            int i;
            while (stream >> i) {
                check(i >= 0 && i < tok.vocab.size(), "invalid input ID");
                input.push_back(i);
            }
            check(stream.eof(), "invalid token list");
        } else if (!image.empty()) {
            check(model.arch == "llama" && model.width == 576 && tok.token_to_id.contains("<image>"),
                  "expected SmolVLM 256M text model");
            Weights mm(projector, pool);
            visual = vision(mm, image);
            check(visual.size() == 64 * model.width, "projector mismatch");
            special("<|im_start|>");
            append("User: ");
            special("<fake_token_around_image>");
            special("<global-img>");
            input.insert(input.end(), 64, -1);
            special("<fake_token_around_image>");
            append(prompt);
            special("<end_of_utterance>");
            append("\nAssistant:");
        } else {
            auto bos = model.file.meta("tokenizer.ggml.add_bos_token");
            if (bos ? bos->b : !tok.is_gpt2_bpe)
                input.push_back(tok.bos_id);
            append(prompt);
        }
        check(!input.empty() && input.size() + count <= model.number("context_length", 2048),
              "empty input or context limit exceeded");
        if (model.has("rope_factors_short.weight"))
            check(input.size() + count <= model.number("rope.scaling.original_context_length", 4096),
                  "LongRoPE beyond original context is unsupported");
        auto encoded=weights::clock_ms();
        check(!kvconfig.lookahead.enabled || kvconfig.enabled,"lookahead requires --flash-kv-dir");
        check(archive.empty() || kvconfig.enabled,"--kv-archive requires --flash-kv-dir");
        kvconfig.enable_prefetch=prefetch;
        if (kvconfig.enabled)
            model.use_flash(kvconfig, int(input.size()) + count);
        else
            check(!kvconfig.vram_budget_bytes && kvconfig.ram_budget_bytes == (512ull << 20),
                  "KV budgets require --flash-kv-dir");
        MultiToken prediction(model, mtp, input);
        int pos = 0;
        size_t offset = 0;
        V logits;
        using Clock=std::chrono::steady_clock;
        auto initialized=weights::clock_ms();
        auto begin=Clock::now(), first=begin, last=begin;
        int emitted=0;
        std::vector<int> greedy;
        std::vector<double> intervals;
        bool eos=false;
        if(!reference && model.arch=="qwen3moe" && model.hybrid && input.size()>1) {
            logits=model.prefill_moe(input);
            pos=int(input.size());
        } else for (int id : input) {
            V x;
            if (id == -1) {
                x = part(visual, offset, model.width);
                offset += model.width;
            } else
                x = model.row("token_embd.weight", id);
            logits = model.forward(std::move(x), pos, size_t(pos + 1) == input.size());
            ++pos;
        }
        auto prefilled=Clock::now();
        model.parallel_decode_router=parallel_decode;
        model.fast_logit_check=fast_logits;
        if (bench_decode_only) {
            model.timing.active=model.timing.decode_detail=true;
            pool.measure_decode=true;
        }
        const auto &timers=model.timing;
        const double router=timers.router, experts=timers.experts, download=timers.download,
                     attention=timers.attention, kv_time=timers.kv;
        if(bench && model.hybrid) model.hybrid->mark_prefilled(count);
        if (trace) {
            std::cerr << "logits";
            for (float z : logits)
                std::cerr << " " << std::setprecision(9) << z;
            std::cerr << "\n";
        }
        std::vector<std::vector<Weights::Timings::Layer>> decode_layer_snapshots;
        struct TokenSample {
            double setup, embedding, head, norm, logits, selection, notify, join;
        };
        std::vector<TokenSample> token_samples;
        if (bench_decode_only && count > 1) decode_layer_snapshots.reserve(size_t(count - 1));
        for (int i = 0; i < count; i++) {
            double tick=bench_decode_only ? weights::clock_ms() : 0;
            int id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (bench_decode_only && i) token_samples.back().selection=weights::clock_ms()-tick;
            if(bench)greedy.push_back(id);
            if (id == tok.eos_id || tok.vocab[id] == "<end_of_utterance>" || tok.vocab[id] == "<|eot_id|>" ||
                tok.vocab[id] == "<|im_end|>") { eos=true; break; }
            if(bench) {
                auto prev=last;
                last=Clock::now();
                if(emitted)intervals.push_back(std::chrono::duration<double,std::milli>(last-prev).count());
                if(!emitted++) first=last;
            }
            if (bench_decode_only) tick=weights::clock_ms();
            std::cout << tok.decode(id) << std::flush;
            double prep=bench_decode_only ? weights::clock_ms() : 0;
            auto embedding = prediction.verified_embedding(id, count - i - 1);
            if (i + 1 < count) {
                if (bench_decode_only)
                    token_samples.push_back({prep-tick,weights::clock_ms()-prep,timers.head,
                                             timers.final_norm,timers.logits,0,pool.notify_ms,pool.join_ms});
                logits = model.forward(std::move(embedding), pos++, true);
                if (bench_decode_only) {
                    auto &s=token_samples.back();
                    s.head=timers.head-s.head;
                    s.norm=timers.final_norm-s.norm;
                    s.logits=timers.logits-s.logits;
                    s.notify=pool.notify_ms-s.notify;
                    s.join=pool.join_ms-s.join;
                    decode_layer_snapshots.push_back(model.timing.per_layer);
                }
                if(bench && model.hybrid) model.hybrid->record_decode_step();
            }
        }
        std::cout << '\n';
        if(bench) {
            auto &t=model.timing;
            std::cerr<<"decode_profile router_ms="<<t.router-router
                     <<" expert_ms="<<t.experts-experts
                     <<" download_ms="<<t.download-download
                     <<" attention_ms="<<t.attention-attention
                     <<" kv_ms="<<t.kv-kv_time<<"\n";
            std::cerr<<"phases map_ms="<<model.file.map_ms<<" metadata_ms="<<model.file.parse_ms
                     <<" setup_ms="<<ready-request<<" tokenize_ms="<<encoded-ready<<" kv_init_ms="<<initialized-encoded
                     <<" prompt_ms="<<std::chrono::duration<double,std::milli>(prefilled-begin).count()
                     <<" first_select_ms="<<(emitted?std::chrono::duration<double,std::milli>(first-prefilled).count():0)
                     <<" last_interval_ms="<<(intervals.empty()?0:intervals.back())<<" request_ms="<<weights::clock_ms()-request
                     <<" router_ms="<<t.router<<" dispatch_ms="<<t.dispatch<<" expert_group_ms="<<t.experts
                     <<" attention_ms="<<t.attention<<" kv_attention_ms="<<t.kv<<" head_ms="<<t.head
                     <<" lookup_ms="<<t.lookup<<" admission_ms="<<t.admission<<" allocation_ms="<<t.allocation
                     <<" download_wait_ms="<<t.download<<"\n";
            std::cerr<<"prefill_count requested="<<input.size()<<" processed="<<t.prefill_tokens
                     <<" batch_cuda="<<model.batch_prefill_attention
                     <<" batch_output_projection="<<model.batch_prefill_output_projection
                     <<" grouped_experts="<<model.group_prefill_experts<<"\n";
            std::cerr<<"stage_timing_scope "<<(bench_no_timing ? "disabled" : bench_decode_only ? "decode" : "prefill_and_decode")<<"\n";
            if (model.timing.active) for(size_t i=0;i<t.per_layer.size();++i) {
                const auto &layer=t.per_layer[i];
                std::cerr<<"layer_profile layer="<<i<<" attention_ms="<<layer.attention_total
                         <<" attn_norm_ms="<<layer.attention_norm<<" qkv_ms="<<layer.qkv
                         <<" qk_norm_ms="<<layer.qk_norm<<" rope_ms="<<layer.rope
                         <<" kv_write_ms="<<layer.kv_write<<" cuda_api_ms="<<layer.attention_api
                         <<" cuda_kernel_ms="<<layer.attention_kernel<<" h2d_ms="<<layer.attention_h2d
                         <<" d2h_ms="<<layer.attention_d2h<<" cuda_host_sync_ms="<<layer.attention_sync
                         <<" attn_output_ms="<<layer.attention_output<<" ffn_norm_ms="<<layer.ffn_norm
                         <<" router_ms="<<layer.router<<" dispatch_ms="<<layer.dispatch
                         <<" expert_ms="<<layer.expert_total<<" expert_projection_ms="<<layer.expert_projection_wall
                         <<" expert_projection_calls="<<layer.expert_projection_calls
                         <<" expert_download_ms="<<layer.expert_output_download<<" expert_calls="<<layer.expert_calls
                         <<" cuda_attention_calls="<<layer.attention_calls<<"\n";
            }
            if (bench_decode_only) std::cerr << std::setprecision(12);
            for (size_t step=0; step<token_samples.size(); ++step) {
                const auto &s=token_samples[step];
                std::cerr<<"decode_token step="<<step<<" prepare_ms="<<s.setup<<" embedding_ms="<<s.embedding
                         <<" head_ms="<<s.head<<" final_norm_ms="<<s.norm<<" logits_ms="<<s.logits
                         <<" greedy_ms="<<s.selection<<" notify_ms="<<s.notify<<" join_ms="<<s.join<<"\n";
            }
            for (size_t step=0; step<decode_layer_snapshots.size(); ++step) for (size_t i=0; i<decode_layer_snapshots[step].size(); ++i) {
                const auto &layer=decode_layer_snapshots[step][i];
                std::ostringstream log;
                log<<std::setprecision(12)<<"decode_layer_snapshot_cumulative step="<<step<<" layer="<<i<<" attention_ms="<<layer.attention_total
                         <<" attn_norm_ms="<<layer.attention_norm<<" qkv_ms="<<layer.qkv
                         <<" qk_norm_ms="<<layer.qk_norm<<" rope_ms="<<layer.rope
                         <<" kv_write_ms="<<layer.kv_write<<" cuda_api_ms="<<layer.attention_api
                         <<" cuda_kernel_ms="<<layer.attention_kernel<<" h2d_ms="<<layer.attention_h2d
                         <<" d2h_ms="<<layer.attention_d2h<<" cuda_host_sync_ms="<<layer.attention_sync
                         <<" attn_output_ms="<<layer.attention_output<<" ffn_norm_ms="<<layer.ffn_norm
                         <<" router_ms="<<layer.router<<" dispatch_ms="<<layer.dispatch
                         <<" expert_ms="<<layer.expert_total<<" expert_projection_ms="<<layer.expert_projection_wall
                         <<" expert_projection_calls="<<layer.expert_projection_calls
                         <<" expert_download_ms="<<layer.expert_output_download<<" expert_calls="<<layer.expert_calls
                         <<" cuda_attention_calls="<<layer.attention_calls
                         <<" score_ms="<<layer.score<<" attn_wait_ms="<<layer.attn_wait<<" attn_launch_ms="<<layer.attn_launch
                         <<" softmax_cycles="<<layer.softmax_cycles<<" aggregation_cycles="<<layer.aggregation_cycles
                         <<" kv_stage_ms="<<layer.kv_stage<<" predict_ms="<<layer.predict<<" residual_ms="<<layer.residual
                         <<" read_wait_ms="<<layer.read_wait<<" read_service_ms="<<layer.read_service
                         <<" read_queue_ms="<<layer.read_queue<<" mapped_copy_ms="<<layer.mapped_copy
                         <<" topk_ms="<<layer.selection<<" combine_ms="<<layer.combine<<" lookup_ms="<<layer.lookup
                         <<" copy_event_ms="<<layer.weight_copy<<" gemv_event_ms="<<layer.gemv<<" fence_ms="<<layer.fence
                         <<" gemv_gap_ms="<<layer.gap<<" expert_launch_ms="<<layer.expert_launch
                         <<" expert_input_ms="<<layer.input_upload<<" notify_ms="<<layer.notify<<" join_ms="<<layer.join
                         <<" hits="<<layer.hits<<" misses="<<layer.misses<<" evicted="<<layer.evicted
                         <<" weight_h2d="<<layer.uploaded<<" launches="<<layer.launches<<" selected="<<layer.selected
                         <<" route=";
                for (auto id : layer.route) log<<id<<',';
                std::cerr<<log.str()<<'\n';
            }
            if(!model.flash) {
                std::cerr<<"interval_ms";
                for(auto x:intervals)std::cerr<<" "<<x;
                std::cerr<<"\n";
            }
        }
        if (bench && !model.flash) {
            std::cerr<<"trace eos="<<eos<<" input="<<input.size()<<" input_ids";
            size_t shown=std::min<size_t>(input.size(),256);
            for(size_t i=0;i<shown;++i)std::cerr<<" "<<input[i];
            if(shown<input.size())std::cerr<<" truncated=1";
            std::cerr<<" greedy_ids";
            for(auto id:greedy)std::cerr<<" "<<id;
            std::cerr<<"\nweight_bench input="<<input.size()<<" generated="<<emitted
                     <<" prefill_s="<<std::chrono::duration<double>(prefilled-begin).count()
                     <<" ttft_s="<<std::chrono::duration<double>(first-begin).count()
                     <<" decode_s="<<std::chrono::duration<double>(last-first).count()<<"\n";
        }
        if (bench && model.flash) {
            model.flash->pipeline_report(std::cerr,emitted);
            auto pf=model.flash->prefetch_statistics();
            if(kvconfig.lookahead.enabled)model.flash->lookahead_metrics().report(std::cerr);
            std::cerr<<"kv_io kv_read_bytes="<<pf.logical.bytes<<" kv_reads="<<pf.logical.count
                     <<" kv_read_ms="<<pf.logical.ms<<" kv_read_errors="<<pf.logical.failed<<"\n";
            pf.report(std::cerr);
            std::cerr<<"trace eos="<<eos<<" input_ids";
            for(auto id:input)std::cerr<<" "<<id;
            std::cerr<<" greedy_ids";
            for(auto id:greedy)std::cerr<<" "<<id;
            std::cerr<<"\ninterval_ms";
            for(auto x:intervals)std::cerr<<" "<<x;
            std::cerr<<"\n";
            std::cerr << "bench input=" << input.size() << " generated=" << emitted
                      << " prefill_s=" << std::chrono::duration<double>(prefilled-begin).count()
                      << " ttft_s=" << std::chrono::duration<double>(first-begin).count()
                      << " decode_s=" << std::chrono::duration<double>(last-first).count()
                      << " attempts=" << pf.attempted << " reads=" << pf.reads
                      << " ssd_bytes=" << pf.ssd_bytes_loaded << " transfers=" << pf.transfers
                      << " useful=" << pf.useful_prefetches << " late=" << pf.late
                      << " rejected=" << pf.rejected << " failed=" << pf.failed_prefetches << "\n";
        }
        if (model.flash) {
            auto stats = model.flash->get_statistics();
            std::cerr<<"kv_cache primary_hits="<<stats.hits<<" lookups="<<stats.lookups
                     <<" d2h="<<stats.d2h<<" h2d="<<stats.h2d<<" staging_ms="<<stats.staging_ms<<"\n";
            std::cerr << "flash ram=" << stats.ram_used_bytes << " vram=" << stats.vram_used_bytes
                      << " ssd=" << stats.ssd_used_bytes << " evictions=" << stats.evictions
                      << " restorations=" << stats.restorations << "\n";
        }
        if(!archive.empty())check(model.flash->archive(archive,pos),"KV snapshot failed, use a fresh directory");
        prediction.report();
        if (model.hybrid)
            model.hybrid->report();
        if(bench) std::cerr<<"resources reserved_pageable="<<budget->pageable<<" reserved_pinned="<<budget->pinned
                <<" reserved_device="<<budget->device<<" kv_peak_tx="<<budget->kv_peak.load()
                <<" weight_peak_tx="<<budget->weight_peak.load()<<" concurrent_leases="<<budget->contention.load()<<"\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Native CPU: " << e.what() << "\n";
        return 1;
    }
}
} // namespace bhrama::native
