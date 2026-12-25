#pragma once
#include "multi_token.hpp"
namespace bhrama::native {
inline int run(int argc, char **argv) {
    try {
        S path, prompt, image, projector, ids;
        bool trace = false, streaming = false, reference=false, explicit_vram=false;
        StreamOptions opts;
        flash_kv::BhramaFlashKVConfig kvconfig;
        bool prefetch=true, bench=false;
        int mtp = 1;
        int count = 32, threads = 6;
        for (int i = 2; i < argc; ++i) {
            S arg = argv[i];
            if(arg=="--reference-prefill"){ reference=true;continue; }
            if(arg=="--expert-vram-mb")explicit_vram=true;
            if(arg=="--profile-weights"){ opts.profile=true; continue; }
            if (arg == "--bench-flash") {
                bench=true;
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
            if (arg == "--kv-prefetch") {
                check(value=="on" || value=="off","expected --kv-prefetch on|off");
                prefetch=value=="on";
                continue;
            }
            if (arg == "--flash-kv-dir") {
                check(!value.empty(), "empty FlashKV directory");
                kvconfig.enabled = streaming = true;
                kvconfig.cache_directory = value;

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
        auto budget = std::make_shared<StreamBudget>(opts.limit.host,opts.limit.device);
        opts.budget = kvconfig.budget = budget;
        StreamBudget::Lease caches(*budget,{opts.ram,0,opts.vram});
        StreamBudget::Lease staging(*budget,{opts.pinned()?0:opts.staging,opts.pinned()?opts.staging:0,
                                             opts.vram?12ull<<20:0});
        StreamBudget::Lease kv(*budget,kvconfig.enabled ?
            StreamBudget::Allocation{kvconfig.ram_budget_bytes,kvconfig.vram_budget_bytes?256ull<<20:0,
                                     kvconfig.vram_budget_bytes} : StreamBudget::Allocation{});
        StreamBudget::Lease forecast(*budget,kvconfig.enabled && prefetch ?
            StreamBudget::Allocation{kvconfig.prefetch_ram,0,kvconfig.prefetch_vram} : StreamBudget::Allocation{});
        auto request=weights::clock_ms();
        PersistentThreadPool pool(threads);
        Decoder model(path, pool, streaming ? &opts : nullptr);
        auto ready=weights::clock_ms();
        model.timing.active=bench;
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
        check(!input.empty() && input.size() + count <= std::min(8192, model.number("context_length", 2048)),
              "empty input or context limit exceeded");
        if (model.has("rope_factors_short.weight"))
            check(input.size() + count <= model.number("rope.scaling.original_context_length", 4096),
                  "LongRoPE beyond original context is unsupported");
        auto encoded=weights::clock_ms();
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
        if (trace) {
            std::cerr << "logits";
            for (float z : logits)
                std::cerr << " " << std::setprecision(9) << z;
            std::cerr << "\n";
        }
        for (int i = 0; i < count; i++) {
            int id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if(bench)greedy.push_back(id);
            if (id == tok.eos_id || tok.vocab[id] == "<end_of_utterance>" || tok.vocab[id] == "<|eot_id|>" ||
                tok.vocab[id] == "<|im_end|>") { eos=true; break; }
            if(bench) {
                auto prev=last;
                last=Clock::now();
                if(emitted)intervals.push_back(std::chrono::duration<double,std::milli>(last-prev).count());
                if(!emitted++) first=last;
            }
            std::cout << tok.decode(id) << std::flush;
            auto embedding = prediction.verified_embedding(id, count - i - 1);
            if (i + 1 < count)
                logits = model.forward(std::move(embedding), pos++, true);
        }
        std::cout << '\n';
        if(bench) {
            auto &t=model.timing;
            std::cerr<<"phases map_ms="<<model.file.map_ms<<" metadata_ms="<<model.file.parse_ms
                     <<" setup_ms="<<ready-request<<" tokenize_ms="<<encoded-ready<<" kv_init_ms="<<initialized-encoded
                     <<" prompt_ms="<<std::chrono::duration<double,std::milli>(prefilled-begin).count()
                     <<" first_select_ms="<<(emitted?std::chrono::duration<double,std::milli>(first-prefilled).count():0)
                     <<" last_interval_ms="<<(intervals.empty()?0:intervals.back())<<" request_ms="<<weights::clock_ms()-request
                     <<" router_ms="<<t.router<<" dispatch_ms="<<t.dispatch<<" expert_group_ms="<<t.experts
                     <<" attention_ms="<<t.attention<<" kv_attention_ms="<<t.kv<<" head_ms="<<t.head
                     <<" lookup_ms="<<t.lookup<<" admission_ms="<<t.admission<<" allocation_ms="<<t.allocation
                     <<" download_wait_ms="<<t.download<<"\n";
            if(!model.flash) {
                std::cerr<<"interval_ms";
                for(auto x:intervals)std::cerr<<" "<<x;
                std::cerr<<"\n";
            }
        }
        if (bench && !model.flash) {
            std::cerr<<"trace eos="<<eos<<" input_ids";
            for(auto id:input)std::cerr<<" "<<id;
            std::cerr<<" greedy_ids";
            for(auto id:greedy)std::cerr<<" "<<id;
            std::cerr<<"\nweight_bench input="<<input.size()<<" generated="<<emitted
                     <<" prefill_s="<<std::chrono::duration<double>(first-begin).count()
                     <<" decode_s="<<std::chrono::duration<double>(last-first).count()<<"\n";
        }
        if (bench && model.flash) {
            auto pf=model.flash->prefetch_statistics();
            pf.report(std::cerr);
            std::cerr<<"trace eos="<<eos<<" input_ids";
            for(auto id:input)std::cerr<<" "<<id;
            std::cerr<<" greedy_ids";
            for(auto id:greedy)std::cerr<<" "<<id;
            std::cerr<<"\ninterval_ms";
            for(auto x:intervals)std::cerr<<" "<<x;
            std::cerr<<"\n";
            std::cerr << "bench input=" << input.size() << " generated=" << emitted
                      << " prefill_s=" << std::chrono::duration<double>(first-begin).count()
                      << " decode_s=" << std::chrono::duration<double>(last-first).count()
                      << " attempts=" << pf.attempted << " reads=" << pf.reads
                      << " ssd_bytes=" << pf.ssd_bytes_loaded << " transfers=" << pf.transfers
                      << " useful=" << pf.useful_prefetches << " late=" << pf.late
                      << " rejected=" << pf.rejected << " failed=" << pf.failed_prefetches << "\n";
        }
        if (model.flash) {
            auto stats = model.flash->get_statistics();
            std::cerr << "flash ram=" << stats.ram_used_bytes << " vram=" << stats.vram_used_bytes
                      << " ssd=" << stats.ssd_used_bytes << " evictions=" << stats.evictions
                      << " restorations=" << stats.restorations << "\n";
        }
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
