#pragma once
#include "decoder.hpp"
namespace bhrama::native {
inline int run(int argc, char **argv) {
    try {
        S path, prompt, image, projector, ids;
        bool trace = false;
        int count = 32, threads = 6;
        for (int i = 2; i < argc; ++i) {
            S arg = argv[i];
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
            if (arg == "-m")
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
            else if (arg == "-t")
                threads = std::stoi(value);
            else
                throw std::runtime_error("unknown option: " + arg);
        }
        check(!path.empty() && threads > 0 && threads <= 64 && count > 0 && count <= 4096,
              "expected -m MODEL -p PROMPT [-t 1..64] [-n 1..4096]");
        check(image.empty() == projector.empty(), "supply both --image and --mmproj");
        PersistentThreadPool pool(threads);
        Decoder model(path, pool);
        auto &tok = model.tokenizer;
        std::cerr << "Experimental native CPU | " << model.arch << " | greedy generation\n";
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
        int pos = 0;
        size_t offset = 0;
        V logits;
        for (int id : input) {
            V x;
            if (id == -1) {
                x = part(visual, offset, model.width);
                offset += model.width;
            } else
                x = model.row("token_embd.weight", id);
            logits = model.forward(std::move(x), pos, size_t(pos + 1) == input.size());
            ++pos;
        }
        if (trace) {
            std::cerr << "logits";
            for (float z : logits)
                std::cerr << " " << std::setprecision(9) << z;
            std::cerr << "\n";
        }
        for (int i = 0; i < count; i++) {
            int id = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (id == tok.eos_id || tok.vocab[id] == "<end_of_utterance>" || tok.vocab[id] == "<|eot_id|>" ||
                tok.vocab[id] == "<|im_end|>")
                break;
            std::cout << tok.decode(id) << std::flush;
            if (i + 1 < count)
                logits = model.forward(model.row("token_embd.weight", id), pos++, true);
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Native CPU: " << e.what() << "\n";
        return 1;
    }
}
} // namespace bhrama::native
