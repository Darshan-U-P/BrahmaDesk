#pragma once
#include "decoder.hpp"

namespace bhrama::native {
// Independent head format: the normal LM head predicts t+1. Head i projects
// the same normalized hidden vector to the vocabulary at t+i (i >= 2).
// Predictions are speculative. Only the base model may commit to KV state.
class MultiToken {
    Decoder &model;
    int depth;
    bool heads;
    std::vector<int> history, draft;
    size_t cursor = 0, proposed = 0, checked = 0, accepted = 0;
    V next_embedding;
    void propose(int remaining) {
        cursor = 0;
        draft.clear();
        int n = std::min(remaining, depth - 1);
        if (heads) {
            for (int i = 0; i < n; ++i) {
                auto scores = model.linear("mtp." + std::to_string(i + 2), model.head_input);
                for (float v : scores)
                    check(std::isfinite(v), "non-finite MTP logits");
                draft.push_back(int(std::max_element(scores.begin(), scores.end()) - scores.begin()));
            }
        } else {
            // Weight-free prompt lookup for checkpoints without auxiliary heads.
            // Longest recent matching suffix, including the verified first token.
            for (int len = std::min<int>(16, history.size() - 1); len > 0 && draft.empty(); --len) {
                for (int end = int(history.size()) - 1; end >= len; --end) {
                    if (!std::equal(history.end() - len, history.end(), history.begin() + end - len))
                        continue;
                    for (int j = end; j < int(history.size()) && draft.size() < size_t(n); ++j)
                        draft.push_back(history[j]);
                    break;
                }
            }
        }
        proposed += draft.size();
    }

  public:
    MultiToken(Decoder &d, int width, const std::vector<int> &prompt)
        : model(d), depth(width), heads(width > 1 && d.has("mtp.2.weight")) {
        check(depth >= 1 && depth <= 8, "--mtp must be 1..8 including the base token");
        if (depth == 1)
            return;
        if (heads) {
            for (int i = 2; i <= depth; ++i) {
                auto &t = d.get("mtp." + std::to_string(i) + ".weight");
                check(t.n_dims == 2 && t.ne0() == d.width && t.ne1() == d.tokenizer.vocab.size(),
                      "bad MTP head");
            }
            d.capture_head = true;
        } else {
            check(std::find(prompt.begin(), prompt.end(), -1) == prompt.end(), "lookup needs text input");
            history = prompt;
        }
    }
    V verified_embedding(int id, int remaining) {
        if (depth == 1 && !remaining)
            return {};
        if (depth == 1)
            return model.row("token_embd.weight", id);
        bool hit = false;
        if (cursor < draft.size()) {
            ++checked;
            hit = draft[cursor++] == id;
            if (hit)
                ++accepted;
            else
                cursor = draft.size();
        }
        V embedding = hit ? std::move(next_embedding) : model.row("token_embd.weight", id);
        if (!heads)
            history.push_back(id);
        if (cursor == draft.size() && remaining)
            propose(remaining);
        if (cursor < draft.size())
            next_embedding = model.row("token_embd.weight", draft[cursor]);
        return embedding;
    }
    void report() const {
        if (depth > 1)
            std::cerr << "draft mode=" << (heads ? "independent-heads" : "prompt-lookup")
                      << " proposed=" << proposed << " checked=" << checked << " accepted=" << accepted
                      << "\n";
    }
};
} // namespace bhrama::native
