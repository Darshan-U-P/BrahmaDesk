#pragma once

#include <sstream>
#include <string>
#include <vector>

namespace bhrama::agent {

struct ToolCallSpec {
    std::string name;
    std::string arguments_json; // valid JSON object string
};

struct ChatMessage {
    std::string role; // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;
    std::vector<ToolCallSpec> tool_calls;
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json; // JSON Schema object string
};

// Serializes messages and optional tool definitions using the exact Qwen3 GGUF chat template.
inline std::string serialize_qwen3_chat(
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolDefinition>& tools = {},
    bool add_generation_prompt = true,
    bool enable_thinking = false
) {
    std::ostringstream out;

    if (!tools.empty()) {
        out << "<|im_start|>system\n";
        if (!messages.empty() && messages[0].role == "system") {
            out << messages[0].content << "\n\n";
        }
        out << "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
        for (const auto& t : tools) {
            out << "\n{\"type\":\"function\",\"function\":{\"name\":\"";
            for (char c : t.name) {
                if (c == '"' || c == '\\') out << '\\';
                out << c;
            }
            out << "\",\"description\":\"";
            for (char c : t.description) {
                if (c == '"' || c == '\\') out << '\\';
                else if (c == '\n') { out << "\\n"; continue; }
                out << c;
            }
            out << "\",\"parameters\":" << (t.parameters_json.empty() ? "{\"type\":\"object\",\"properties\":{}}" : t.parameters_json)
                << "}}";
        }
        out << "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
            << "<tool_call></tool_call> XML tags:\n<tool_call>\n"
            << "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
            << "</tool_call><|im_end|>\n";
    } else if (!messages.empty() && messages[0].role == "system") {
        out << "<|im_start|>system\n" << messages[0].content << "<|im_end|>\n";
    }

    int last_query_index = static_cast<int>(messages.size()) - 1;
    for (int i = last_query_index; i >= 0; --i) {
        if (messages[i].role == "user" &&
            messages[i].content.find("<tool_response>") == std::string::npos) {
            last_query_index = i;
            break;
        }
        if (i == 0) last_query_index = -1;
    }

    auto lstrip_nl = [](const std::string& s) -> std::string {
        size_t p = 0;
        while (p < s.size() && s[p] == '\n') ++p;
        return s.substr(p);
    };
    auto trim_nl = [](const std::string& s) -> std::string {
        size_t a = 0, b = s.size();
        while (a < b && s[a] == '\n') ++a;
        while (b > a && s[b - 1] == '\n') --b;
        return s.substr(a, b - a);
    };

    for (size_t idx = 0; idx < messages.size(); ++idx) {
        const auto& m = messages[idx];
        if (m.role == "user" || (m.role == "system" && idx > 0)) {
            out << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
        } else if (m.role == "assistant") {
            std::string content = m.content;
            std::string reasoning = m.reasoning_content;
            if (reasoning.empty()) {
                size_t end_think = content.find("</think>");
                if (end_think != std::string::npos) {
                    size_t start_think = content.find("<think>");
                    if (start_think != std::string::npos && start_think < end_think) {
                        reasoning = lstrip_nl(content.substr(start_think + 7, end_think - (start_think + 7)));
                    } else {
                        reasoning = content.substr(0, end_think);
                    }
                    content = lstrip_nl(content.substr(end_think + 8));
                }
            }
            if (static_cast<int>(idx) > last_query_index &&
                (idx + 1 == messages.size() || !reasoning.empty())) {
                out << "<|im_start|>assistant\n<think>\n" << trim_nl(reasoning)
                    << "\n</think>\n\n" << lstrip_nl(content);
            } else {
                out << "<|im_start|>assistant\n" << content;
            }
            for (size_t tc_i = 0; tc_i < m.tool_calls.size(); ++tc_i) {
                if ((tc_i == 0 && !content.empty()) || tc_i > 0) out << "\n";
                out << "<tool_call>\n{\"name\": \"" << m.tool_calls[tc_i].name
                    << "\", \"arguments\": "
                    << (m.tool_calls[tc_i].arguments_json.empty() ? "{}" : m.tool_calls[tc_i].arguments_json)
                    << "}\n</tool_call>";
            }
            out << "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (idx == 0 || messages[idx - 1].role != "tool") {
                out << "<|im_start|>user";
            }
            out << "\n<tool_response>\n" << m.content << "\n</tool_response>";
            if (idx + 1 == messages.size() || messages[idx + 1].role != "tool") {
                out << "<|im_end|>\n";
            }
        }
    }

    if (add_generation_prompt) {
        out << "<|im_start|>assistant\n";
        if (!enable_thinking) {
            out << "<think>\n\n</think>\n\n";
        }
    }
    return out.str();
}

} // namespace bhrama::agent
