#pragma once

#include <cctype>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace bhrama::agent {

enum class ArgType { Any, String, Number, Integer, Boolean, Object, Array };

struct ToolSchema {
    std::string name;
    std::vector<std::string> required_params;
    std::unordered_map<std::string, ArgType> param_types;
};

struct ParsedToolCall {
    std::string name;
    std::string raw_json;
    std::string arguments_json;
    bool valid = false;
    std::string error;
};

namespace detail {

struct MiniJson {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool bool_val = false;
    double num_val = 0.0;
    bool is_int = false;
    std::string str_val;
    std::vector<MiniJson> arr_val;
    std::unordered_map<std::string, MiniJson> obj_val;
    std::string raw_slice;
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& src) : s_(src) {}

    bool parse(MiniJson& out) {
        skip_ws();
        if (!parse_val(out)) return false;
        skip_ws();
        return p_ == s_.size();
    }

private:
    const std::string& s_;
    size_t p_ = 0;

    void skip_ws() {
        while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
    }

    bool parse_str(std::string& out) {
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                char e = s_[p_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u':
                        if (p_ + 4 > s_.size()) return false;
                        out += '?';
                        p_ += 4;
                        break;
                    default: return false;
                }
            } else {
                out += c;
            }
        }
        return false;
    }

    bool parse_val(MiniJson& out) {
        skip_ws();
        if (p_ >= s_.size()) return false;
        const size_t start = p_;
        char c = s_[p_];
        if (c == '"') {
            out = MiniJson{};
            out.kind = MiniJson::String;
            if (!parse_str(out.str_val)) return false;
            out.raw_slice = s_.substr(start, p_ - start);
            return true;
        }
        if (c == '{') {
            out = MiniJson{};
            out.kind = MiniJson::Object;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
                out.raw_slice = s_.substr(start, p_ - start);
                return true;
            }
            while (p_ < s_.size()) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p_ >= s_.size() || s_[p_] != ':') return false;
                ++p_;
                MiniJson v;
                if (!parse_val(v)) return false;
                out.obj_val[k] = std::move(v);
                skip_ws();
                if (p_ >= s_.size()) return false;
                if (s_[p_] == '}') {
                    ++p_;
                    out.raw_slice = s_.substr(start, p_ - start);
                    return true;
                }
                if (s_[p_] != ',') return false;
                ++p_;
            }
            return false;
        }
        if (c == '[') {
            out = MiniJson{};
            out.kind = MiniJson::Array;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
                out.raw_slice = s_.substr(start, p_ - start);
                return true;
            }
            while (p_ < s_.size()) {
                MiniJson v;
                if (!parse_val(v)) return false;
                out.arr_val.push_back(std::move(v));
                skip_ws();
                if (p_ >= s_.size()) return false;
                if (s_[p_] == ']') {
                    ++p_;
                    out.raw_slice = s_.substr(start, p_ - start);
                    return true;
                }
                if (s_[p_] != ',') return false;
                ++p_;
            }
            return false;
        }
        if (s_.compare(p_, 4, "true") == 0) {
            p_ += 4;
            out = MiniJson{}; out.kind = MiniJson::Bool; out.bool_val = true;
            out.raw_slice = s_.substr(start, p_ - start);
            return true;
        }
        if (s_.compare(p_, 5, "false") == 0) {
            p_ += 5;
            out = MiniJson{}; out.kind = MiniJson::Bool; out.bool_val = false;
            out.raw_slice = s_.substr(start, p_ - start);
            return true;
        }
        if (s_.compare(p_, 4, "null") == 0) {
            p_ += 4;
            out = MiniJson{}; out.kind = MiniJson::Null;
            out.raw_slice = s_.substr(start, p_ - start);
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const char* begin = s_.c_str() + p_;
            char* endp = nullptr;
            double v = std::strtod(begin, &endp);
            if (endp == begin) return false;
            std::string num_str(begin, static_cast<size_t>(endp - begin));
            p_ = static_cast<size_t>(endp - s_.c_str());
            out = MiniJson{};
            out.kind = MiniJson::Number;
            out.num_val = v;
            out.is_int = (num_str.find('.') == std::string::npos &&
                          num_str.find('e') == std::string::npos &&
                          num_str.find('E') == std::string::npos);
            out.raw_slice = std::move(num_str);
            return true;
        }
        return false;
    }
};

} // namespace detail

inline std::vector<ParsedToolCall> parse_tool_calls(const std::string& text) {
    std::vector<ParsedToolCall> calls;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t start = text.find("<tool_call>", pos);
        if (start == std::string::npos) break;
        size_t body_start = start + 11;
        size_t end = text.find("</tool_call>", body_start);
        if (end == std::string::npos) {
            ParsedToolCall bad;
            bad.raw_json = text.substr(body_start);
            bad.valid = false;
            bad.error = "Incomplete <tool_call> block (missing </tool_call>)";
            calls.push_back(std::move(bad));
            break;
        }
        std::string inner = text.substr(body_start, end - body_start);
        ParsedToolCall tc;
        tc.raw_json = inner;
        detail::MiniJson root;
        detail::MiniJsonParser parser(inner);
        if (!parser.parse(root) || root.kind != detail::MiniJson::Object) {
            tc.valid = false;
            tc.error = "Tool call payload is not a valid JSON object";
            calls.push_back(std::move(tc));
            pos = end + 12;
            continue;
        }
        auto name_it = root.obj_val.find("name");
        if (name_it == root.obj_val.end() || name_it->second.kind != detail::MiniJson::String ||
            name_it->second.str_val.empty()) {
            tc.valid = false;
            tc.error = "Tool call missing string 'name'";
            calls.push_back(std::move(tc));
            pos = end + 12;
            continue;
        }
        tc.name = name_it->second.str_val;
        auto args_it = root.obj_val.find("arguments");
        if (args_it == root.obj_val.end() || args_it->second.kind != detail::MiniJson::Object) {
            tc.valid = false;
            tc.error = "Tool call missing JSON object 'arguments'";
            calls.push_back(std::move(tc));
            pos = end + 12;
            continue;
        }
        tc.arguments_json = args_it->second.raw_slice;
        tc.valid = true;
        calls.push_back(std::move(tc));
        pos = end + 12;
    }
    return calls;
}

inline bool validate_tool_call(
    const ParsedToolCall& call,
    const std::vector<ToolSchema>& schemas,
    std::string& error
) {
    error.clear();
    if (!call.valid) {
        error = call.error.empty() ? "Malformed tool call" : call.error;
        return false;
    }
    const ToolSchema* schema = nullptr;
    for (const auto& s : schemas) {
        if (s.name == call.name) { schema = &s; break; }
    }
    if (!schema) {
        error = "Unknown tool: " + call.name;
        return false;
    }
    detail::MiniJson args;
    detail::MiniJsonParser parser(call.arguments_json);
    if (!parser.parse(args) || args.kind != detail::MiniJson::Object) {
        error = "Arguments are not a valid JSON object";
        return false;
    }
    for (const auto& req : schema->required_params) {
        if (args.obj_val.find(req) == args.obj_val.end()) {
            error = "Missing required argument: " + req;
            return false;
        }
    }
    for (const auto& [k, v] : args.obj_val) {
        auto it = schema->param_types.find(k);
        if (it == schema->param_types.end() || it->second == ArgType::Any) continue;
        bool type_ok = true;
        switch (it->second) {
            case ArgType::String:  type_ok = (v.kind == detail::MiniJson::String); break;
            case ArgType::Number:  type_ok = (v.kind == detail::MiniJson::Number); break;
            case ArgType::Integer: type_ok = (v.kind == detail::MiniJson::Number && v.is_int); break;
            case ArgType::Boolean: type_ok = (v.kind == detail::MiniJson::Bool); break;
            case ArgType::Object:  type_ok = (v.kind == detail::MiniJson::Object); break;
            case ArgType::Array:   type_ok = (v.kind == detail::MiniJson::Array); break;
            case ArgType::Any:     type_ok = true; break;
        }
        if (!type_ok) {
            error = "Invalid type for argument: " + k;
            return false;
        }
    }
    return true;
}

} // namespace bhrama::agent
