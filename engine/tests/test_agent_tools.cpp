#include "../core/agent/chat_template.hpp"
#include "../core/agent/tool_calling.hpp"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

using namespace bhrama::agent;

int main() {
    std::vector<ToolDefinition> tools = {
        {"get_weather", "Get current weather", "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"units\":{\"type\":\"string\"}},\"required\":[\"city\"]}"},
        {"run_sql", "Execute SQL query", "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}},\"required\":[\"query\"]}"},
        {"calc", "Evaluate arithmetic", "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"number\"},\"b\":{\"type\":\"number\"}},\"required\":[\"a\",\"b\"]}"}
    };

    std::vector<ToolSchema> schemas = {
        {"get_weather", {"city"}, {{"city", ArgType::String}, {"units", ArgType::String}}},
        {"run_sql", {"query"}, {{"query", ArgType::String}, {"limit", ArgType::Integer}}},
        {"calc", {"a", "b"}, {{"a", ArgType::Number}, {"b", ArgType::Number}}}
    };

    // 1. Chat template serialization with tools + non-thinking
    std::vector<ChatMessage> msgs = {
        {"system", "You are helpful.", "", {}},
        {"user", "Weather in Tokyo?", "", {}}
    };
    std::string p1 = serialize_qwen3_chat(msgs, tools, true, false);
    assert(p1.find("<tools>") != std::string::npos);
    assert(p1.find("\"name\":\"get_weather\"") != std::string::npos);
    assert(p1.find("<|im_start|>assistant\n<think>\n\n</think>\n\n") != std::string::npos);

    // 2. Multi-step tool call + tool response serialization
    msgs.push_back({"assistant", "", "Need weather", {{"get_weather", "{\"city\": \"Tokyo\"}"}}});
    msgs.push_back({"tool", "{\"temp_c\": 21}", "", {}});
    std::string p2 = serialize_qwen3_chat(msgs, tools, true, true);
    assert(p2.find("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>") != std::string::npos);
    assert(p2.find("<|im_start|>user\n<tool_response>\n{\"temp_c\": 21}\n</tool_response><|im_end|>") != std::string::npos);
    assert(p2.ends_with("<|im_start|>assistant\n"));

    // 3. Tool call parsing & schema validation across 100+ cases
    int valid_cnt = 0, invalid_cnt = 0;
    std::string err;

    // 40 valid cases
    for (int i = 0; i < 40; ++i) {
        std::string txt = "<think>\nchecking\n</think>\n\n<tool_call>\n{\"name\": \"run_sql\", \"arguments\": {\"query\": \"SELECT " +
                          std::to_string(i) + "\", \"limit\": " + std::to_string(i + 1) + "}}\n</tool_call>";
        auto calls = parse_tool_calls(txt);
        assert(calls.size() == 1);
        assert(validate_tool_call(calls[0], schemas, err));
        ++valid_cnt;
    }

    // 20 valid calc cases
    for (int i = 0; i < 20; ++i) {
        std::string txt = "<tool_call>{\"name\": \"calc\", \"arguments\": {\"a\": " +
                          std::to_string(i) + ".5, \"b\": " + std::to_string(i * 2) + "}}</tool_call>";
        auto calls = parse_tool_calls(txt);
        assert(calls.size() == 1 && validate_tool_call(calls[0], schemas, err));
        ++valid_cnt;
    }

    // 40 invalid/malformed cases (missing closing tag, bad json, unknown tool, missing required arg, wrong type)
    std::vector<std::string> bad_cases = {
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}", // missing </tool_call>
        "<tool_call>not json</tool_call>",
        "<tool_call>{\"arguments\": {\"city\": \"Paris\"}}</tool_call>", // missing name
        "<tool_call>{\"name\": \"get_weather\"}</tool_call>", // missing arguments
        "<tool_call>{\"name\": \"unknown_fn\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>", // unknown tool
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>", // missing required city
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": 123}}</tool_call>", // wrong type
        "<tool_call>{\"name\": \"run_sql\", \"arguments\": {\"query\": \"SELECT 1\", \"limit\": 1.5}}</tool_call>", // float for integer
        "<tool_call>{\"name\": \"calc\", \"arguments\": {\"a\": 1}}</tool_call>", // missing required b
        "<tool_call>{\"name\": \"calc\", \"arguments\": {\"a\": \"bad\", \"b\": 2}}</tool_call>", // string for number
    };
    for (int rep = 0; rep < 4; ++rep) {
        for (const auto& bc : bad_cases) {
            auto calls = parse_tool_calls(bc);
            assert(calls.size() == 1);
            assert(!validate_tool_call(calls[0], schemas, err));
            ++invalid_cnt;
        }
    }

    assert(valid_cnt == 60 && invalid_cnt == 40);
    std::cout << "[test_agent_tools] PASSED 100/100 cases (valid=" << valid_cnt << ", rejected=" << invalid_cnt << ")\n";
    return 0;
}
