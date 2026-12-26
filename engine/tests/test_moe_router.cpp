#include "../core/moe/adapters/mixtral_router.hpp"
#include "../core/moe/adapters/qwen3_moe_router.hpp"
#include "../core/moe/routing/routing_normalizer.hpp"
#include "../core/moe/routing/topk_selector.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <source_location>
#include <string>
#include <vector>

using namespace bhrama::moe;

#define REQUIRE(condition) do { \
    if (!(condition)) { \
        std::cerr << "[FAIL] " << __FILE__ << ':' << __LINE__ << " condition: " #condition << '\n'; \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

static void require_near(float actual, float expected, float tolerance = 1.0e-5f,
                         const std::source_location location = std::source_location::current()) {
    if (!(std::isfinite(actual) && std::fabs(actual - expected) <= tolerance)) {
        std::cerr << "[FAIL] " << location.file_name() << ':' << location.line()
                  << ": expected " << expected << ", got " << actual
                  << ", tolerance " << tolerance << '\n';
        std::exit(EXIT_FAILURE);
    }
}

static MoEConfig qwen_config(std::size_t experts = 3, std::size_t top_k = 2,
                             std::size_t hidden = 2, bool normalize = true) {
    MoEConfig config;
    config.num_experts = experts;
    config.experts_per_token = top_k;
    config.hidden_size = hidden;
    config.scoring_method = RouterScoringMethod::Softmax;
    config.normalization = normalize ? RoutingNormalization::SelectedSum : RoutingNormalization::None;
    config.routing_scale = 1.0f;
    config.selection_policy = ExpertSelectionPolicy::TopK;
    config.architecture = bhrama::architecture::ModelArchitecture::Qwen3Moe;
    config.architecture_options = Qwen3MoeRoutingOptions{normalize};
    return config;
}

static MoEConfig mixtral_config(std::size_t experts = 3, std::size_t top_k = 2,
                                std::size_t hidden = 2) {
    MoEConfig config;
    config.num_experts = experts;
    config.experts_per_token = top_k;
    config.hidden_size = hidden;
    config.scoring_method = RouterScoringMethod::Softmax;
    config.normalization = RoutingNormalization::SelectedSum;
    config.routing_scale = 1.0f;
    config.selection_policy = ExpertSelectionPolicy::TopK;
    config.architecture = bhrama::architecture::ModelArchitecture::Mixtral;
    config.architecture_options = MixtralRoutingOptions{};
    return config;
}

static void test_configuration_validation() {
    std::string error;
    auto config = qwen_config();
    REQUIRE(validate_moe_config(config, error));
    REQUIRE(error.empty());

    auto invalid = config;
    invalid.num_experts = 0;
    REQUIRE(!validate_moe_config(invalid, error));
    REQUIRE(error.find("num_experts") != std::string::npos);

    invalid = config;
    invalid.experts_per_token = 0;
    REQUIRE(!validate_moe_config(invalid, error));
    invalid.experts_per_token = invalid.num_experts + 1;
    REQUIRE(!validate_moe_config(invalid, error));

    invalid = config;
    invalid.hidden_size = 0;
    REQUIRE(!validate_moe_config(invalid, error));
    invalid = config;
    invalid.routing_scale = 0.0f;
    REQUIRE(!validate_moe_config(invalid, error));
    invalid.routing_scale = std::numeric_limits<float>::infinity();
    REQUIRE(!validate_moe_config(invalid, error));

    invalid = config;
    invalid.selection_policy = static_cast<ExpertSelectionPolicy>(99);
    REQUIRE(!validate_moe_config(invalid, error));
    invalid = config;
    invalid.scoring_method = static_cast<RouterScoringMethod>(99);
    REQUIRE(!validate_moe_config(invalid, error));
    invalid = config;
    invalid.normalization = static_cast<RoutingNormalization>(99);
    REQUIRE(!validate_moe_config(invalid, error));
    invalid = config;
    invalid.architecture_options = std::monostate{};
    REQUIRE(!validate_moe_config(invalid, error));

    invalid = qwen_config(3, 2, 2, false);
    invalid.normalization = RoutingNormalization::SelectedSum;
    REQUIRE(!validate_moe_config(invalid, error));

    invalid = mixtral_config();
    REQUIRE(validate_moe_config(invalid, error));
    invalid.normalization = RoutingNormalization::None;
    REQUIRE(!validate_moe_config(invalid, error));
    invalid = config;
    invalid.architecture = bhrama::architecture::ModelArchitecture::DeepSeekV3;
    REQUIRE(!validate_moe_config(invalid, error));

    invalid = config;
    invalid.shared_expert = SharedExpertConfig{0, 8};
    REQUIRE(!validate_moe_config(invalid, error));
    invalid.shared_expert = SharedExpertConfig{1, 8};
    REQUIRE(validate_moe_config(invalid, error));
}

static void test_top_k() {
    std::string error;
    const std::vector<float> values{0.4f, 0.4f, 0.2f, -3.0f};
    std::vector<std::uint32_t> scratch(values.size());
    std::vector<std::uint32_t> ids(2);
    std::vector<float> scores(2);
    REQUIRE(select_top_k(values, 2, ids, scores, scratch, error));
    REQUIRE(ids[0] == 0 && ids[1] == 1); // Equal scores use lower index first.
    require_near(scores[0], 0.4f);
    require_near(scores[1], 0.4f);

    const std::vector<float> negative{-8.0f, -2.0f, -5.0f};
    scratch.resize(negative.size());
    ids.resize(1);
    scores.resize(1);
    REQUIRE(select_top_k(negative, 1, ids, scores, scratch, error));
    REQUIRE(ids[0] == 1);
    require_near(scores[0], -2.0f);

    ids.resize(3);
    scores.resize(3);
    scratch.resize(negative.size());
    REQUIRE(select_top_k(negative, negative.size(), ids, scores, scratch, error));
    REQUIRE(ids[0] == 1 && ids[1] == 2 && ids[2] == 0);

    REQUIRE(!select_top_k(values, 0, ids, scores, scratch, error));
    REQUIRE(!select_top_k(values, values.size() + 1, ids, scores, scratch, error));
    REQUIRE(!select_top_k(values, 2, std::span<std::uint32_t>(ids).first(1), scores, scratch, error));
    std::vector<std::uint32_t> short_scratch(1);
    REQUIRE(!select_top_k(values, 2, std::span<std::uint32_t>(ids).first(2),
                          std::span<float>(scores).first(2), short_scratch, error));
    const std::vector<float> nan_score{0.0f, std::numeric_limits<float>::quiet_NaN()};
    std::vector<std::uint32_t> nan_scratch(2), nan_ids(1);
    std::vector<float> nan_selected(1);
    REQUIRE(!select_top_k(nan_score, 1, nan_ids, nan_selected, nan_scratch, error));
}

static void test_projection_and_softmax() {
    const auto config = qwen_config();
    const std::vector<float> input{1.0f, 2.0f, -1.0f, 2.0f};
    const std::vector<float> weights{
        1.0f, 0.0f, // expert 0
        0.0f, 1.0f, // expert 1
        -1.0f, 1.0f // expert 2
    };
    const std::vector<float> input_before = input;
    const std::vector<float> weights_before = weights;
    RouterScores scores;
    std::string error;
    REQUIRE(calculate_router_scores(config, input, 2, weights, {}, scores, error));
    REQUIRE(scores.token_count == 2 && scores.expert_count == 3);
    REQUIRE(scores.logits.size() == 6 && scores.scores.size() == 6);
    require_near(scores.logits[0], 1.0f);
    require_near(scores.logits[1], 2.0f);
    require_near(scores.logits[2], 1.0f);
    require_near(scores.logits[3], -1.0f);
    require_near(scores.logits[4], 2.0f);
    require_near(scores.logits[5], 3.0f);
    require_near(scores.scores[0], 0.2119416f);
    require_near(scores.scores[1], 0.5761169f);
    require_near(scores.scores[2], 0.2119416f);
    require_near(scores.scores[3], 0.0132129f);
    require_near(scores.scores[4], 0.2653879f);
    require_near(scores.scores[5], 0.7213992f);
    REQUIRE(input == input_before && weights == weights_before);

    const std::vector<float> bias{0.0f, 1.0f, -1.0f};
    REQUIRE(calculate_router_scores(config, std::span<const float>(input).first(2), 1,
                                    weights, bias, scores, error));
    require_near(scores.logits[0], 1.0f);
    require_near(scores.logits[1], 3.0f);
    require_near(scores.logits[2], 0.0f);

    const std::vector<float> extreme{-1.0e30f, 0.0f, 1.0e30f};
    std::vector<float> stable(3);
    REQUIRE(apply_router_scoring(RouterScoringMethod::Softmax, extreme, stable, error));
    require_near(stable[0], 0.0f);
    require_near(stable[1], 0.0f);
    require_near(stable[2], 1.0f);
}

static void test_qwen3_and_mixtral_policies() {
    const std::vector<float> input{1.0f, 2.0f, -1.0f, 2.0f};
    const std::vector<float> weights{1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f};
    RoutingResult result;
    RoutingScratch scratch;
    std::string error;

    auto qwen = qwen_config(3, 2, 2, false);
    REQUIRE(Qwen3MoeRouter::route(qwen, input, 2, weights, {}, result, scratch, error));
    REQUIRE(result.token_offsets == std::vector<std::size_t>({0, 2, 4}));
    REQUIRE(result.expert_indices == std::vector<std::uint32_t>({1, 0, 2, 1}));
    require_near(result.selected_scores[0], 0.5761169f);
    require_near(result.selected_scores[1], 0.2119416f);
    require_near(result.routing_weights[0], 0.5761169f);
    require_near(result.routing_weights[1], 0.2119416f);
    require_near(result.routing_weights[0] + result.routing_weights[1], 0.7880585f);

    qwen = qwen_config(3, 2, 2, true);
    REQUIRE(Qwen3MoeRouter::route(qwen, input, 2, weights, {}, result, scratch, error));
    require_near(result.routing_weights[0], 0.7310586f);
    require_near(result.routing_weights[1], 0.2689414f);
    require_near(result.routing_weights[0] + result.routing_weights[1], 1.0f);
    require_near(result.routing_weights[2] + result.routing_weights[3], 1.0f);

    auto mixtral = mixtral_config(3, 2, 2);
    REQUIRE(MixtralRouter::route(mixtral, input, 2, weights, {}, result, scratch, error));
    require_near(result.routing_weights[0], 0.7310586f);
    require_near(result.routing_weights[1], 0.2689414f);
    require_near(result.routing_weights[2] + result.routing_weights[3], 1.0f);

    mixtral.routing_scale = 1.25f;
    REQUIRE(!MixtralRouter::route(mixtral, input, 2, weights, {}, result, scratch, error));
    mixtral = mixtral_config();
    REQUIRE(!MixtralRouter::route(mixtral, input, 1, weights, {}, result, scratch, error));

    qwen = qwen_config(3, 2, 2, false);
    qwen.scoring_method = RouterScoringMethod::Sigmoid;
    REQUIRE(!Qwen3MoeRouter::route(qwen, input, 2, weights, {}, result, scratch, error));
    qwen = qwen_config(3, 2, 2, false);
    REQUIRE(!Qwen3MoeRouter::route(qwen, input, 2, weights, std::vector<float>{0, 0, 0}, result, scratch, error));
    qwen.shared_expert = SharedExpertConfig{1, 4};
    REQUIRE(!Qwen3MoeRouter::route(qwen, input, 2, weights, {}, result, scratch, error));
}

static void test_sigmoid_scale_and_edge_cases() {
    auto config = qwen_config(3, 2, 1, false);
    config.scoring_method = RouterScoringMethod::Sigmoid;
    config.routing_scale = 2.0f;
    const std::vector<float> input{1.0f};
    const std::vector<float> weights{-1000.0f, 0.0f, 1000.0f};
    RoutingResult result;
    RoutingScratch scratch;
    std::string error;
    REQUIRE(route_moe(config, input, 1, weights, {}, result, scratch, error));
    require_near(result.router.scores[0], 0.0f);
    require_near(result.router.scores[1], 0.5f);
    require_near(result.router.scores[2], 1.0f);
    REQUIRE(result.expert_indices[0] == 2 && result.expert_indices[1] == 1);
    require_near(result.routing_weights[0], 2.0f);
    require_near(result.routing_weights[1], 1.0f);

    auto all_experts = qwen_config(3, 3, 1, false);
    const std::vector<float> tie_input{1.0f};
    const std::vector<float> tie_weights{2.0f, 2.0f, -1.0f};
    REQUIRE(Qwen3MoeRouter::route(all_experts, tie_input, 1, tie_weights, {}, result, scratch, error));
    REQUIRE(result.expert_indices == std::vector<std::uint32_t>({0, 1, 2}));

    auto one_expert = qwen_config(3, 1, 1, false);
    REQUIRE(Qwen3MoeRouter::route(one_expert, tie_input, 1, tie_weights, {}, result, scratch, error));
    REQUIRE(result.expert_indices.size() == 1 && result.expert_indices[0] == 0);

    std::vector<float> no_input;
    REQUIRE(Qwen3MoeRouter::route(one_expert, no_input, 0, tie_weights, {}, result, scratch, error));
    REQUIRE(result.token_count == 0 && result.expert_indices.empty());
    REQUIRE(result.token_offsets == std::vector<std::size_t>({0}));

    std::vector<float> output(2);
    REQUIRE(calculate_routing_weights(RoutingNormalization::SelectedSum, 3.0f,
                                      std::vector<float>{0.25f, 0.75f}, output, error));
    require_near(output[0], 0.75f);
    require_near(output[1], 2.25f);

    REQUIRE(!calculate_routing_weights(RoutingNormalization::SelectedSum, 1.0f,
                                       std::vector<float>{0.0f, 0.0f}, output, error));
}

static void test_invalid_inputs() {
    const auto config = qwen_config();
    const std::vector<float> input{1.0f, 2.0f};
    const std::vector<float> weights{1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f};
    RoutingResult result;
    RoutingScratch scratch;
    std::string error;

    REQUIRE(!calculate_router_scores(config, input, 2, weights, {}, result.router, error));
    REQUIRE(!calculate_router_scores(config, std::vector<float>{1.0f}, 1, weights, {}, result.router, error));
    REQUIRE(!calculate_router_scores(config, input, 1, weights, std::vector<float>{0.0f}, result.router, error));

    const std::vector<float> bad_input{std::numeric_limits<float>::quiet_NaN(), 0.0f};
    REQUIRE(!calculate_router_scores(config, bad_input, 1, weights, {}, result.router, error));
    const std::vector<float> bad_weights{1.0f, 0.0f, 0.0f, 1.0f,
                                         std::numeric_limits<float>::infinity(), 1.0f};
    REQUIRE(!calculate_router_scores(config, input, 1, bad_weights, {}, result.router, error));
}

static void test_decode_expert_partition() {
    auto config=qwen_config(128,8,2);
    std::vector<float> input{0.5f,-0.25f}, weights(256);
    for (size_t i=0; i<weights.size(); ++i) weights[i]=float(i%19)-9.f;
    RoutingResult serial, split;
    RoutingScratch scratch;
    std::string error;
    REQUIRE(route_moe(config,input,1,weights,{},serial,scratch,error));
    bool invoked=false;
    RouterRows ranges=[&](const auto& dot) {
        invoked=true;
        dot(73,128);
        dot(0,73);
    };
    REQUIRE(route_moe(config,input,1,weights,{},split,scratch,error,{},nullptr,ranges));
    REQUIRE(invoked && split.router.logits==serial.router.logits);
    REQUIRE(split.expert_indices==serial.expert_indices);
    REQUIRE(split.routing_weights==serial.routing_weights);
}

int main() {
    test_decode_expert_partition();
    test_configuration_validation();
    test_top_k();
    test_projection_and_softmax();
    test_qwen3_and_mixtral_policies();
    test_sigmoid_scale_and_edge_cases();
    test_invalid_inputs();
    std::cout << "[PASS] test_moe_router\n";
    return EXIT_SUCCESS;
}
