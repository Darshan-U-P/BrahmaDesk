#include "core/moe/moe_executor_cpu.hpp"
#include "core/moe/moe_router.hpp"
#include <cmath>
#include <iostream>
#include <limits>

using namespace bhrama::moe;
#define CHECK(c) do { if (!(c)) { std::cerr << __LINE__ << " failed: " #c " " << error << '\n'; return 1; } } while (false)

int main() {
    std::string error;
    MoEConfig cfg;
    cfg.architecture = bhrama::architecture::ModelArchitecture::Qwen3Moe;
    cfg.architecture_options = Qwen3MoeRoutingOptions{false};
    cfg.normalization = RoutingNormalization::None;
    cfg.num_experts = 4;
    cfg.hidden_size = 2;
    const float router[] = {1,0, 0,1, -1,0, 0,-10};
    const float x[] = {1,2, -2,1, 3,1};
    const float gate[] = {1,2, -1,0, 0,1};
    const float up[] = {2,0, 0,1, 1,-1};
    const float down[] = {1,0,2, 0,1,-1};
    const float alt[] = {0,1,0, -1,0,1};
    ExpertWeights experts[] = {{gate,up,down},{up,gate,alt},{gate,up,alt},{up,gate,down}};
    RoutingResult r;
    RoutingScratch rs;
    DispatchScratch ds;
    MoeDispatchPlan plan;
    ExpertScratch scratch;
    float y[6]{};
    double max_error = 0;
    auto run = [&] { return execute_experts_cpu(r,plan,experts,2,3,x,y,scratch,error); };
    for (auto k : {1,4,2}) {
        cfg.experts_per_token = k;
        CHECK(route_moe(cfg,x,3,router,{},r,rs,error));
        CHECK(build_dispatch_plan(r,plan,ds,error));
        const auto original = r.routing_weights;
        CHECK(run());
        CHECK(r.routing_weights == original);
        // Direct token-major FP64 calculation without the dispatch permutation.
        for (int t = 0; t < 3; ++t) {
            for (int d = 0; d < 2; ++d) {
                double ref = 0;
                for (int s = t*k; s < (t+1)*k; ++s) {
                    const auto& w = experts[r.expert_indices[s]];
                    for (int j = 0; j < 3; ++j) {
                        double g = 0, u = 0;
                        for (int h = 0; h < 2; ++h) {
                            g += double(x[2*t+h]) * w.gate[2*j+h];
                            u += double(x[2*t+h]) * w.up[2*j+h];
                        }
                        ref += r.routing_weights[s] * (g*u/(1+std::exp(-g))) * w.down[3*d+j];
                    }
                }
                const double diff = std::abs(ref-y[2*t+d]);
                CHECK(diff < 1e-5);
                if (diff > max_error) max_error = diff;
            }
        }
    }
    std::cout << "Maximum absolute error: " << max_error << '\n';
    const auto saved = plan;
    plan.route_slots[0] = plan.route_slots[1];
    CHECK(!run());
    plan = saved;
    experts[0].gate = {};
    CHECK(!run());
    experts[0].gate = gate;
    CHECK(!execute_experts_cpu(r,plan,experts,2,3,{},y,scratch,error));
    CHECK(!execute_experts_cpu(r,plan,experts,2,SIZE_MAX,x,y,scratch,error));
    float bad[] = {std::numeric_limits<float>::infinity(),2,3,4,5,6};
    CHECK(!execute_experts_cpu(r,plan,experts,2,3,bad,y,scratch,error));
    CHECK(route_moe(cfg,{},0,router,{},r,rs,error));
    CHECK(build_dispatch_plan(r,plan,ds,error));
    CHECK(execute_experts_cpu(r,plan,experts,2,3,{},{},scratch,error));
}
