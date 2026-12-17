# Phase 14 Step 4 CPU expert executor

[execute_experts_cpu](../../core/moe/moe_executor_cpu.hpp) accepts the Step 2 routing result, the Step 3 plan, one non-owning ExpertWeights per expert, hidden and intermediate widths D and F, input and output spans of shape [T,D], reusable ExpertScratch and an error string. All data is contiguous row-major FP32. Keep the weight spans alive throughout the call and use separate scratch for concurrent calls. Consume outputs only on success.

The executor checks the complete dispatch mapping, dimensions and span lengths before computing. The caller supplies gate and up matrices [F,D] and down [D,F]. For each assigned token x, it evaluates down(SiLU(gate(x)) * up(x)), stores the result at the original route slot and sums weighted rows in token-major slot order. Empty groups perform no projections. Weights are used as supplied. Non-finite projection or output values fail the call.

Scratch holds F activation floats and T*K*D route floats. Plan validation also uses E temporary cursors. Time scales as O(E + T*K*D*F). This scalar reference is intended for bounded tiles. It has no checkpoint binding, quantized or CUDA expert kernels, shared branch, bias, residual or model integration.

[The regression](../../tests/test_moe_expert_cpu.cpp) runs the router and dispatcher with three tokens, four experts, D=2, F=3 and K=1,4,2. It compares against direct FP64 token-major evaluation with the same routing weights. Maximum absolute error was 8.35223e-7 against a 1e-5 threshold. It also exercises invalid slots, spans, overflow, non-finite input, scratch reuse and an empty batch. Both builds run this test on CPU.

Before integration, establish a real checkpoint tensor layout and separate quantization tolerances, then validate full-layer numerical parity. No throughput or model compatibility claim follows from these synthetic tests.
