# 1.3 performance bottlenecks

The five-input full-mode run recorded 4.82 seconds inside the reader, 4.88 seconds waiting on reads, 2.39 seconds of CUDA copies and 1.08 seconds in projection events. Reader and waiter intervals overlap. The 2 GiB quick control uploaded 11.90 GiB, with 11,094 evictions. Reducing compulsory copies, cache churn and rereads takes priority over adding more speculative traffic.

The isolated Q6_K output projection took 1.256 ms per 1,024 rows on a single core. It expands 128 scalar codes per half block before SIMD arithmetic. Test vector unpacking against the same arithmetic order. The batch-eight CPU path dequantizes each row and then repeatedly reads it. Test reuse across multiple output columns. The CUDA gate GEMV time was comparable to the six-thread CPU time before accounting for any upload. An expert with missing weights may cost less to execute on CPU.

The CPU quick control delivered 32.90 GiB through the reader while only 0.14 GiB of disk reads were observed across the device. Investigate cached file access overhead, memory copies and redundant prediction. The gap does not measure physical SSD bandwidth.

The first 1,024 Q5_K attention output rows took over 30 ms on one core. This is the only attention projection here using the generic per-element half conversion loop. Optimize it before changing attention math. At 2 GiB, lookup took 401 ms and admission including eviction took 4,795 ms. Allocation alone took 591 ms. Reuse equal-size retired device buffers, index hits and limit eviction search. A result download, including outstanding GPU work, took 4,372 ms cumulatively. Measure again after changing admission.
