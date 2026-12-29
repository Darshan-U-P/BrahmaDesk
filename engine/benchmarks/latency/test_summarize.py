from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from summarize import build_rows, compare_ids, parse_engine_log, percentile


class LatencySummaryTests(unittest.TestCase):
    def test_engine_log_parser_reads_native_token_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "engine-server.log"
            path.write_text(
                "startup line\n"
                "dense input=7 uncached=4 generated=8 prefill_s=0.5 ttft_s=0.7 decode_s=2.0\n"
                "interval_ms 100 200 300\n",
                encoding="utf-8",
            )

            rows = parse_engine_log(path)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["generated_tokens"], 8)
        self.assertEqual(rows[0]["prefill_s"], 0.5)
        self.assertEqual(rows[0]["interval_ms"], [100.0, 200.0, 300.0])
        self.assertEqual(percentile(rows[0]["interval_ms"], 0.95), 300.0)

    def test_build_rows_correlates_api_backend_and_engine_stages(self) -> None:
        results = [{
            "index": 0,
            "repeat": 1,
            "case": "hello",
            "status": "ok",
            "request_id": "request-1",
            "ttft_s": 0.09,
            "wall_s": 0.20,
            "arrivals": [0.09, 0.13, 0.16],
        }]
        engine = [{
            "ids": [11, 12, 13],
            "prefill_ms": 45.0,
            "first_ms": 80.0,
            "last_ms": 120.0,
            "hits": 3,
            "misses": 1,
            "evictions": 0,
            "prefetched": 2,
            "useful": 1,
            "expert_h2d": 1024,
            "prompt": {"attention": 10.0, "gpu_experts": 5.0},
            "decode": {"attention": 2.0, "gpu_experts": 3.0},
        }]
        native = [{
            "generated_tokens": 3,
            "decode_s": 0.04,
            "interval_ms": [20.0, 40.0],
        }]
        backend_events = [
            {"stage": "chat_context_ready", "request_id": "request-1", "ms": 10.0},
            {"stage": "dispatch", "request_id": "request-1", "ms": 12.0},
            {"stage": "engine_request_preflight", "request_id": "request-1", "ms": 2.0},
            {"stage": "request_setup", "request_id": "request-1", "ms": 3.0},
            {"stage": "first_upstream", "request_id": "request-1", "ms": 80.0},
            {"stage": "first_downstream", "request_id": "request-1", "ms": 92.0},
            {"stage": "request_complete", "request_id": "request-1", "ms": 170.0},
            {"stage": "persisted", "request_id": "request-1", "ms": 210.0},
        ]

        row = build_rows(results, engine, native, backend_events)[0]

        self.assertEqual(row["context_preparation_ms"], 10.0)
        self.assertEqual(row["engine_preflight_ms"], 2.0)
        self.assertEqual(row["engine_first_upstream_ms"], 80.0)
        self.assertEqual(row["api_first_downstream_ms"], 92.0)
        self.assertEqual(row["api_persisted_ms"], 210.0)
        self.assertEqual(row["expert_cache_hit_pct"], 75.0)
        self.assertEqual(row["decode_tokens_per_s"], 50.0)
        self.assertEqual(row["p95_token_interval_ms"], 40.0)
        self.assertEqual(row["generated_tokens"], 3)

    def test_compare_ids_reports_exact_matches(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            baseline = Path(temp) / "baseline"
            current = Path(temp) / "current"
            baseline.mkdir()
            current.mkdir()
            result = {"index": 0, "case": "hello"}
            engine_event = {"ids": [42, 17, 9], "prefill_ms": 10.0}
            (baseline / "results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
            (baseline / "engine.jsonl").write_text(json.dumps(engine_event) + "\n", encoding="utf-8")
            (current / "results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
            (current / "engine.jsonl").write_text(json.dumps(engine_event) + "\n", encoding="utf-8")

            row = build_rows(
                [result],
                [engine_event],
                [],
                [],
            )
            matches, mismatches, details = compare_ids(row, baseline)

        self.assertEqual(matches, 1)
        self.assertEqual(mismatches, 0)
        self.assertEqual(details, [])


if __name__ == "__main__":
    unittest.main()
