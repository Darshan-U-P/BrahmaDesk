"""Regression checks for the 2K benchmark. No model or GPU needed."""
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from run_limit import MAX_SECONDS, run_engine
from v262_analyze import validate

HERE = Path(__file__).resolve().parent


class DeadlineTests(unittest.TestCase):
    def test_reject_over_budget_before_launch(self):
        self.assertEqual(MAX_SECONDS, 120)
        for timeout in (0, 121):
            with self.assertRaises(ValueError):
                run_engine([], None, 32, timeout)
        for args in (["v262_repeat.py"], ["full_model_run.py", "2048", "adaptive", "--output", "unused.json"]):
            result = subprocess.run([sys.executable, str(HERE / args[0]), *args[1:], "--timeout", "121"],
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2)
            self.assertIn("--timeout" if len(args) == 1 else "timeout must", result.stderr)

    def test_watchdog_interrupts_during_blocked_sampling(self):
        # Simulate a slow GPU sampler. The engine must be gone before the
        # sampler releases control back to the regular polling loop.
        launch = subprocess.Popen
        children = []
        def capture(*args, **kwargs):
            children.append(launch(*args, **kwargs))
            return children[-1]

        class Monitor:
            saw_exit = False
            def sample(self, pid):
                time.sleep(1.75)
                self.saw_exit = children[0].poll() is not None
                return {}

        monitor = Monitor()
        with patch("subprocess.Popen", side_effect=capture):
            row = run_engine([sys.executable, "-c", "import time; time.sleep(5)"], monitor, 32, 1)
        self.assertTrue(monitor.saw_exit)
        self.assertEqual(row["issue"], "timeout")
        self.assertNotEqual(row["exit_code"], 0)


class TraceTests(unittest.TestCase):
    def test_fail_closed(self):
        row = json.loads((HERE / "v261_2k_2g.json").read_text(encoding="utf-8"))
        ids = row["token_ids"]
        validate(row, ids)
        for change in (dict(actual_prefill_tokens=2047), dict(token_ids=ids[:-1]+[-1]),
                       dict(wall_s=row["config"]["timeout_s"] + .1), dict(stderr=""),
                       dict(layer_profiles=[row["layer_profiles"][0]] * 48),
                       dict(token_intervals_ms=[1.0]*31), dict(layer_profiles=row["layer_profiles"][:-1]),
                       dict(stderr=row["stderr"].replace(" input_ids 840 ", " input_ids 841 ", 1))):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                validate({**row, **change}, ids)


if __name__ == "__main__":
    unittest.main()
