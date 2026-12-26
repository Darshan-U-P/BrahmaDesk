import json
import unittest
from pathlib import Path
from v263_analyze import check_config, check_workload, differences, validate
from v263_full_model_run import prompt_ids

class DecodeTraceTests(unittest.TestCase):
    def setUp(self):
        self.row = json.loads((Path(__file__).parent / "v261_2k_2g.json").read_text(encoding="utf-8"))
        self.ids = self.row["token_ids"]

    def test_stage_timing_off_requires_no_layer_profiles(self):
        off = dict(self.row, layer_profiles=[], stage_timing_scope="disabled", decode_layer_snapshots=[])
        validate(off, self.ids, require_layer_profiles=False)
        with self.assertRaises(ValueError):
            validate(self.row, self.ids, require_layer_profiles=False)
    def test_decode_snapshots_must_be_complete_and_ordered(self):
        snapshots = [{"step": s, "layer": l} for s in range(31) for l in range(48)]
        decode = dict(self.row, stage_timing_scope="decode", decode_layer_snapshots=snapshots)
        validate(decode, self.ids)
        with self.assertRaises(ValueError):
            validate(dict(decode, decode_layer_snapshots=snapshots[:-1]), self.ids)
        with self.assertRaises(ValueError):
            validate(dict(decode, decode_layer_snapshots=list(reversed(snapshots))), self.ids)

    def test_counters_are_differenced_per_layer(self):
        snapshots = [
            dict(step=0,layer=0,hits=6,attention_ms=2.0),
            dict(step=0,layer=1,hits=9,attention_ms=2.5),
            dict(step=1,layer=0,hits=12,attention_ms=8.0),
            dict(step=1,layer=1,hits=20,attention_ms=11.5)]
        steps = list(differences(snapshots))
        self.assertEqual([s["hits"] for s in steps],[6,9,6,11])
        self.assertEqual([s["attention_ms"] for s in steps],[2.,2.5,6.,9.])
        for bad in (0.,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                list(differences(snapshots+[dict(step=2,layer=1,hits=23,attention_ms=bad)]))

    def test_duplicate_expert_rejected(self):
        with self.assertRaises(ValueError):
            list(differences([dict(step=0,layer=0,route="0,1,2,3,4,5,6,6,")]))

    def test_reject_changed_schedule_or_mislabeled_decode(self):
        row = json.loads((Path(__file__).parent / "v262_final/run_01.json").read_text(encoding="utf-8"))
        check_config(row)
        for extra in (["--kv-block-size", "32"], ["--group-decode-experts"], ["--fused-moe-gate-up"]):
            with self.assertRaises(ValueError):
                check_config(dict(row, command=row["command"] + extra))
        with self.assertRaises(ValueError):
            check_config(dict(row, config=dict(row["config"], fast_logit_check=True)))

    def test_workload_isolation(self):
        repeat = prompt_ids("repeat",2048)
        validate(self.row,self.ids,expected_prompt=repeat)
        for probe in ("numbers","code"):
            ids = prompt_ids(probe,2048)
            self.assertEqual(len(ids),2048)
            with self.assertRaises(ValueError):
                validate(self.row,self.ids,expected_prompt=ids)

    def test_probes_must_match_their_own_control_and_routes(self):
        refs, routes = {"repeat":self.ids}, {}
        probe = dict(config={}, workload="code", token_ids=[3]*32,
                     decode_layer_snapshots=[dict(route="0,1,2,3,4,5,6,7,")])
        optimized = dict(probe, config={"group_decode_experts":True})
        with self.assertRaises(ValueError):
            check_workload(optimized, refs, routes)
        self.assertTrue(check_workload(probe, refs, routes))
        self.assertTrue(check_workload(optimized, refs, routes))
        with self.assertRaises(ValueError):
            check_workload(dict(optimized, token_ids=self.ids), refs, routes)
        with self.assertRaises(ValueError):
            check_workload(dict(optimized, decode_layer_snapshots=[dict(route="1,0,2,3,4,5,6,7,")]),
                           refs, routes)


if __name__ == "__main__":
    unittest.main()
