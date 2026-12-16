import json
import math
import tempfile
import unittest
from pathlib import Path

from conformal_gate import Gate, calibrate
from conformal_gate.cli import main


class WeightedGateTests(unittest.TestCase):
    def test_roundtrip_and_equal_weights(self):
        records = [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)]
        legacy = calibrate(records)
        self.assertEqual(legacy.to_dict()["format"], "conformal-gate/1")
        self.assertEqual(Gate.from_dict(legacy.to_dict()).to_dict(), legacy.to_dict())
        mondrian = calibrate([{"probs": {"A": .9, "B": .1}, "label": "A"}] * 20,
                             class_conditional=True)
        self.assertEqual(Gate.from_dict(mondrian.to_dict()).to_dict(), mondrian.to_dict())
        weighted = calibrate(records, weighted=True)
        loaded = Gate.from_dict(json.loads(json.dumps(weighted.to_dict(), allow_nan=False)))
        self.assertEqual(loaded.to_dict()["format"], "conformal-gate/3")
        self.assertEqual(loaded.threshold(1), legacy.qhat)
        self.assertEqual(loaded.decide_record({"score": .9, "weight": 1}),
                         weighted.decide_record({"score": .9, "weight": 1}))
        self.assertEqual(loaded.decide_record({"score": .9, "weight": 1000})["decision"], "abstain")
        with self.assertRaises(ValueError):
            loaded.decide_record({"score": .9})
        with self.assertRaises(ValueError):
            calibrate(records, weighted=True, class_conditional=True)

    def test_zero_calibration_weights_and_missing_weights(self):
        gate = calibrate([{"score": .9, "correct": True, "weight": 0},
                          {"score": .8, "correct": True, "weight": 1}], weighted=True)
        self.assertEqual(gate.calibration_stats, {})
        with self.assertRaises(ValueError):
            calibrate([{"score": .9, "correct": True}], weighted=True)

    def test_cli_weighted_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "cal.csv"
            gate = Path(tmp) / "gate.json"
            data.write_text("score,correct,weight\n" + ".9,true,1\n" * 20, encoding="utf-8")
            self.assertEqual(main(["calibrate", str(data), "--weighted", "--out", str(gate)]), 0)
            self.assertEqual(main(["decide", "--gate", str(gate), "--score", ".99", "--weight", "1"]), 0)
            self.assertEqual(main(["decide", "--gate", str(gate), "--score", ".99"]), 1)
