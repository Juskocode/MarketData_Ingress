"""Deterministic paper-account invariants with no network or order access."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper"))
from engine import Bar, MINUTE, Paper


def candle(i, op=100, high=101, low=99, close=100):
    return Bar(i * MINUTE, op, high, low, close, 1)


def ready():
    account = Paper()
    for i in range(120):
        account.warm(candle(i))
    return account


class AccountTests(unittest.TestCase):
    def test_strict_close_and_lookback(self):
        p = ready()
        self.assertEqual(p.step(candle(120, high=103, close=101))["signal"], 0)
        self.assertEqual(p.step(candle(121, high=103, close=102))["signal"], 0)
        self.assertEqual(p.step(candle(122, high=105, close=104))["signal"], 1)

    def test_next_open_long_mark_and_funding(self):
        p = ready()
        s = p.step(candle(120, high=102, close=102))
        self.assertEqual((s["signal"], s["position"], s["fills"]), (1, 0, []))
        entry = p.step(candle(121, 105, 107, 105, 106), (0.0001, 100))
        self.assertEqual(entry["fills"][0]["price"], 105)
        self.assertEqual(entry["funding"], 0)
        self.assertAlmostEqual(entry["gross"], 200 / 105)
        self.assertAlmostEqual(entry["net"], 200 / 105 - 0.12)
        carry = p.step(candle(122, 106, 107, 105, 106), (0.0001, 105))
        self.assertAlmostEqual(carry["funding"], 0.02)
        self.assertEqual(p.trades, [])
        self.assertEqual(carry["position"], 1)

    def test_stop_on_entry_and_no_reversal_at_same_open(self):
        p = ready()
        p.step(candle(120, high=102, close=102))
        result = p.step(candle(121, 100, 103, 95, 98))
        self.assertEqual([f["event"] for f in result["fills"]], ["entry", "exit"])
        self.assertEqual(result["position"], 0)
        self.assertEqual(result["signal"], -1)
        self.assertAlmostEqual(result["gross"], -1)
        self.assertAlmostEqual(result["net"], -1 - 200 * 0.0006 - 199 * 0.0008)
        self.assertAlmostEqual(p.trades[0]["net"], result["net"])

    def test_short_gap_stop_and_funding_credit(self):
        p = ready()
        p.step(candle(120, low=98, close=98))
        p.step(candle(121, 100, 100, 99, 99))
        result = p.step(candle(122, 102, 102, 98, 101), (0.0001, 100))
        self.assertEqual(result["fills"][0]["exit"], 102)
        self.assertEqual(result["gross"], -4)
        self.assertAlmostEqual(result["funding"], -0.02)
        self.assertAlmostEqual(p.trades[0]["funding"], -0.02)
        self.assertAlmostEqual(result["slip"], 0.02 + 204 * 0.0003)

    def test_opposite_channel_closes_instead_of_flipping(self):
        p = ready()
        p.step(candle(120, high=102, close=102))
        p.step(candle(121, 102, 105, 102, 105))
        for i in range(122, 182):
            p.step(candle(i, 105, 106, 104, 105))
        self.assertEqual(p.step(candle(182, 105, 105, 103, 103))["signal"], -1)
        result = p.step(candle(183, 104, 105, 99, 104), (0.0001, 102))
        self.assertEqual((len(result["fills"]), result["position"]), (1, 0))
        self.assertEqual(p.trades[0]["reason"], "Channel")
        self.assertAlmostEqual(result["gross"], 400 / 102)
        self.assertAlmostEqual(result["funding"], 0.02)

    def test_reject_bad_inputs_before_advancing(self):
        p = ready()
        for bad in (
            candle(119),
            candle(121),
            candle(120, high=float("inf")),
            candle(120, close=98),
            Bar(1, 100, 101, 99, 100, 1),
            candle(120, low=0),
        ):
            with self.assertRaises(ValueError):
                p.step(bad)
        with self.assertRaises(ValueError):
            p.step(candle(120), (float("nan"), 100))
        self.assertEqual(p.step(candle(120))["net"], 0)
        with self.assertRaises(ValueError):
            p.warm(candle(121))


if __name__ == "__main__":
    unittest.main()
