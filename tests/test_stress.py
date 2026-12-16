"""Small deterministic tests for time attribution and delayed market actions."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper"))
from engine import Bar, MINUTE, Paper
from stress import FIELDS, reprice, window


def bar(n, price):
    return Bar(n * MINUTE, price, price, price, price, 1)


def ready(delay=2):
    account = Paper(delay_bars=delay)
    for n in range(120):
        account.warm(bar(n, 100))
    return account


class StressTests(unittest.TestCase):
    def test_validate_delay(self):
        for bad in (-1, True, 1.5, "1"):
            with self.assertRaises(ValueError):
                Paper(delay_bars=bad)

    def test_delay_ignores_intervening_breakouts(self):
        p = ready()
        rows = [p.step(bar(i, price)) for i, price in enumerate([101, 98, 102, 103], 120)]
        self.assertEqual([r["signal"] for r in rows], [1, 0, 0, 0])
        self.assertEqual([r["position"] for r in rows], [0, 0, 0, 1])
        self.assertEqual(p.current["signal"], 120 * MINUTE)
        self.assertEqual(p.entry, 103)

    def test_exit_delay_and_carry(self):
        p = ready()
        for i in range(120, 185):
            p.step(bar(i, 101))
        self.assertEqual(p.step(bar(185, 100.9))["signal"], -1)
        p.step(bar(186, 100.8), (0.0001, 101))
        self.assertEqual(p.step(bar(187, 100.8))["position"], 1)
        result = p.step(bar(188, 100.7), (0.0001, 101))
        self.assertEqual(result["position"], 0)
        self.assertEqual(p.trades[0]["reason"], "Channel")
        self.assertAlmostEqual(result["funding"], 0.04)

    def test_stop_cancels_pending_exit(self):
        p = ready()
        for i in range(120, 185):
            p.step(bar(i, 101))
        self.assertEqual(p.step(bar(185, 100.9))["signal"], -1)
        self.assertEqual(p.step(bar(186, 100))["fills"][0]["reason"], "Stop")
        for i in (187, 188):
            self.assertEqual(p.step(bar(i, 100))["position"], 0)
        self.assertEqual(p.pending, 0)
        self.assertIsNone(p.due)

    def test_window_position_is_carried_and_costs_are_separate(self):
        p = ready(0)
        p.step(bar(120, 101))
        rows = [p.step(bar(121, 102)), p.step(bar(122, 103), (0.0001, 102))]
        first, second = window(rows, 0, 1), window(rows, 1, 2)
        self.assertEqual(second["start_position"], 1)
        self.assertAlmostEqual(second["net"], 200 / 102 - 0.02)
        for key in FIELDS:
            self.assertAlmostEqual(first[key] + second[key], rows[-1][key])
        self.assertAlmostEqual(reprice(rows, 0, 0)["net"], 200 / 102 - 0.02)
        self.assertAlmostEqual(reprice(rows, 5, 1)["max_drawdown"], 0.12)

    def test_stop_surcharge_survives_base_cost_removal(self):
        p = ready(0)
        p.step(bar(120, 101))
        rows = [p.step(Bar(121 * MINUTE, 100, 100, 99, 99, 1))]
        self.assertAlmostEqual(reprice(rows, 0, 0)["net"], -1 - 199 * 0.0002)


if __name__ == "__main__":
    unittest.main()
