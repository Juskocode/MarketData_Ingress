"""Small offline probes isolate clock ordering, side conventions and leg risk."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper"))
from spread import AGE, Book, COOLDOWN, HOLD, Signals, US, select, simulate, simulate_ns, summarize

T = 100 * US


def book(*rows):
    # event offset, receipt offset, bid, ask, bid depth, ask depth
    return Book(*(np.array(col) + (T if i < 2 else 0) for i, col in enumerate(zip(*rows))))


def quote(t, bid, ask, bid_size=1, ask_size=1, lag=0):
    return t, t + lag, bid, ask, bid_size, ask_size


def sample(direction=1):
    return Signals(np.array([T]), np.array([direction]), np.array([100.0]), np.array([100.0]))


class TwoBooks(unittest.TestCase):
    def test_receipt_only_signals_and_execution_clock_sensitivity(self):
        a = book(quote(-20, 99, 100), quote(-10, 103, 104, lag=50))
        b = book(quote(-20, 101, 102))
        s, _ = select((a, b), np.array([T]))
        self.assertEqual(list(s.direction), [1])
        self.assertLess(simulate((a, b), s, (0, 0))["entry_bp"][0], 0)
        self.assertGreater(simulate((a, b), s, (0, 0), "receipt")["entry_bp"][0], 0)
        later, _ = select((a, b), np.array([T + 40]))
        self.assertEqual(list(later.direction), [-1])

    def test_cooldown_and_end_of_funding_interval(self):
        cuts = np.array([T, T + COOLDOWN - 1, T + COOLDOWN, 28800 * US - COOLDOWN, 28800 * US - 1])
        a, b = (book(*(quote(t - T, n, n + 1) for t in cuts)) for n in (99, 101))
        s, stats = select((a, b), cuts)
        self.assertEqual(list(s.when), [T, T + COOLDOWN])
        self.assertEqual(stats["qualified"], 3)

    def test_no_future_quote_stale_or_insufficient_size(self):
        a = book(quote(0, 99, 100), quote(AGE + 2, 99, 100, ask_size=0.001))
        b = book(quote(0, 101, 102), quote(AGE + 2, 101, 102))
        s, _ = select((a, b), np.array([T - 1, T + AGE + 1, T + AGE + 2]))
        self.assertEqual(len(s.when), 0)
        trial = simulate((a, b), s, (0, 0))
        self.assertIsNone(summarize(s, trial, trial)["net_bp"])

    def test_both_directions_charge_every_fill(self):
        cheap = book(quote(0, 99, 100), quote(HOLD, 102, 103))
        rich = book(quote(0, 104, 105), quote(HOLD, 101, 102))
        for books, side in (((cheap, rich), 1), ((rich, cheap), -1)):
            run = simulate(books, sample(side), (0, 0))
            self.assertAlmostEqual(run["gross_bp"][0], 400)
            self.assertAlmostEqual(run["net_bp"][0], 400 - 6 * (100 + 104 + 102 + 102) / 100)
            self.assertTrue(run["paired"][0])

    def test_only_one_leg_fills_then_unwinds_after_ack(self):
        a = book(quote(0, 99, 100), quote(600_000, 98, 99))
        b = book(quote(0, 101, 102), quote(200_000, 101, 102, bid_size=0.001))
        s = sample()
        trial = simulate((a, b), s, (100, 250))
        self.assertTrue(trial["orphan"][0])
        self.assertAlmostEqual(trial["net_bp"][0], -200 - 6 * 1.98)
        totals = summarize(s, trial, trial)
        self.assertEqual(totals["closed"], 0)
        self.assertIsNone(totals["net_bp"])
        self.assertLess(totals["recovered_orphan_usdt"], 0)

    def test_retry_or_unresolved_never_books_a_phantom_exit(self):
        a = book(quote(0, 99, 100), quote(HOLD, 102, 103, bid_size=0.001))
        b = book(quote(0, 104, 105), quote(HOLD, 101, 102))
        trial = simulate((a, b), sample(), (0, 0))
        self.assertTrue(trial["unresolved"][0])
        self.assertTrue(np.isnan(trial["net_bp"][0]))
        self.assertEqual(summarize(sample(), trial, trial)["unresolved_pairs"], 1)
        recovered = book(quote(0, 99, 100), quote(HOLD + 250_000, 100, 101))
        trial = simulate((recovered, b), sample(), (0, 0))
        self.assertFalse(trial["unresolved"][0])
        self.assertTrue(trial["retried"][0])
        self.assertAlmostEqual(trial["gross_bp"][0], 200)

    def test_each_leg_arrives_on_its_own_clock(self):
        a = book(quote(0, 99, 100), quote(100_000, 99, 101), quote(HOLD + 250_000, 103, 104))
        b = book(quote(0, 104, 105), quote(100_000, 102, 103), quote(HOLD + 500_000, 101, 102))
        trial = simulate((a, b), sample(), (0, 250))
        self.assertAlmostEqual(trial["entry_bp"][0], 200)
        self.assertAlmostEqual(trial["gross_bp"][0], 300)

    def test_invalid_latency_and_clock(self):
        for delays, clock in [((-1, 2), "event"), ((1, 1001), "receipt"), ((0, 0), "receive")]:
            with self.assertRaises(ValueError):
                simulate([], sample(), delays, clock)

    def test_exact_ns_at_real_epoch_age_boundary(self):
        # At this epoch a floating-point timestamp would round away 10 ns.
        t = 1_693_526_400_000_000
        s = Signals(np.array([t]), np.array([1]), np.array([100.0]), np.array([100.0]))

        def at_epoch(*rows):
            return book(*(quote(t - T + offset, bid, ask) for offset, bid, ask in rows))

        a = at_epoch((0, 99, 100), (250_000, 98, 99))
        b = at_epoch((-AGE, 101, 102))
        zero = simulate_ns((a, b), s, (0, 0))
        self.assertTrue(zero["paired"][0])
        for ns in (1, 10, 100, 1_000, 100_000):
            r = simulate_ns((a, b), s, (10, ns))
            self.assertTrue(r["orphan"][0])
            self.assertEqual(r["entry_status"][1][0], "stale")
            self.assertEqual(r["exposure_ns"][0][0], 250_000_000 + max(10, ns))
            self.assertEqual(r["exit_prices"][0][0], 98)

    def test_never_peek_at_next_recorded_quote(self):
        a = book(quote(0, 99, 100), quote(1, 100, 101))
        b = book(quote(0, 103, 104))
        for ns, price in [(10, 100), (100, 100), (999, 100), (1000, 101)]:
            r = simulate_ns((a, b), sample(), (ns, 0))
            self.assertEqual(r["entry_prices"][0][0], price)

    def test_exact_retry_beyond_signed_int32(self):
        a = book(quote(1_000_000, 99, 100), quote(3_250_000, 98, 99))
        b = book(quote(0, 103, 104, bid_size=0.001))
        r = simulate_ns((a, b), sample(), (1_000_000_000, 10))
        self.assertEqual(r["exposure_ns"][0][0], 2_250_000_000)
        self.assertEqual(r["exposure_ns"][1][0], -1)
        for bad in (1.1, 10.0, False, -1, 1_000_000_001):
            with self.assertRaises(ValueError):
                simulate_ns((a, b), sample(), (bad, 0))


if __name__ == "__main__":
    unittest.main()
