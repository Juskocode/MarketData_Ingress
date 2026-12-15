"""Offline checks for the bounded minute observer."""

import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper"))
import forward
from engine import Bar, MINUTE

START = 200 * MINUTE


def candle(t):
    return [t, "100", "101", "99", "100", "7", t + MINUTE - 1]


class ForwardTests(unittest.TestCase):
    def test_require_rollover_without_trading_current_candle(self):
        done, current = candle(START - MINUTE), candle(START)
        current[4] = "101"
        bybit = {
            "retCode": 0,
            "result": {"symbol": "BTCUSDT", "category": "linear", "list": [current, done]},
        }
        for venue, response in (("Binance", [done, current]), ("Bybit", bybit)):
            bars = forward.closed_rows(venue, response, START, 1)
            self.assertEqual(bars, [Bar(START - MINUTE, 100, 101, 99, 100, 7)])

    def test_invalid_inputs_stop_the_session(self):
        done, current = candle(START - MINUTE), candle(START)
        bad_price = candle(START - MINUTE)
        bad_price[4] = "nan"
        for rows in (
            [done],
            [done, done],
            [done, [START]],
            [current, done],
            [bad_price, current],
            [candle(START - 2 * MINUTE), current],
        ):
            with self.assertRaises(ValueError):
                forward.closed_rows("Binance", rows, START, 1)

    def test_funding_boundary_rejected_before_fetch(self):
        with patch.object(forward, "now", return_value=forward.FUNDING - 2 * MINUTE), patch.object(
            forward, "observe"
        ) as fetch:
            with self.assertRaisesRegex(ValueError, "funding"):
                forward.run(2, io.StringIO())
            fetch.assert_not_called()

    def test_warmup_then_signal_then_entry_and_no_forced_close(self):
        def observe(cutoff, count):
            if cutoff == START:
                self.assertEqual(count, 120)
                bars = [Bar(t, 100, 101, 99, 100, 7) for t in range(START - 120 * MINUTE, START, MINUTE)]
            else:
                self.assertEqual(count, 1)
                bars = [Bar(cutoff - MINUTE, 102, 102, 102, 102, 7)]
            return {venue: (cutoff + 3000, bars) for venue in forward.URLS}

        output = io.StringIO()
        with patch.object(forward, "now", return_value=START), patch.object(
            forward.time, "sleep"
        ), patch.object(forward, "observe", side_effect=observe):
            forward.run(2, output)
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(events), 4)
        for venue in forward.URLS:
            signal, entry = [e["row"] for e in events if e["venue"] == venue]
            self.assertEqual((signal["t"], signal["signal"], signal["fills"]), (START, 1, []))
            self.assertEqual((entry["t"], entry["position"]), (START + MINUTE, 1))
            self.assertEqual([f["event"] for f in entry["fills"]], ["entry"])


if __name__ == "__main__":
    unittest.main()
