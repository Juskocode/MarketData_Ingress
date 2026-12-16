"""Offline corruption tests for the one-leg ledger audit. All inputs are synthetic."""

from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_month import CASES, HEADER, decode, verify


def book(n=0, pending=0, gross=0, cost=0, net=0):
    return dict(
        orphans=n, unresolved_orphans=pending, gross_usdt=gross, cost_usdt=cost, net_usdt=net
    )


def fixture(out):
    ledgers = out / "ledgers"
    ledgers.mkdir()
    zero = [
        dict(
            book(),
            binance_ns=a,
            bybit_ns=b,
            losses=0,
            loss_usdt=0,
            gain_usdt=0,
            worst_usdt=None,
            by_venue={"Binance": book(), "Bybit": book()},
        )
        for a, b in sorted(CASES)
    ]
    days = []
    for day in (f"2023-09-{i:02}" for i in range(1, 31)):
        days.append(dict(day=day, signals=0, scenarios=deepcopy(zero)))
        with (ledgers / f"{day}.csv").open("w", newline="") as file:
            csv.writer(file).writerow(HEADER)
    start = 1_693_526_400_000_000
    data = [
        [
            start,
            10,
            100,
            "Binance",
            "buy",
            "stale",
            100,
            99,
            250_000_100,
            -0.01,
            0.001194,
            -0.011194,
        ],
        [
            start + 10_000_000,
            10,
            100,
            "Bybit",
            "sell",
            "thin",
            100,
            98,
            1_250_000_100,
            0.02,
            0.001188,
            0.018812,
        ],
        [start + 20_000_000, 10, 100, "Binance", "sell", "stale", 100, "", "", "", "", ""],
    ]
    first = days[0]
    first["signals"] = 3
    case = first["scenarios"][sorted(CASES).index((10, 100))]
    case.update(
        book(3, 1, 0.01, 0.002382, 0.007618),
        losses=1,
        loss_usdt=-0.011194,
        gain_usdt=0.018812,
        worst_usdt=-0.011194,
        by_venue={
            "Binance": book(2, 1, -0.01, 0.001194, -0.011194),
            "Bybit": book(1, 0, 0.02, 0.001188, 0.018812),
        },
    )
    return dict(month="2023-09", days=days, scenarios=deepcopy(first["scenarios"])), data


class MonthAudit(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.report, self.rows = fixture(self.out)

    def verify(self, header=HEADER):
        (self.out / "month.json").write_text(json.dumps(self.report))
        with (self.out / "ledgers" / "2023-09-01.csv").open("w", newline="") as file:
            csv.writer(file).writerows([header, *self.rows])
        verify(self.out)

    def test_signed_prices_gains_losses_retries_and_pending(self):
        self.verify()

    def test_all_delay_pairs_and_retries_including_64_bit_exposure(self):
        delays = {10**power for power in range(1, 10)} | {0, 25_000_000, 250_000_000, 500_000_000}
        self.assertEqual(CASES, {(a, b) for a in delays for b in delays})
        row = dict(zip(HEADER, map(str, self.rows[0])))
        for pair in CASES:
            for retry in range(5):
                row["exposure_ns"] = str(max(pair) + (1 + retry) * 250_000_000)
                decode(row, pair)

    def test_old_ledger_schema(self):
        with self.assertRaisesRegex(ValueError, "ledger schema"):
            self.verify([name.replace("_ns", "_ms") for name in HEADER])

    def test_old_or_fractional_summary_delays(self):
        first = self.report["days"][0]["scenarios"][0]
        first["binance_ns"] = 0.0  # Numerically equal to zero, but not an integer token.
        with self.assertRaisesRegex(ValueError, "unknown or repeated delay"):
            self.verify()
        first["binance_ns"] = 0
        first["binance_ms"] = first.pop("binance_ns")
        first["bybit_ms"] = first.pop("bybit_ns")
        with self.assertRaisesRegex(ValueError, "unknown or repeated delay"):
            self.verify()

    def test_invalid_fills(self):
        self.original = deepcopy(self.rows)
        for row, col, wrong in [
            (0, 4, "sell"),
            (0, 1, "10.5"),
            (0, 2, "100.0"),
            (0, 8, 250_000_099),
            (0, 8, "250000100.5"),
            (0, 8, "250000100.0"),
            (1, 8, 1_500_000_100),
            (0, 9, 0.01),
            (0, 10, 0.001195),
            (0, 11, "NaN"),
            (2, 11, 0),
        ]:
            with self.subTest(row=row, col=col), self.assertRaises(ValueError):
                self.rows[row][col] = wrong
                try:
                    self.verify()
                finally:
                    self.rows[row][col] = self.original[row][col]

    def test_duplicate_attempt(self):
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.verify()

    def test_missing_case(self):
        self.report["days"][1]["scenarios"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete delay grid"):
            self.verify()

    def test_monthly_tamper(self):
        self.report["scenarios"][0]["by_venue"]["Binance"]["orphans"] = 7
        with self.assertRaisesRegex(ValueError, "orphans"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
