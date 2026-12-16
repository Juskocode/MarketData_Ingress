"""Offline corruption tests for the one-leg ledger audit. All inputs are synthetic."""

from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_month import CASES, HEADER, verify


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
            binance_ms=a,
            bybit_ms=b,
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
    start = 1693526400000000
    data = [
        [start, 25, 250, "Binance", "buy", "stale", 100, 99, 500, -0.01, 0.001194, -0.011194],
        [
            start + 10000000,
            25,
            250,
            "Bybit",
            "sell",
            "thin",
            100,
            98,
            1500,
            0.02,
            0.001188,
            0.018812,
        ],
        [start + 20000000, 25, 250, "Binance", "sell", "stale", 100, "", "", "", "", ""],
    ]
    first = days[0]
    first["signals"] = 3
    case = first["scenarios"][sorted(CASES).index((25, 250))]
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

    def verify(self):
        (self.out / "month.json").write_text(json.dumps(self.report))
        with (self.out / "ledgers" / "2023-09-01.csv").open("w", newline="") as file:
            csv.writer(file).writerows([HEADER, *self.rows])
        verify(self.out)

    def test_signed_prices_gains_losses_retries_and_pending(self):
        self.verify()

    def test_invalid_fills(self):
        self.original = deepcopy(self.rows)
        for row, col, wrong in [
            (0, 4, "sell"),
            (0, 8, 501),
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
