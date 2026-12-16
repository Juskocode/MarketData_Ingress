"""Small synthetic cases for the calendar replay plus checks on the bundled statistics."""

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

PAPER = Path(__file__).resolve().parents[1] / "tools" / "paper"
sys.path.insert(0, str(PAPER))
from month import CASES, DTYPE, aggregate, pool, recoveries
from month_books import BINANCE_FIELDS, DAY_MS, MONTHS, archive, calendar, changes, read_binance
from month_view import coverage
from spread import simulate_ns
from test_spread import book, quote, sample


def feed(*rows):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ticks.zip"
        with ZipFile(path, "w") as z:
            z.writestr("ticks.csv", "\n".join([",".join(BINANCE_FIELDS), *rows]))
        return read_binance(path, 0)


class MonthTests(unittest.TestCase):
    def test_last_per_millisecond_and_no_refresh_on_duplicate(self):
        table, stats = feed(
            "1,100,1,101,2,1,2",
            "2,100,1,101,4,2,2",
            "3,100,1,101,4,400,400",
            "4,100,3,101,4,86399999,86399999",
            "5,100,2,101,4,86400000,86400000",
        )
        b = changes(table, stats, 0)
        self.assertEqual(list(b.event), [2000, (DAY_MS - 1) * 1000])
        self.assertEqual(b.ask_size[0], 4)
        self.assertEqual(stats["spill"], 1)
        self.assertEqual(
            list(b.asof(np.array([26999, 27000, 400000]), "receipt")[1]), [False, True, False]
        )
        self.assertEqual(stats["gaps_over_minute"], [[400, DAY_MS - 1]])

    def test_invalid_archive_or_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "Bybit-01.zip").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                archive(Path(tmp), "2023-07-01", "Bybit", True)
        for row in [
            "2,100,1,101,1,2,2",
            "3,101,1,101,1,2,2",
            "3,100,1,101,1,6,5",
            "3,100,0,101,1,2,2",
            "3,100,1,101,1,1,1",
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                feed("2,100,1,101,1,2,2", row)

    def test_recovery_after_retry_and_unknown_close(self):
        for recovered in [True, False]:
            # A fills at 25ms, B misses at 250ms. First recovery at 525ms fails.
            a = book(quote(0, 99, 100), quote(775000, 98, 99, bid_size=1 if recovered else 0.001))
            b = book(quote(0, 101, 102), quote(250000, 101, 102, bid_size=0.001))
            case = (25_000_000, 250_000_000)
            ledger = io.StringIO()
            run = simulate_ns((a, b), sample(), case)
            rows = recoveries(sample(), run, case, csv.writer(ledger))
            r = aggregate(case, rows, 0, 0, 0, monthly=True)
            self.assertEqual((r["orphans"], r["unresolved_orphans"]), (1, int(not recovered)))
            self.assertEqual(r["by_venue"]["Binance"]["orphans"], 1)
            if recovered:
                self.assertEqual((r["retries"], r["mean_ns"]), (1, 750_000_000))
                self.assertAlmostEqual(r["net_usdt"], -0.02 - 0.0006 * 1.98)
                self.assertAlmostEqual(r["costs"][0]["worst_usdt"], -0.02)
            else:
                self.assertIsNone(r["worst_usdt"])
                self.assertEqual(next(csv.reader(io.StringIO(ledger.getvalue())))[7:], [""] * 5)

    def test_stitch_and_refuse_partial_calendar(self):
        inputs = [
            dict(health={"Binance": dict(messages=1, changes=1, gaps_over_minute=[gap])})
            for gap in [[1, DAY_MS], [DAY_MS, DAY_MS + 200000]]
        ]
        self.assertEqual(coverage(inputs, "Binance")["holes"], [[1, DAY_MS + 200000]])
        with self.assertRaisesRegex(ValueError, "complete calendar"):
            pool("2023-09", [({"day": "2023-09-01"}, [])])
        self.assertIsNone(aggregate((0, 0), np.empty(0, dtype=DTYPE), 0, 1, 0)["worst_usdt"])

    def test_public_months(self):
        for month in MONTHS:
            pins = (PAPER / f"{month}.sha256").read_text().splitlines()
            self.assertEqual(
                {line.split()[1] for line in pins},
                {f"{v}-{d[-2:]}.zip" for d in calendar(month) for v in ("Binance", "Bybit")},
            )
            m = json.loads((PAPER / "results" / f"{month}.json").read_bytes())
            self.assertEqual(tuple(m["dates"]), calendar(month))
            self.assertEqual(m["phase_ms"], 0)
            self.assertEqual(sum(m["attempts"]), m["signals"])
            self.assertEqual(
                [(r["binance_ns"], r["bybit_ns"]) for r in m["scenarios"]], list(CASES)
            )
            for r in m["scenarios"]:
                self.assertEqual(len(r["daily"]), len(m["dates"]))
                for i, key in enumerate(m["daily_fields"]):
                    self.assertAlmostEqual(sum(d[i] for d in r["daily"]), r[key], places=7)
                for d, n in zip(r["daily"], m["attempts"]):
                    self.assertEqual(d[0] + d[5] + d[6], n)
                for c in r["costs"]:
                    self.assertAlmostEqual(
                        r["gross_usdt"] - r["cost_usdt"] * c["bp"] / 6,
                        c["loss_usdt"] + c["gain_usdt"],
                        places=7,
                    )


if __name__ == "__main__":
    unittest.main()
