"""Small offline Bybit reconstruction fixtures, never downloaded market data."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper"))
from bybit_depth import COLUMNS, DAY_MS, read_bybit

START = 1693526400000


def msg(ms, u, bids=(), asks=(), *, kind="delta", seq=None):
    return dict(
        topic="orderbook.500.BTCUSDT",
        type=kind,
        ts=START + ms,
        data=dict(s="BTCUSDT", b=bids, a=asks, u=u, seq=u * 10 if seq is None else seq),
    )


def snapshot(ms=1, u=1):
    return msg(ms, u, [["101", "1.1"], ["100", "3"]], [["102", "4"], ["103", "5"]], kind="snapshot")


def fixture(*rows):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "day.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("day.data", "".join(json.dumps(row) + "\n" for row in rows))
        return read_bybit(path, START)


class BybitDepthTests(unittest.TestCase):
    def test_inserts_removals_replacements_and_unchanged_top(self):
        table, stats = fixture(
            snapshot(),
            msg(2, 2, [["101", "0"]], [["102", "0"]]),
            msg(3, 3, [["100.5", "2"]], [["101.5", "4"]]),
            msg(3, 4, [["100.5", "8"]], [["101.5", "1"]]),
            msg(5, 5, [["99", "1"]]),
            msg(DAY_MS, 6),
        )
        self.assertEqual(table.column_names, list(COLUMNS))
        self.assertEqual(table.schema.types, [pa.int64()] + 4 * [pa.float64()])
        self.assertEqual(table["time_ms"].to_pylist(), [START + i for i in [1, 2, 3, 5]])
        self.assertEqual(table["bid"].to_pylist(), [101, 100, 100.5, 100.5])
        self.assertEqual(table["ask"].to_pylist(), [102, 103, 101.5, 101.5])
        self.assertEqual(table["bid_size"].to_pylist(), [1.1, 3, 8, 8])
        self.assertEqual(table["ask_size"].to_pylist(), [4, 5, 1, 1])
        self.assertEqual((stats["spill"], stats["tied_ms"]), (1, 1))
        json.dumps(stats, allow_nan=False)

    def test_missing_update_and_reversed_sequence_invalidate_through_snapshot(self):
        for fault in (msg(4, 5), msg(4, 2, seq=9), msg(4, 2, seq=10)):
            with self.subTest(fault=fault):
                table, stats = fixture(snapshot(), fault, msg(5, 6), snapshot(7, 1), msg(8, 2))
                self.assertEqual(table["time_ms"].to_pylist(), [START + 1, START + 7, START + 8])
                self.assertEqual(stats["invalid_intervals_ms"], [[START + 4, START + 7]])
                self.assertEqual((stats["discontinuities"], stats["discarded"]), (1, 2))

    def test_unusable_book_cancels_same_millisecond_and_require_reset(self):
        table, stats = fixture(
            snapshot(), msg(3, 2), msg(3, 3, [["103", "9"]]), msg(4, 4, [["103", "0"]])
        )
        self.assertEqual(table.num_rows, 1)
        self.assertEqual(stats["invalid_intervals_ms"], [[START + 3, START + DAY_MS]])
        self.assertEqual(stats["invalid_books"], 1)

    def test_snapshot_replaces_all_prior_levels(self):
        table, stats = fixture(
            msg(0, 4),
            snapshot(1, 5),
            msg(5000, 1, [["90", "9"]], [["110", "9"]], kind="snapshot"),
        )
        self.assertEqual(table["bid"].to_pylist(), [101, 90])
        self.assertEqual(table["ask"].to_pylist(), [102, 110])
        self.assertEqual(stats["gaps_over_1s"], 1)
        self.assertEqual(stats["invalid_intervals_ms"], [[START, START + 1]])

    def test_reject_invalid_values_and_no_usable_input(self):
        for event in (
            msg(0, 2),
            msg(2, 2, [["nan", "3"]]),
            msg(2, 2, [["80", "-1"]]),
            msg(2, 2, [["80", "inf"]]),
            msg(2, 2, kind="other"),
            dict(msg(2, 2), topic="spot"),
        ):
            with self.subTest(event=event), self.assertRaises(ValueError):
                fixture(snapshot(), event)
        with self.assertRaises(ValueError):
            fixture(msg(3, 1))


if __name__ == "__main__":
    unittest.main()
