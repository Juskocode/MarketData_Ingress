"""Small offline BBO fixtures for ordering, schema and input integrity checks."""

import gzip
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper"))
import tardis_quotes as feeds

DAY = "2025-01-01"
START = 1_735_689_600_000_000


def archive(
    exchange="bybit",
    symbol="BTCUSDT",
    *,
    events=(-1, 100, 100),
    receipts=(2, 102, 150),
    bid="100",
    ask="101",
    amount="1",
):
    rows = [",".join(feeds.SOURCE)]
    for event, receipt in zip(events, receipts):
        rows.append(f"{exchange},{symbol},{START+event},{START+receipt},2,{ask},{bid},{amount}")
    return gzip.compress(("\n".join(rows) + "\n").encode(), mtime=0)


class FeedValidation(unittest.TestCase):
    def test_receipt_partition_and_matching_event_times(self):
        quotes = feeds.decode(archive(), "bybit")
        result = feeds.diagnose(quotes, START)
        self.assertEqual(result["pre_midnight_events"], 1)
        self.assertEqual(result["event_ties"], 1)
        self.assertEqual(result["receipt_minus_event_us"]["max"], 50)
        self.assertEqual(quotes["receipt_us"].to_pylist(), [START + 2, START + 102, START + 150])

    def test_reject_bad_quotes_and_clocks(self):
        cases = [
            {"events": (1, 105, 107)},
            {"events": (1, 100, 98)},
            {"receipts": (2, 102, 102)},
            {"receipts": (2, 150, 140)},
            {"receipts": (2, 102, feeds.DAY_US)},
            {"receipts": (-1, 102, 150)},
            {"bid": "101"},
            {"ask": "95"},
            {"bid": "0"},
            {"ask": "inf"},
            {"amount": "-1"},
            {"amount": "nan"},
            {"amount": ""},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                feeds.diagnose(feeds.decode(archive(**change), "bybit"), START)

    def test_reject_wrong_market(self):
        with self.assertRaisesRegex(ValueError, "exchange"):
            feeds.decode(archive(), "binance-futures")
        with self.assertRaisesRegex(ValueError, "symbol"):
            feeds.decode(archive(symbol="ETHUSDT"), "bybit")

    def test_offline_cache_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(feeds, "urlopen") as network:
            root = Path(tmp)
            pins = {}
            for venue, exchange in feeds.VENUES.items():
                raw = archive(exchange)
                (root / f"{exchange}.csv.gz").write_bytes(raw)
                hashed = feeds.diagnose(feeds.decode(raw, exchange), START)["columns_sha256"]
                pins[venue] = sha256(raw).hexdigest(), hashed
            with patch.dict(feeds.PINS, {DAY: pins}):
                report = feeds.prepare(DAY, root, offline=True)
                self.assertEqual(report, feeds.prepare(DAY, root, offline=True))
                (root / "bybit.csv.gz").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    feeds.prepare(DAY, root, offline=True)
                with self.assertRaises(FileNotFoundError):
                    feeds.prepare(DAY, root / "missing", offline=True)
            network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
