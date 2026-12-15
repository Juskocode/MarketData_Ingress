#!/usr/bin/env python3
"""Stage two pinned L2-derived BTCUSDT perpetual BBO feeds in receipt order.

Use a separate local directory per UTC receipt day. Keep the downloaded archives
and the normalized quotes out of source control and public reports.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

VENUES = {"Binance": "binance-futures", "Bybit": "bybit"}
DAY_US = 86_400_000_000
MAX_COMPRESSED = 32 * 1024 * 1024
# SHA-256 of downloaded gzip bytes, then SHA-256 of normalized columns in order.
PINS = {
    "2025-01-01": {
        "Binance": (
            "dee988fc250b1f9663074bb49fb2cfb6d4408de8704c6d9616456b4304b600c5",
            "a21070c502ef88172d632e8fe135bbfd95d8e564e71b581e429d13dcac3bca7c",
        ),
        "Bybit": (
            "70a91d7593d83eb266144b1b0d906cf1d762fdec7c1c1806612de2f937588caf",
            "1e7e6519fdbdd1a2e9a48442dbb1d884226bc48f716c16728e5e8fce69276c69",
        ),
    },
    "2025-02-01": {
        "Binance": (
            "215c0a25afabe5b7215c4a720342a8a4f0128b2c9dec44515381c0e5f11b5697",
            "32a3b208ec90ce7b72510461d610e0cec463b2fa9acbb41d5d51c040912a1f25",
        ),
        "Bybit": (
            "c566755c4f252a9d94ce015d597f28b45fa59d9070c3b013d3f4bb8e1e4e0173",
            "44df48a16358b3e9b6d1a86351c39738b94cac382d9086aef10561da97af2679",
        ),
    },
}
SOURCE = {
    "exchange": pa.string(),
    "symbol": pa.string(),
    "timestamp": pa.int64(),
    "local_timestamp": pa.int64(),
    "ask_amount": pa.float64(),
    "ask_price": pa.float64(),
    "bid_price": pa.float64(),
    "bid_amount": pa.float64(),
}
FIELDS = ["event_us", "receipt_us", "bid", "ask", "bid_size", "ask_size"]
SELECT = ["timestamp", "local_timestamp", "bid_price", "ask_price", "bid_amount", "ask_amount"]


def publish(path, writer):
    """Never expose a partial file or replace another run's output."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            writer(tmp)
            tmp.close()
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def fetch(path, url, expected_sha, offline):
    cached = path.exists()
    with (path.open("rb") if cached or offline else urlopen(url, timeout=90)) as stream:
        raw = stream.read(MAX_COMPRESSED + 1)
    if len(raw) > MAX_COMPRESSED or sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"{path.name}: compressed size or source digest mismatch")
    if not cached:
        publish(path, lambda tmp: tmp.write(raw))
    return raw


def decode(raw, exchange):
    # Only called after checking the pinned digest. Arrow preserves original row
    # order, including equal exchange timestamps with distinct arrival times.
    stream = pa.CompressedInputStream(pa.BufferReader(raw), "gzip")
    table = csv.read_csv(stream, convert_options=csv.ConvertOptions(column_types=SOURCE))
    if table.column_names != list(SOURCE) or not table.num_rows or any(c.null_count for c in table.columns):
        raise ValueError("Unexpected or incomplete quotes schema")
    for field, value in (("exchange", exchange), ("symbol", "BTCUSDT")):
        if not pc.all(pc.equal(table[field], value)).as_py():
            raise ValueError(f"Unexpected {field}")
    return table.select(SELECT).rename_columns(FIELDS)


def stats(values):
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "max": int(values.max())}


def diagnose(table, start_us):
    if table.column_names != FIELDS or table.num_rows < 2:
        raise ValueError("Unexpected quote schema or row count")
    e, r, bid, ask, bq, aq = columns = [c.to_numpy() for c in table.columns]
    if e.dtype != np.int64 or r.dtype != np.int64 or any(c.dtype != np.float64 for c in columns[2:]):
        raise ValueError("Expected int64 clocks and float64 quotes")
    if not (start_us <= r[0] and r[-1] < start_us + DAY_US) or np.any(np.diff(r) <= 0):
        raise ValueError("Invalid UTC receipt day or non-increasing receipt times")
    if np.any(e <= 0) or np.any(e > r) or np.any(np.diff(e) < 0):
        raise ValueError("Event time outside causal order")
    if any(not np.isfinite(c).all() or np.any(c <= 0) for c in columns[2:]) or np.any(bid >= ask):
        raise ValueError("Invalid price or size, locked or crossed local quote")
    # Hash little-endian column values, independent of Parquet writer version.
    digest = sha256()
    for c in columns:
        digest.update(c.astype(c.dtype.newbyteorder("<"), copy=False).tobytes())
    gap, delay = np.diff(r), r-e
    return {
        "columns_sha256": digest.hexdigest(),
        "rows": len(e),
        "rows_per_second": len(e) / 86_400,
        "pre_midnight_events": int(np.count_nonzero(e < start_us)),
        "event_ties": int(np.count_nonzero(np.diff(e) == 0)),
        "receipt_minus_event_us": stats(delay),
        "receipt_gap_us": stats(gap),
        "receipt_gaps_over_1s": int(np.count_nonzero(gap > 1_000_000)),
        "receipt_delays_over_1s": int(np.count_nonzero(delay > 1_000_000)),
    }


def prepare(day: str, directory: Path, offline=False) -> dict:
    if day not in PINS:
        raise ValueError(f"Choose a pinned UTC receipt day from {list(PINS)}")
    directory.mkdir(parents=True, exist_ok=True)
    start_us = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) * 1_000_000
    report = dict(day=day, start_us=start_us, end_exclusive_us=start_us + DAY_US, venues={})
    for venue, exchange in VENUES.items():
        raw_sha, columns_sha = PINS[day][venue]
        url = f"https://datasets.tardis.dev/v1/{exchange}/quotes/{day.replace('-', '/')}/BTCUSDT.csv.gz"
        archive = directory / f"{exchange}.csv.gz"
        raw = fetch(archive, url, raw_sha, offline)
        quotes = decode(raw, exchange)
        checks = diagnose(quotes, start_us)
        if checks["columns_sha256"] != columns_sha:
            raise ValueError(f"{venue}: normalized column digest mismatch")
        path = directory / f"{venue}.parquet"
        if not path.exists():
            publish(path, lambda tmp: pq.write_table(quotes, tmp, compression="zstd", row_group_size=65_536))
        if not pq.ParquetFile(path).read().equals(quotes):
            raise ValueError(f"{venue}: existing Parquet does not match the pinned input")
        report["venues"][venue] = dict(url=url, source_sha256=raw_sha, source_bytes=len(raw), **checks)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--date", choices=PINS, required=True, help="UTC receipt day")
    cli.add_argument("--output", type=Path, required=True, help="Local cache for this date only")
    cli.add_argument("--offline", action="store_true", help="Require cached source archives")
    args = cli.parse_args()
    print(json.dumps(prepare(args.date, args.output, args.offline), indent=2))
