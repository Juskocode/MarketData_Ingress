#!/usr/bin/env python3
"""Verify seven public BTCUSDT USD-M minute archives and build a local Parquet file."""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

FIRST_DAY = date(2026, 11, 2)
DIGESTS = (
    "1368b9e219934b657bc3567cffca235c869e122409439bfe1f55117a1c589605",
    "34c2830e9055ae061d6cdb9fce8d02590ca388155c2cb93e6f3390c29c712681",
    "97f2903fbfc4918732aa9b9d49a08e075c2f8d5972cd96fbd42413f185352134",
    "c1791512bfd222f289887a9c73b72b5ce2745da4e1091c3b7f6cec5001925453",
    "e93621482d306fb6d9c6a26268a3738db82dafef4cc4a29637417fa0448cce5a",
    "7349d141242b26196232741d7d20751e70fc216dcc4f938d201742a7f94f33b7",
    "aa01cec165ae2fa18e746ffb30313b8b7e6ad22deb23e31c7b704367ae046450",
)
SYMBOL = "BTCUSDT"
BASE = f"https://data.binance.vision/data/futures/um/daily/klines/{SYMBOL}/1m/"
FIELDS = ("open", "high", "low", "close", "volume")
HEADER = (
    "open_time",
    *FIELDS,
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
)
SCHEMA = pa.schema(
    [
        ("event_time", pa.timestamp("us", tz="UTC")),
        ("symbol", pa.string()),
        *((field, pa.float64()) for field in FIELDS),
        ("trades", pa.int64()),
    ]
)


def load(cache: Path, name: str, offline: bool, limit: int) -> bytes:
    path = cache / name
    if path.exists() or offline:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    else:
        with urlopen(BASE + name, timeout=30) as response:
            data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{name} exceeds {limit} bytes")
    return data


def decode(data: bytes, day: date) -> list[dict]:
    start = int(datetime.combine(day, time.min, timezone.utc).timestamp()) * 1_000
    rows = []
    with ZipFile(io.BytesIO(data)) as archive:
        name = f"{SYMBOL}-1m-{day}.csv"
        if archive.namelist() != [name] or archive.getinfo(name).file_size > 1_048_576:
            raise ValueError(f"Unexpected archive layout for {name}")
        with archive.open(name) as stream:
            reader = csv.reader(io.TextIOWrapper(stream, encoding="ascii"), strict=True)
            if tuple(next(reader, [])) != HEADER:
                raise ValueError(f"Unexpected USD-M header in {name}")
            for i, row in enumerate(reader):
                ms = start + i * 60_000
                if len(row) != len(HEADER) or int(row[0]) != ms or int(row[6]) != ms + 59_999:
                    raise ValueError(f"{name} has an invalid timestamp at minute {i}")
                o, high, low, c, volume = values = tuple(map(float, row[1:6]))
                trades = int(row[8])
                if not (
                    all(map(math.isfinite, values))
                    and 0 < low <= min(o, c)
                    and max(o, c) <= high
                    and volume >= 0
                    and trades >= 0
                ):
                    raise ValueError(f"{name} has invalid OHLCV at minute {i}")
                rows.append(
                    dict(event_time=ms * 1000, symbol=SYMBOL, **dict(zip(FIELDS, values)), trades=trades)
                )
    if len(rows) != 1440:
        raise ValueError(f"{day} has {len(rows)} rows, expected 1440")
    return rows


def prepare(directory: Path, offline: bool = False) -> dict:
    cache = directory / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    records, sources = [], []
    for offset, expected in enumerate(DIGESTS):
        day = FIRST_DAY + timedelta(days=offset)
        name = f"{SYMBOL}-1m-{day}.zip"
        data = load(cache, name, offline, 1_048_576)
        checksum = load(cache, name + ".CHECKSUM", offline, 1024)
        if sha256(data).hexdigest() != expected or checksum.decode("ascii").split() != [expected, name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        rows = decode(data, day)
        for local, value in ((name, data), (name + ".CHECKSUM", checksum)):
            path = cache / local
            if not path.exists():
                with path.open("xb") as out:
                    out.write(value)
        records.extend(rows)
        sources.append(dict(date=str(day), rows=len(rows), url=BASE + name, sha256=expected))
    table = pa.Table.from_pylist(records, schema=SCHEMA)
    output = directory / "Binance.parquet"
    if not output.exists():
        with output.open("xb") as stream:
            pq.write_table(table, stream, compression="zstd", row_group_size=1440)
    if not pq.read_table(output).equals(table):
        raise ValueError(f"Unexpected Parquet contents in {output}")
    return dict(
        venue="Binance",
        symbol=SYMBOL,
        contract="USD-M perpetual",
        volume_unit="BTC",
        bar="1m",
        clock="UTC bar open",
        rows=len(records),
        sources=sources,
        parquet_sha256=sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Local output directory for Binance.parquet and raw/"
    )
    parser.add_argument("--offline", action="store_true", help="Require existing ZIPs and checksums")
    args = parser.parse_args()
    print(json.dumps(prepare(args.directory, args.offline), indent=2))
