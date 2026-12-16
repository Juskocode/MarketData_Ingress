#!/usr/bin/env python3
"""Stage one verified UTC week of public Bybit linear BTCUSDT minute bars."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

START = 1793577600000
PAGE = 720 * 60_000
URL = "https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=1"


def stage(directory: Path, offline: bool) -> None:
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    records, sources = [], []
    for i in range(14):
        begin = START + PAGE * i
        url = f"{URL}&start={begin}&end={begin + PAGE - 1}&limit=720"
        path = raw / f"bybit-{i:02}.json"
        if not path.exists() and not offline:
            data = subprocess.check_output(
                [
                    "curl",
                    "-q",
                    "-fsS",
                    "--max-time",
                    "25",
                    "--retry",
                    "2",
                    "--max-filesize",
                    "200000",
                    url,
                ]
            )
        else:
            data = path.read_bytes()
        reply = json.loads(data)
        result = reply["result"]
        if reply["retCode"] or result["symbol"] != "BTCUSDT" or result["category"] != "linear":
            raise ValueError(f"Unexpected Bybit instrument or API error on page {i}")
        bars = list(reversed(result["list"]))
        if [int(bar[0]) for bar in bars] != list(range(begin, begin + PAGE, 60_000)):
            raise ValueError(f"Missing, unordered or duplicate Bybit rows on page {i}")
        if not path.exists():
            path.write_bytes(data)
        records.extend(bars)
        sources.append(dict(url=url, sha256=hashlib.sha256(data).hexdigest()))
    table = pa.table(
        {
            "event_time": pa.array([int(b[0]) for b in records], type=pa.timestamp("ms", tz="UTC")),
            "symbol": ["BTCUSDT"] * len(records),
            **{
                key: [float(b[col]) for b in records]
                for col, key in enumerate(("open", "high", "low", "close", "volume"), 1)
            },
        }
    )
    output = directory / "Bybit.parquet"
    if not output.exists():
        with output.open("xb") as stream:
            pq.write_table(table, stream, compression="zstd", row_group_size=1440)
    if not pq.read_table(output).equals(table):
        raise ValueError(f"Unexpected Parquet contents in {output}")
    (directory / "bybit-sources.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    stage(args.directory, args.offline)
