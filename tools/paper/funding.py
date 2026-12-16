#!/usr/bin/env python3
"""Verify BTCUSDT funding events and mark prices for 2–8 November 2026 UTC.

Use --download to retrieve the public inputs. Otherwise read the saved responses.
"""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

START = int(datetime(2026, 11, 2, tzinfo=timezone.utc).timestamp()) * 1_000
HOUR = 3_600_000
END = START + 7 * 24 * HOUR
SPAN = f"startTime={START}&endTime={END - 1}"
ARCHIVE = (
    "https://data.binance.vision/data/futures/um/monthly/fundingRate/"
    "BTCUSDT/BTCUSDT-fundingRate-2026-11.zip"
)
SOURCES = {
    "binance.json": f"https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&{SPAN}&limit=1000",
    "binance.zip": ARCHIVE,
    "binance.zip.CHECKSUM": ARCHIVE + ".CHECKSUM",
    "bybit.json": (
        "https://api.bybit.com/v5/market/funding/history?"
        f"category=linear&symbol=BTCUSDT&{SPAN}&limit=200"
    ),
    "bybit-marks.json": (
        "https://api.bybit.com/v5/market/mark-price-kline?"
        f"category=linear&symbol=BTCUSDT&interval=60&start={START}&end={END - 1}&limit=200"
    ),
}


def bybit_rows(payload):
    reply = json.loads(payload)
    if reply["retCode"] != 0 or reply["result"]["category"] != "linear":
        raise ValueError("Unexpected response from Bybit")
    if reply["result"].get("symbol", "BTCUSDT") != "BTCUSDT":
        raise ValueError("Wrong mark price instrument")
    return reply["result"]["list"]


def normalize(data):
    digest = hashlib.sha256(data["binance.zip"]).hexdigest()
    if digest != data["binance.zip.CHECKSUM"].decode().split()[0]:
        raise ValueError("Invalid Binance archive digest")
    with ZipFile(BytesIO(data["binance.zip"])) as archive:
        with archive.open("BTCUSDT-fundingRate-2026-11.csv") as f:
            official = {
                int(r["calc_time"]): Decimal(r["last_funding_rate"])
                for r in csv.DictReader(TextIOWrapper(f))
                if r["funding_interval_hours"] == "8"
            }
    mark_rows = bybit_rows(data["bybit-marks.json"])
    marks = {int(r[0]): r[1] for r in mark_rows}
    if len(marks) != len(mark_rows) or sorted(marks) != list(range(START, END, HOUR)):
        raise ValueError("Missing or repeated Bybit mark prices")

    events = []
    for venue, rows in [
        ("Binance", json.loads(data["binance.json"])),
        ("Bybit", bybit_rows(data["bybit.json"])),
    ]:
        expected = list(range(START, END, 8 * HOUR))
        key = "fundingTime" if venue == "Binance" else "fundingRateTimestamp"
        if len(rows) != len(expected):
            raise ValueError(f"{venue} expected {len(expected)} events")
        for slot, row in zip(expected, sorted(rows, key=lambda x: int(x[key]))):
            ms = int(row[key])
            if row["symbol"] != "BTCUSDT" or not 0 <= ms - slot < 1_000:
                raise ValueError(f"Unexpected {venue} funding row {row}")
            rate = Decimal(row["fundingRate"])
            if venue == "Binance":
                if rate != official[ms]:
                    raise ValueError(f"Binance rate mismatch at {ms}")
                mark, source = Decimal(row["markPrice"]), "funding_event"
            else:
                mark, source = Decimal(marks[slot]), "hourly_mark_open_proxy"
            if not rate.is_finite() or not mark.is_finite() or mark <= 0:
                raise ValueError(f"Invalid funding data at {ms}")
            stamp = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
            events.append(
                dict(
                    venue=venue,
                    time_ms=ms,
                    timestamp=stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                    rate=float(rate),
                    mark_price=float(mark),
                    mark_source=source,
                )
            )
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("."))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    args.dir.mkdir(exist_ok=True, parents=True)
    data = {}
    for name, url in SOURCES.items():
        path = args.dir / name
        if args.download:
            data[name] = subprocess.check_output(
                [
                    "curl",
                    "-q",
                    "-fsS",
                    "--max-time",
                    "25",
                    "--retry",
                    "2",
                    "--max-filesize",
                    "500000",
                    url,
                ]
            )
        else:
            data[name] = path.read_bytes()
    events = normalize(data)
    if args.download:
        for name, payload in data.items():
            (args.dir / name).write_bytes(payload)
    manifest = {
        k: {"url": url, "sha256": hashlib.sha256(data[k]).hexdigest()} for k, url in SOURCES.items()
    }
    for name, output in [("funding.json", events), ("funding-sources.json", manifest)]:
        path = args.dir / name
        path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
