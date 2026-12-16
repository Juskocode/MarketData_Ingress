#!/usr/bin/env python3
"""Watch newly closed BTCUSDT perpetual minutes on Binance and Bybit. Paper only."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from engine import Bar, MINUTE, Paper

FUNDING = 8 * 60 * MINUTE
URLS = {
    "Binance": "https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1m",
    "Bybit": "https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=1",
}


def now():
    return time.time_ns() // 1_000_000


def closed_rows(venue, payload, cutoff, count):
    """Require the current open candle as a rollover witness. Never trade it."""
    if venue == "Bybit":
        result = payload["result"]
        if payload["retCode"] or result["symbol"] != "BTCUSDT" or result["category"] != "linear":
            raise ValueError("Unexpected Bybit instrument or API error")
        rows = list(reversed(result["list"]))
    else:
        rows = payload
    if not isinstance(rows, list) or any(not isinstance(row, list) or len(row) < 7 for row in rows):
        raise ValueError(f"{venue}: incomplete candle or rollover witness")
    expected = range(cutoff - count * MINUTE, cutoff + MINUTE, MINUTE)
    if [str(row[0]) for row in rows] != [str(t) for t in expected]:
        raise ValueError(
            f"{venue}: expected {count + 1} ordered minutes through {cutoff}, "
            f"received {len(rows)} through {rows[-1][0] if rows else None}"
        )
    bars = []
    for row in rows[:-1]:
        t = int(row[0])
        if venue == "Binance" and row[6] != t + MINUTE - 1:
            raise ValueError("Unexpected Binance interval")
        bar = Bar(t, *map(float, row[1:6]))
        bar.validate()
        bars.append(bar)
    return bars


def observe(cutoff, count):
    # Collect both feeds before advancing either paper account.
    results = {}
    for venue, base in URLS.items():
        key = "startTime" if venue == "Binance" else "start"
        data = subprocess.check_output(
            [
                "curl",
                "-q",
                "-fsS",
                "--max-time",
                "8",
                "--max-filesize",
                "100000",
                f"{base}&{key}={cutoff - count * MINUTE}&limit={count + 1}",
            ]
        )
        observed = now()
        if not cutoff <= observed < cutoff + MINUTE:
            raise ValueError(f"{venue}: missed observation window")
        results[venue] = observed, closed_rows(venue, json.loads(data), cutoff, count)
    return results


def run(minutes, output):
    start = now()
    # Allow eight seconds for publication and avoid racing a rollover at startup.
    first = start // MINUTE * MINUTE
    if start - first > MINUTE - 18_000:
        first += MINUTE
    if first // FUNDING != (first + minutes * MINUTE) // FUNDING:
        raise ValueError("Session reaches 00, 08 or 16 UTC funding. Shorten it or start later.")
    accounts = {venue: Paper() for venue in URLS}
    for i in range(minutes + 1):
        cutoff = first + i * MINUTE
        time.sleep(max(0, cutoff + 8_000 - now()) / 1000)
        batch = observe(cutoff, 120 if i == 0 else 1)
        for venue, (observed, bars) in batch.items():
            paper = accounts[venue]
            if i == 0:
                for bar in bars:
                    paper.warm(bar)
                continue
            row = paper.step(bars[0])
            event = dict(
                venue=venue, symbol="BTCUSDT", observed_ms=observed, close=bars[0].close, row=row
            )
            print(json.dumps(event, allow_nan=False), file=output, flush=True)
    # No forced close. The final row includes any open position at its last mark.


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--minutes", type=int, default=2, help="Closed minutes to observe (1–60)")
    cli.add_argument("--output", type=Path, help="New NDJSON file (default stdout)")
    args = cli.parse_args()
    if not 1 <= args.minutes <= 60:
        cli.error("--minutes must be between 1 and 60")
    try:
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                run(args.minutes, stream)
        else:
            run(args.minutes, sys.stdout)
    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        cli.exit(1, f"Paper session stopped: {exc}\n")
