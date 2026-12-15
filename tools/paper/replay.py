#!/usr/bin/env python3
"""Verify two independent BTCUSDT weeks via native replay and build a paper dashboard."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

import pyarrow.parquet as pq

import binance_perp
import bybit_week
import funding
from engine import Bar, Paper, MINUTE, ENTRY

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lake"))
from replay_public_history import Fixture, replay  # noqa: E402

FIELDS = ("open", "high", "low", "close", "volume")
# Each pair pins timestamped FP64 input (for decisions) and the native FP32 snapshot.
PINS = {
    "Binance": (
        "f78ef702ce0e2db9b4c1957e31a34d634353f8175dd0a5ef8889372e0f6edee3",
        "dd20dee3a66afb7c889c076901c8175ca458941d7fbac1ba1daafdee99557169",
    ),
    "Bybit": (
        "04a4113e628e6ea8fed512960aaef82238cfb3bd0bf0fb2fcff632748550056d",
        "cfb5de9dd5ab6741ea2d325b6f77ea2f8388b58613d46f5cbd52c18ba2ed07d8",
    ),
}
FUNDING_SHA = "98b3d8f4a317d55d83761067acfac27dee752e455afeb94b1b9a38ff4533b6c0"
ROWS = (funding.END - funding.START) // MINUTE
# A retrospective bookmark in the pinned week. Never passed to the strategy.
EXAMPLE = 20 * 60 + 20


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inputs(cache, offline):
    binance = binance_perp.prepare(cache, offline)
    bybit_week.stage(cache, offline)
    cmd = [sys.executable, HERE / "funding.py", "--dir", cache]
    if not offline and not all((cache / k).is_file() for k in funding.SOURCES):
        cmd.append("--download")
    subprocess.run(cmd, check=True)
    data = (cache / "funding.json").read_bytes()
    if sha256(data).hexdigest() != FUNDING_SHA:
        raise ValueError("Settlement data differs from the verified week")
    return json.loads(data), {
        "Binance": binance["sources"],
        "Bybit": json.loads((cache / "bybit-sources.json").read_bytes()),
        "funding": json.loads((cache / "funding-sources.json").read_bytes()),
    }


def read_bars(path, venue):
    table = pq.read_table(path, columns=["event_time", "symbol", *FIELDS])
    if table.num_rows != ROWS or table.schema.field("event_time").type.tz != "UTC":
        raise ValueError("Wrong length or clock")
    bars, digest = [], sha256()
    for i, row in enumerate(table.to_pylist()):
        ms = funding.START + i * MINUTE
        if (
            row["event_time"] != datetime.fromtimestamp(ms // 1000, tz=timezone.utc)
            or row["symbol"] != "BTCUSDT"
        ):
            raise ValueError(f"{venue}: invalid symbol or time at minute {i}")
        values = [row[name] for name in FIELDS]
        bar = Bar(ms, *values)
        bar.validate()
        bars.append(bar)
        digest.update(struct.pack("<q5d", ms, *values))
    if digest.hexdigest() != PINS[venue][0]:
        raise ValueError(f"{venue}: input changed since verification")
    return bars


def simulate(bars, events):
    paper = Paper()
    curve, peak, worst = [], 0.0, 0.0
    for bar in bars:
        row = paper.step(bar, events.get(bar.ms))
        peak = max(peak, row["net"])
        worst = max(worst, peak - row["net"])
        curve.append(
            [round(row[key], 9) for key in ("gross", "fees", "slip", "funding")]
            + [row["position"], row["signal"]]
        )
    summary = {k: row[k] for k in ("gross", "fees", "slip", "funding", "net", "position")}
    summary.update(
        max_drawdown=worst,
        closed=len(paper.trades),
        minutes=len(curve),
        break_even_bps=5 * (row["gross"] - row["funding"]) / row["fees"] if row["fees"] else None,
    )
    return dict(summary=summary, trades=paper.trades, current=paper.current, curve=curve)


def check_example(runs):
    # Fail explicitly if a strategy edit invalidates the historical walkthrough.
    a, b = runs["Binance"], runs["Bybit"]
    signal = a["sample"]["signal"]
    trade = next((t for t in a["trades"] if t["signal"] == signal), None)
    if not trade or trade["side"] != 1 or trade["reason"] != "Stop":
        raise ValueError("The bookmarked Binance breakout is no longer a stopped long")
    if (
        a["curve"][EXAMPLE][4]
        or b["curve"][EXAMPLE][5]
        or b["sample"]["close"] > b["sample"]["prior_high"]
    ):
        raise ValueError("Recheck venue signals at the historical bookmark")
    if any(t["start"] <= trade["end"] and t["end"] >= signal for t in b["trades"]) or (
        b["current"] and b["current"]["start"] <= trade["end"]
    ):
        raise ValueError("The bookmarked Bybit window is no longer flat")


def main(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    settlements, sources = inputs(args.cache, args.offline)
    save(out / "sources.json", sources)
    save(out / "funding.json", settlements)
    runs = {}
    for venue, (bars_sha, fp32_sha) in PINS.items():
        path = args.cache / f"{venue}.parquet"
        bars = read_bars(path, venue)
        fixture = Fixture(
            path.name,
            sha256(path.read_bytes()).hexdigest(),
            fp32_sha,
            FIELDS,
            ("event_time",),
            ROWS,
            (
                "--symbol-column",
                "symbol",
                "--symbol",
                "BTCUSDT",
                "--timestamp-column",
                "event_time",
                "--start",
                "2026-11-02T00:00:00Z",
                "--end",
                "2026-11-09T00:00:00Z",
            ),
        )
        native = replay(venue, fixture, args.ingress.resolve(), out / venue, path)
        native["parquet_file"] = native.pop("source_url")
        native["bars_sha256"] = bars_sha
        subset = [r for r in settlements if r["venue"] == venue]
        events = {r["time_ms"] // MINUTE * MINUTE: (r["rate"], r["mark_price"]) for r in subset}
        if len(subset) != 21 or sorted(events) != list(
            range(funding.START, funding.END, 8 * funding.HOUR)
        ):
            raise ValueError("Incomplete or duplicated funding schedule")
        runs[venue] = dict(native=native, **simulate(bars, events))
        runs[venue]["sample"] = dict(
            signal=bars[EXAMPLE].ms,
            close=bars[EXAMPLE].close,
            prior_high=max(b.high for b in bars[EXAMPLE - ENTRY : EXAMPLE]),
        )
        print(venue, runs[venue]["summary"])
    check_example(runs)
    save(
        out / "report.json",
        {
            k: {field: value for field, value in run.items() if field != "curve"}
            for k, run in runs.items()
        },
    )
    payload = json.dumps(dict(start=funding.START, runs=runs), separators=(",", ":"), allow_nan=False)
    template = (HERE / "widget.html").read_text(encoding="utf-8")
    page = template.replace("/*STYLE*/", (HERE / "widget.css").read_text(encoding="utf-8"))
    page = page.replace("/*LOGIC*/", (HERE / "widget.js").read_text(encoding="utf-8"))
    page = page.replace("/*DATA*/", payload.replace("<", r"\u003c"))
    (out / "Paper Replay.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ingress", type=Path, required=True, help="Built marketdata_ingress binary")
    cli.add_argument("--output", type=Path, required=True, help="New run directory")
    cli.add_argument("--cache", type=Path, default=Path("out/paper-cache"))
    cli.add_argument("--offline", action="store_true", help="Read verified public inputs from cache")
    main(cli.parse_args())
