#!/usr/bin/env python3
"""Reconcile the pinned week's closed trades against the original Parquet and funding events."""
import argparse
import json
from math import isclose
from pathlib import Path

import pyarrow.parquet as pq

MIN = 60000


def verify(venue, run, cache, settlements):
    records = pq.read_table(cache / f"{venue}.parquet").to_pylist()
    bars = {int(r["event_time"].timestamp() * 1000): r for r in records}
    events = [e for e in settlements if e["venue"] == venue]
    if len(bars) != 10080 or len(events) != 21:
        raise ValueError(f"{venue}: incomplete reference data")

    def extreme(t, side):
        return bars[t]["high" if side > 0 else "low"]

    def breakout(t, side, n):
        return all(bars[t]["close"] * side > extreme(x, side) * side for x in range(t - n * MIN, t, MIN))

    def require_flat(begin, stop):
        for t in range(begin, stop, MIN):
            if breakout(t, 1, 120) or breakout(t, -1, 120):
                raise ValueError(f"{venue}: missing trade after signal at {t}")

    previous = min(bars) + 120 * MIN
    for trade in run["trades"]:
        start, end = trade["start"], trade["end"]
        side, qty = trade["side"], trade["qty"]
        entry, exit_price = trade["entry"], trade["exit"]
        stop = entry * (1 - 0.005 * side)

        def require(condition, label):
            if not condition:
                raise ValueError(f"{venue}: {label} at {start}")

        require(previous < start <= end and side in [-1, 1], "position overlap or side")
        require_flat(previous, start - MIN)
        require(trade["signal"] == start - MIN and breakout(start - MIN, side, 120), "signal")
        require(entry == bars[start]["open"] and isclose(qty * entry, 200), "entry or size")
        require(
            all(extreme(x, -side) * side > stop * side for x in range(start, end, MIN)), "missed stop"
        )
        require(
            all(not breakout(t, -side, 60) for t in range(start, end - MIN, MIN)),
            "missed channel exit",
        )
        if trade["reason"] == "Channel":
            require(exit_price == bars[end]["open"] and breakout(end - MIN, -side, 60), "exit")
        else:
            require(end == start or not breakout(end - MIN, -side, 60), "channel exit takes precedence")
            require(
                trade["reason"] == "Stop"
                and extreme(end, -side) * side <= stop * side
                and exit_price * side == min(stop * side, side * bars[end]["open"]),
                "stop",
            )

        fees = qty * (entry + exit_price) * 0.0005
        slip = qty * (entry + (3 if trade["reason"] == "Stop" else 1) * exit_price) * 0.0001
        funding = sum(
            e["mark_price"] * e["rate"] * qty * side
            for e in events
            if start < e["time_ms"] // MIN * MIN <= end
        )
        gross = qty * (exit_price - entry) * side
        expected = dict(
            fees=fees, slip=slip, funding=funding, gross=gross, net=gross - fees - slip - funding
        )
        for key, value in expected.items():
            require(isclose(trade[key], value, abs_tol=1e-10), key)
        previous = end

    # The final close can queue a signal without a following bar to fill it.
    require_flat(previous, max(bars))
    if run["current"] is not None or len(run["trades"]) != run["summary"]["closed"]:
        raise ValueError(f"{venue}: expected all positions closed at week's end")
    for key in ("gross", "net", "fees", "slip", "funding"):
        if not isclose(run["summary"][key], sum(t[key] for t in run["trades"]), abs_tol=1e-10):
            raise ValueError(f"{venue}: summary mismatch for {key}")
    print(f"{venue} reconciled {len(run['trades'])} trades")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True, help="Existing paper replay output")
    args = cli.parse_args()
    report = json.loads((args.output / "report.json").read_text())
    funding = json.loads((args.output / "funding.json").read_text())
    for name in ("Binance", "Bybit"):
        verify(name, report[name], args.cache, funding)
