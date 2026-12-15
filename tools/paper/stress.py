#!/usr/bin/env python3
"""Replay the pinned perpetual week with delayed fills, costs and continuous daily marks."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from engine import FEE_BP, MINUTE, SLIP_BP, Paper
from replay import FUNDING_SHA, PINS, read_bars

DAY = 1440
DELAYS = (0, 1, 2, 5)
COSTS = ((0, 0), (0, 1), (2, 1), (5, 1), (10, 3))
FIELDS = ("gross", "fees", "slip", "funding", "net")


def window(rows, start, end):
    """Difference of close marks. Carry inventory and queued actions across midnight."""
    prior = rows[start - 1] if start else dict.fromkeys((*FIELDS, "position"), 0)
    final = rows[end - 1]
    result = {key: final[key] - prior[key] for key in FIELDS}
    return dict(
        start_utc=datetime.fromtimestamp(rows[start]["t"] / 1000, timezone.utc).date().isoformat(),
        minutes=end - start,
        start_position=prior["position"],
        end_position=final["position"],
        **result,
    )


def reprice(rows, fee, slip):
    """Change costs only. Retain historical funding and the extra charge on stop fills."""
    peak = worst = 0.0
    for row in rows:
        per_bp = row["fees"] / FEE_BP
        net = row["net"] - per_bp * (fee - FEE_BP + slip - SLIP_BP)
        peak = max(peak, net)
        worst = max(worst, peak - net)
    return dict(fee_bps=fee, slip_bps=slip, net=net, max_drawdown=worst)


def scenario(bars, events, delay, reference=None):
    account = Paper(delay_bars=delay)
    rows = [account.step(b, events.get(b.ms)) for b in bars]
    if len(rows) != DAY * 7:
        raise ValueError("Expected seven full UTC days")
    daily = [window(rows, i, i + DAY) for i in range(0, len(rows), DAY)]
    split = [window(rows, 0, 4 * DAY), window(rows, 4 * DAY, len(rows))]
    totals = window(rows, 0, len(rows))
    for parts in (daily, split):
        for key in FIELDS:
            if not isclose(sum(w[key] for w in parts), totals[key], abs_tol=1e-10):
                raise ValueError(f"{key} attribution failed")
    costs = [reprice(rows, *c) for c in COSTS]
    worst = next(c["max_drawdown"] for c in costs if (c["fee_bps"], c["slip_bps"]) == (FEE_BP, SLIP_BP))
    if reference is not None:
        summary = reference["summary"]
        if (
            delay != 0
            or account.trades != reference["trades"]
            or account.current != reference["current"]
            or len(account.trades) != summary["closed"]
            or summary["position"] != account.position
            or summary["minutes"] != len(rows)
            or not isclose(worst, summary["max_drawdown"], abs_tol=1e-10)
            or not all(isclose(totals[k], summary[k], abs_tol=1e-10) for k in FIELDS)
        ):
            raise ValueError("Zero-delay run differs from the original account ledger")
    if account.position == 0:
        for key in FIELDS:
            if not isclose(sum(t[key] for t in account.trades), totals[key], abs_tol=1e-10):
                raise ValueError(f"{key} closed trades disagree with the flat account")
    dependence = {}
    for key in ("gross", "net"):
        amounts = sorted((t[key] for t in account.trades), reverse=True)
        best = max(daily, key=lambda day: day[key])
        dependence[key] = dict(
            best_day=best["start_utc"],
            excluding_best_day=totals[key] - best[key],
            excluding_best_trade=totals[key] - sum(amounts[:1]),
            excluding_best_three=totals[key] - sum(amounts[:3]),
        )
    return dict(
        delay_bars=delay,
        closed=len(account.trades),
        pending=account.pending,
        max_drawdown=worst,
        wins=sum(t["net"] > 0 for t in account.trades),
        stops=sum(t["reason"] == "Stop" for t in account.trades),
        totals=totals,
        costs=costs,
        daily=daily,
        split=split,
        dependence=dependence,
    )


def analyze(cache, run):
    ledger = json.loads((run / "report.json").read_bytes())
    raw = (run / "funding.json").read_bytes()
    if sha256(raw).hexdigest() != FUNDING_SHA:
        raise ValueError("Settlement data differs from the verified week")
    output = {}
    for venue in PINS:
        bars = read_bars(cache / f"{venue}.parquet", venue)
        events = {
            e["time_ms"] // MINUTE * MINUTE: (e["rate"], e["mark_price"])
            for e in json.loads(raw)
            if e["venue"] == venue
        }
        output[venue] = [scenario(bars, events, d, ledger[venue] if d == 0 else None) for d in DELAYS]
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("out/paper-cache"))
    cli.add_argument("--run", type=Path, required=True, help="Existing paper replay directory")
    cli.add_argument("--output", type=Path, required=True, help="New JSON report")
    args = cli.parse_args()
    result = analyze(args.cache, args.run)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    for venue, scenarios in result.items():
        for s in scenarios:
            totals = s["totals"]
            print(
                f"{venue} +{s['delay_bars']}m  closed {s['closed']}  gross {totals['gross']:+.2f}R  "
                f"net {totals['net']:+.2f}R  max DD {s['max_drawdown']:.2f}R"
            )
