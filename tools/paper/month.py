#!/usr/bin/env python3
"""Replay a UTC calendar month across a Cartesian grid of venue delays. No order routing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from month_books import MONTHS, FEED_MS, calendar, load_day, start_ms
from spread import (
    AGE,
    COST_BP,
    DAY,
    DELAYS_NS,
    GAP,
    GRID,
    SIZE,
    VENUES,
    select,
    simulate_ns,
    ACK_NS,
    NS_PER_MS,
)

CASES = tuple(product(DELAYS_NS, repeat=2))
COSTS = (0, 0.5, 1, 2, 4, COST_BP, 8)
HEADER = (
    "decision_us",
    "binance_ns",
    "bybit_ns",
    "filled_venue",
    "side",
    "miss",
    "entry",
    "exit",
    "exposure_ns",
    "gross_usdt",
    "cost_usdt",
    "net_usdt",
)
# One row per single fill, including unknown outcomes. Never pool different delay cases.
DTYPE = [("venue", "i1"), ("thin", "?"), ("ns", "i8"), ("gross", "f8"), ("cost", "f8")]


def recoveries(signals, run, case, ledger):
    """Emit a private price-level audit trail and retain only the cash flows for pooling."""
    rows = []
    for i in np.flatnonzero(run["orphan"]):
        v = int(run["entry_status"][1][i] == "filled")
        side = signals.direction[i] * (1 if v == 0 else -1)
        miss = run["entry_status"][1 - v][i]
        entry = run["entry_prices"][v][i]
        exit_price = run["exit_prices"][v][i]
        ns = run["exposure_ns"][v][i]
        gross = side * SIZE * (exit_price - entry)
        cost = SIZE * (entry + exit_price) * COST_BP / 1e4
        resolved = not run["unresolved"][i]
        if resolved != (ns >= 0 and np.isfinite(exit_price)):
            raise ValueError("Missing or fabricated recovery")
        if resolved and not np.isclose(
            gross - cost, run["net_bp"][i] * SIZE * signals.reference[i] / 1e4, atol=1e-10, rtol=0
        ):
            raise ValueError("Cash and normalized returns disagree")
        tail = (exit_price, ns, gross, cost, gross - cost) if resolved else ("",) * 5
        ledger.writerow(
            (signals.when[i], *case, VENUES[v], "buy" if side > 0 else "sell", miss, entry, *tail)
        )
        rows.append((v, miss == "thin", ns, gross, cost))
    return np.array(rows, dtype=DTYPE)


def cash(rows):
    known = rows[rows["ns"] >= 0]
    gross, cost = float(known["gross"].sum()), float(known["cost"].sum())
    return dict(
        orphans=len(rows),
        unresolved_orphans=len(rows) - len(known),
        gross_usdt=gross,
        cost_usdt=cost,
        net_usdt=gross - cost,
    )


def distribution(rows, bp):
    net = rows["gross"] - rows["cost"] * (bp / COST_BP)
    losing = net < 0
    return dict(
        losses=int(losing.sum()),
        loss_usdt=float(net[losing].sum()),
        gain_usdt=float(net[~losing].sum()),
        worst_usdt=float(net.min()) if len(net) else None,
        p05_usdt=float(np.percentile(net, 5)) if len(net) else None,
    )


def aggregate(case, rows, paired, neither, unclosed, monthly=False):
    a, b = case
    known = rows[rows["ns"] >= 0]
    stats = dict(
        binance_ns=a,
        bybit_ns=b,
        paired=paired,
        neither=neither,
        unresolved_pairs=unclosed,
        **cash(rows),
        **distribution(known, COST_BP),
        thin=int(rows["thin"].sum()),
        # Count recoveries that required a retry. Unknown exits are separate.
        retries=int((known["ns"] > max(case) + ACK_NS).sum()),
        by_venue={v: cash(rows[rows["venue"] == i]) for i, v in enumerate(VENUES)},
    )
    if monthly:
        stats.update(
            costs=[dict(bp=bp, **distribution(known, bp)) for bp in COSTS],
            mean_ns=float(known["ns"].mean()) if len(known) else None,
            max_ns=int(known["ns"].max()) if len(known) else None,
        )
    return stats


def replay(day, cache, out, offline, phase_ms=0):
    if cache is None:
        with TemporaryDirectory(dir=out) as tmp:
            books, health = load_day(day, Path(tmp), False)
    else:
        books, health = load_day(day, cache, offline)
    start = start_ms(day) * 1000
    ticks = np.arange(start + phase_ms * 1000, start + DAY, GRID, dtype=np.int64)
    signals, screen = select(books, ticks)
    summary = dict(day=day, signals=len(signals.when), health=health, screen=screen, scenarios=[])
    flows = []
    with (out / "ledgers" / f"{day}.csv").open("x", newline="") as file:
        ledger = csv.writer(file)
        ledger.writerow(HEADER)
        for case in CASES:
            run = simulate_ns(books, signals, case)
            rows = recoveries(signals, run, case, ledger)
            paired = int(run["paired"].sum())
            neither = int((~(run["paired"] | run["orphan"])).sum())
            if paired + len(rows) + neither != len(signals.when):
                raise ValueError("Unbalanced entries")
            unclosed = int((run["paired"] & run["unresolved"]).sum())
            summary["scenarios"].append(aggregate(case, rows, paired, neither, unclosed))
            flows.append(rows)
    print(day, len(signals.when), "signals across", len(CASES), "delay combinations", flush=True)
    return summary, flows


def pool(month, results, phase_ms=0):
    days, flows = zip(*results)
    if tuple(d["day"] for d in days) != calendar(month):
        raise ValueError("Expected the complete calendar in UTC order")
    scenarios = []
    for i, case in enumerate(CASES):
        counts = [
            sum(d["scenarios"][i][k] for d in days)
            for k in ("paired", "neither", "unresolved_pairs")
        ]
        scenarios.append(
            aggregate(case, np.concatenate([f[i] for f in flows]), *counts, monthly=True)
        )
    return dict(
        month=month,
        phase_ms=phase_ms,
        symbol="BTCUSDT",
        size_btc=SIZE,
        cost_per_fill_bp=COST_BP,
        min_gap_bp=GAP,
        grid_ms=GRID // 1000,
        freshness_ms=AGE // 1000,
        feed_ms=FEED_MS,
        delays_ns=DELAYS_NS,
        source_tick_ns=NS_PER_MS,
        signals=sum(d["signals"] for d in days),
        days=days,
        scenarios=scenarios,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out", type=Path, required=True, help="New report and private ledger directory"
    )
    cli.add_argument("--month", choices=MONTHS, required=True)
    cli.add_argument(
        "--phase-ms",
        choices=(0, 25, 50, 75),
        type=int,
        default=0,
        help="Offset the decision grid relative to midnight",
    )
    cli.add_argument(
        "--stream", action="store_true", help="Download into temporary per-day directories"
    )
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--offline", action="store_true", help="Only use cached ZIPs")
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = cli.parse_args()
    if args.stream and (args.offline or args.cache):
        cli.error("--stream cannot be combined with --offline or --cache")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "ledgers").mkdir()
    cache = None
    if not args.stream:
        cache = args.cache or Path("out") / "archives" / args.month
        cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as executor:
        tasks = [
            executor.submit(replay, d, cache, args.out, args.offline, args.phase_ms)
            for d in calendar(args.month)
        ]
        report = pool(args.month, (task.result() for task in tasks), args.phase_ms)
    (args.out / "month.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("Verify with python tests/check_month.py --out", args.out)
