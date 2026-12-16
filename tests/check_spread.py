#!/usr/bin/env python3
"""Read-only, scalar reconciliation of BTCUSDT spread ledgers against pinned quotes."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

VENUES = ("Binance", "Bybit")
COLUMNS = ["event_us", "receipt_us", "bid", "ask", "bid_size", "ask_size"]
WAITS_NS = (
    0,
    10,
    100,
    1000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    25_000_000,
    100_000_000,
    250_000_000,
    500_000_000,
    1_000_000_000,
)
CASES = [("event", d, d) for d in WAITS_NS] + [
    ("event", 25_000_000, 250_000_000),
    ("event", 250_000_000, 25_000_000),
    ("receipt", 100_000_000, 100_000_000),
]


def check(row, key, expected, context):
    actual = row[key]
    if isinstance(expected, Decimal):
        ok = abs(float(actual) - float(expected)) <= 1e-8
    else:
        ok = expected == actual
    if not ok:
        raise ValueError(f"{context}: {key} expected {expected}, found {actual}")


def signals(books, start):
    """Advance two receipt cursors without seeing later updates."""
    index = [-1, -1]
    ready = start
    for t in range(start, start + 86_400_000_000, 100_000):
        if t < ready or t % 28_800_000_000 >= 28_790_000_000:
            continue
        for v, book in enumerate(books):
            receipts = book[1]
            while index[v] + 1 < len(receipts) and receipts[index[v] + 1] <= t:
                index[v] += 1
        if min(index) < 0 or any(t - b[0][i] > 250_000 for b, i in zip(books, index)):
            continue
        for buy in (0, 1):
            a, b = books[buy], books[1 - buy]
            i, j = index[buy], index[1 - buy]
            ask, bid = a[3][i], b[2][j]
            if min(a[5][i], b[4][j]) < 0.01 or (bid - ask) * 10_000 < ask + bid:
                continue
            ask, bid = Decimal(str(ask)), Decimal(str(bid))
            ref = (ask + bid) / 2
            yield t, buy, ref, (bid - ask) * 10_000 / ref
            ready = t + 10_000_000
            break


def fill(book, clock, t_ns, buy):
    event, receipt, bid, ask, bid_qty, ask_qty = book
    t, remainder = divmod(t_ns, 1000)
    i = bisect_right(event if clock == "event" else receipt, t) - 1
    if i < 0 or (t - int(event[i]), remainder) > (250_000, 0):
        return "stale", None
    if (ask_qty if buy else bid_qty)[i] < 0.01:
        return "thin", None
    return "filled", Decimal(str((ask if buy else bid)[i]))


def verify_case(file, case, books, probes, summary, baseline):
    clock, a, b = case
    waits = [a, b]
    counts = Counter(paired=0, orphans=0, neither=0)
    pairs, gross, entries, matched = {}, [], [], []
    paired_usdt = orphan_usdt = Decimal(0)
    with file.open(newline="") as stream:
        ledger = list(csv.DictReader(stream))
    for (t, buy, ref, gap), row in zip(probes, ledger, strict=True):
        ctx = f"{file.name} at {t}"
        check(row, "decision_us", str(t), ctx)
        check(row, "buy_venue", VENUES[buy], ctx)
        check(row, "gap_bp", gap, ctx)
        legs = [fill(book, clock, t * 1000 + waits[v], v == buy) for v, book in enumerate(books)]
        n = sum(price is not None for _, price in legs)
        counts[("neither", "orphans", "paired")[n]] += 1
        if n == 2:
            entries.append((legs[1 - buy][1] - legs[buy][1]) * 10_000 / ref)
        check(row, "entry_bp", entries[-1] if n == 2 else "", ctx)
        cash = fees = Decimal(0)
        failed = retry = False
        for v, (state, entry) in enumerate(legs):
            suffix = "AB"[v]
            check(row, "entry_" + suffix, state, ctx)
            exit_state = "none"
            if entry is not None:
                close = (
                    t * 1000 + max(waits) + (5_000_000_000 if n == 2 else 250_000_000) + waits[v]
                )
                for k in range(5):
                    exit_state, price = fill(books[v], clock, close + k * 250_000_000, v != buy)
                    if price is not None:
                        cash += price - entry if v == buy else entry - price
                        fees += (entry + price) * Decimal("0.0006")
                        break
                    retry = True
                else:
                    failed = True
            check(row, "exit_" + suffix, exit_state, ctx)
        for key, flag in [("retried", retry), ("unresolved", failed)]:
            check(row, key, str(int(flag)), ctx)
        counts["retry"] += retry
        counts["unresolved"] += failed
        done = n and not failed
        check(row, "gross_bp", cash * 10_000 / ref if done else "", ctx)
        check(row, "net_bp", (cash - fees) * 10_000 / ref if done else "", ctx)
        if done and n == 2:
            paired_usdt += (cash - fees) / 100
            gross.append(cash * 10_000 / ref)
            pairs[t] = (cash - fees) * 10_000 / ref
            if baseline is not None and t in baseline:
                matched.append(pairs[t] - baseline[t])
        elif done:
            orphan_usdt += (cash - fees) / 100
    if baseline is None:
        matched = [Decimal(0)] * len(pairs)
    counts.update(
        closed=len(pairs),
        wins=sum(v > 0 for v in pairs.values()),
        matched=len(matched),
        positive_entry=sum(v > 0 for v in entries),
    )
    for key, amount in counts.items():
        check(summary, key, amount, file.name)
    check(summary, "closed_pair_usdt", paired_usdt, file.name)
    check(summary, "recovered_orphan_usdt", orphan_usdt, file.name)
    for key, values in [
        ("entry_bp", entries),
        ("gross_bp", gross),
        ("net_bp", pairs.values()),
        ("delta_bp", matched),
    ]:
        check(summary, key, mean(values) if values else None, file.name)
    return pairs


def verify(folder, out):
    report = json.loads((out / "summary.json").read_bytes())
    day = date.fromisoformat(report["day"])
    start = int(datetime.combine(day, datetime.min.time(), timezone.utc).timestamp()) * 1_000_000
    expected = dict(
        symbol="BTCUSDT",
        size_btc=0.01,
        hold_s=5,
        freshness_ms=250,
        min_gap_bp=2,
        grid_ms=100,
        cost_per_fill_bp=6,
    )
    for key, value in expected.items():
        check(report, key, value, "summary.json")
    books = []
    for venue in VENUES:
        table = pq.read_table(folder / f"{venue}.parquet", columns=COLUMNS)
        books.append([table[name].to_numpy() for name in COLUMNS])
    probes = list(signals(books, start))
    if not probes:
        raise ValueError("No matching probes. Check the receipt day and input books.")
    check(report["screen"], "signals", len(probes), "screen")
    check(report["screen"], "buy_binance", sum(v[1] == 0 for v in probes), "screen")
    rows = {(r["clock"], r["binance_ns"], r["bybit_ns"]): r for r in report["scenarios"]}
    if len(report["scenarios"]) != len(CASES) or set(rows) != set(CASES):
        raise ValueError(f"Expected {len(CASES)} distinct spread scenarios")
    baseline = None
    for case in CASES:
        path = out / "{}-{}ns-{}ns.csv".format(*case)
        result = verify_case(path, case, books, probes, rows[case], baseline)
        if baseline is None:
            baseline = result
    attempts = len(probes) * len(CASES)
    print(
        f"{day}: reconciled {len(probes):,} signals across {len(CASES)} ledgers ({attempts:,} attempts)"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--books", type=Path, required=True, help="Pinned Parquet books for this receipt day"
    )
    cli.add_argument(
        "--out", type=Path, required=True, help="Existing summary.json and CSV directory"
    )
    args = cli.parse_args()
    try:
        verify(args.books, args.out)
    except (OSError, KeyError, ValueError, TypeError) as error:
        cli.exit(1, f"Spread reconciliation failed: {error}\n")
