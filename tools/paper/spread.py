#!/usr/bin/env python3
"""Replay two linear BTCUSDT books with receipt-time signals and independent arrival clocks."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import tardis_quotes

US = 1_000_000
DAY = 86400 * US
VENUES = ("Binance", "Bybit")
GRID = 100_000
AGE = 250_000
GAP = 2.0
SIZE = 0.01
COOLDOWN = 10 * US
HOLD = 5 * US
COST_BP = 6.0  # assumed fee 5 + slippage 1 per fill
NS_PER_US = 1_000
NS_PER_MS = 1_000_000
ACK_NS = 250 * NS_PER_MS
DELAYS_NS = (
    0,
    10,
    100,
    1_000,
    10_000,
    100_000,
    *(ms * NS_PER_MS for ms in (1, 10, 25, 100, 250, 500, 1000)),
)
SPREAD_CASES = [(d, d, "event") for d in DELAYS_NS] + [
    (25_000_000, 250_000_000, "event"),
    (250_000_000, 25_000_000, "event"),
    (100_000_000, 100_000_000, "receipt"),
]
COLUMNS = ("event_us", "receipt_us", "bid", "ask", "bid_size", "ask_size")


@dataclass(frozen=True)
class Book:
    event: np.ndarray
    receipt: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray

    @classmethod
    def load(cls, file, start):
        table = pq.ParquetFile(file).read()
        day = datetime.fromtimestamp(start // US, timezone.utc).date().isoformat()
        stats = tardis_quotes.diagnose(table, start)
        if stats["columns_sha256"] != tardis_quotes.PINS[day][file.stem][1]:
            raise ValueError(f"{file.stem}: unexpected normalized book for {day}")
        return cls(*(table[k].to_numpy() for k in COLUMNS))

    def health(self):
        lag = (self.receipt - self.event) / 1000
        gaps = np.diff(self.receipt) / 1000
        return dict(
            rows=len(lag),
            p50_ms=float(np.median(lag)),
            p99_ms=float(np.percentile(lag, 99)),
            max_gap_ms=float(gaps.max(initial=0)),
            gaps_over_250ms=int((gaps > AGE / 1000).sum()),
            event_ties=int((np.diff(self.event) == 0).sum()),
        )

    def asof(self, when, clock):
        """Stable last update at or before each cut. The mask rejects pre-history."""
        if clock not in ("receipt", "event"):
            raise ValueError("Unknown quote clock")
        times = self.receipt if clock == "receipt" else self.event
        i = np.searchsorted(times, when, side="right") - 1
        safe = i.clip(min=0)
        return safe, (i >= 0) & (when - self.event[safe] <= AGE)


@dataclass(frozen=True)
class Signals:
    when: np.ndarray
    direction: np.ndarray  # +1 buys Binance, -1 buys Bybit
    gap: np.ndarray
    reference: np.ndarray  # average of the two indicated prices, kept fixed across scenarios


def select(books, ticks):
    """No execution-time data may affect the opportunity set."""
    a, b = books
    i, fa = a.asof(ticks, "receipt")
    j, fb = b.asof(ticks, "receipt")
    # The larger cross determines the direction. At most one can be positive.
    buy_a = b.bid[j] - a.ask[i] >= a.bid[i] - b.ask[j]
    buy = np.where(buy_a, a.ask[i], b.ask[j])
    sell = np.where(buy_a, b.bid[j], a.bid[i])
    depth = np.where(
        buy_a, np.minimum(a.ask_size[i], b.bid_size[j]), np.minimum(a.bid_size[i], b.ask_size[j])
    )
    ref = (buy + sell) / 2
    gap = (sell - buy) * 1e4 / ref
    fresh = fa & fb
    adequate = fresh & (depth >= SIZE)
    # No attempt can reach a scheduled 8h funding instant or the next UTC day.
    safe = ticks % (28800 * US) < 28800 * US - COOLDOWN
    eligible = adequate & safe & (gap >= GAP)
    keep = []
    next_time = 0
    for k in np.flatnonzero(eligible):
        if ticks[k] >= next_time:
            keep.append(k)
            next_time = int(ticks[k]) + COOLDOWN
    k = np.array(keep, dtype=int)
    stats = dict(
        ticks=len(ticks),
        fresh=int(fresh.sum()),
        sized=int(adequate.sum()),
        positive=int((adequate & (gap > 0)).sum()),
        qualified=int(eligible.sum()),
        over_24bp=int((adequate & safe & (gap >= 24)).sum()),
        largest_bp=float(gap[adequate].max()) if adequate.any() else None,
        signals=len(k),
        buy_binance=int(buy_a[k].sum()),
    )
    return Signals(ticks[k], np.where(buy_a[k], 1, -1), gap[k], ref[k]), stats


def take(book, when_ns, side, clock):
    """Look up on the source clock, then test quote age at the exact order time."""
    i, fresh = book.asof(when_ns // NS_PER_US, clock)
    # A quote exactly 250 ms old at the floored timestamp can expire 1 ns later.
    fresh &= when_ns - book.event[i] * NS_PER_US <= AGE * NS_PER_US
    buy = side > 0
    depth = np.where(buy, book.ask_size[i], book.bid_size[i])
    price = np.where(buy, book.ask[i], book.bid[i])
    status = np.where(~fresh, "stale", np.where(depth < SIZE, "thin", "filled"))
    return price, status


def simulate(books, s, delay_ms, clock="event"):
    """Compatibility entry point for callers that supply whole milliseconds."""
    if not all(type(ms) is int for ms in delay_ms):
        raise ValueError("Use simulate_ns for sub-millisecond delays")
    return simulate_ns(books, s, tuple(ms * NS_PER_MS for ms in delay_ms), clock)


def simulate_ns(books, s, delay_ns, clock="event"):
    """Model arrivals and elapsed times as int64 ns. Keep quote and signal inputs in µs."""
    if (
        clock not in ("event", "receipt")
        or len(delay_ns) != 2
        or not all(type(n) is int and 0 <= n <= 1_000_000_000 for n in delay_ns)
    ):
        raise ValueError("Expected two integer delays in 0..1,000,000,000 ns and a valid clock")
    start_ns = s.when * NS_PER_US
    sides = [s.direction, -s.direction]
    entries = [take(b, start_ns + d, side, clock) for b, d, side in zip(books, delay_ns, sides)]
    fills = np.array([status == "filled" for _, status in entries])
    paired = fills.all(axis=0)
    orphan = fills.sum(axis=0) == 1
    # Hold a pair from the slower arrival. Allow 250ms for an orphan acknowledgement.
    close = start_ns + max(delay_ns) + np.where(paired, HOLD * NS_PER_US, ACK_NS)
    gross = np.zeros(len(s.when))
    turnover = np.zeros_like(gross)
    unresolved = np.zeros_like(paired)
    retried = np.zeros_like(paired)
    exits, exit_prices, durations = [], [], []
    for b, d, side, (entry, _), filled in zip(books, delay_ns, sides, entries, fills):
        exit_price, reason = take(b, close + d, -side, clock)
        elapsed = close - start_ns
        retry = filled & (reason != "filled")
        retried |= retry
        # A single outstanding close is retried at fixed 250ms intervals, independently.
        for n in range(1, 5):
            if not retry.any():
                break
            quote, status = take(b, close + d + n * ACK_NS, -side, clock)
            elapsed[retry] += ACK_NS
            exit_price[retry] = quote[retry]
            reason[retry] = status[retry]
            retry &= status != "filled"
        unresolved |= retry
        exits.append(np.where(~filled, "none", reason))
        exited = filled & ~retry
        exit_prices.append(np.where(exited, exit_price, np.nan))
        durations.append(np.where(exited, elapsed, -1))
        gross += np.where(filled, side * (exit_price - entry), 0)
        turnover += np.where(filled, entry + exit_price, 0)
    opened = paired | orphan
    done = opened & ~unresolved
    gross_bp = np.where(done, gross * 1e4 / s.reference, np.nan)
    units = np.where(done, turnover / s.reference, np.nan)
    entry_bp = np.where(
        paired, (entries[1][0] - entries[0][0]) * s.direction * 1e4 / s.reference, np.nan
    )
    return dict(
        paired=paired,
        orphan=orphan,
        unresolved=unresolved,
        retried=retried,
        entry_bp=entry_bp,
        gross_bp=gross_bp,
        units=units,
        net_bp=gross_bp - COST_BP * units,
        entry_status=[st for _, st in entries],
        entry_prices=[np.where(st == "filled", price, np.nan) for price, st in entries],
        exit_prices=exit_prices,
        exposure_ns=durations,
        exit_status=exits,
    )


def mean(a):
    return float(a.mean()) if len(a) else None


def summarize(s, run, baseline):
    pair = run["paired"]
    resolved = np.isfinite(run["net_bp"])
    closed = pair & resolved
    matched = closed & baseline["paired"] & np.isfinite(baseline["net_bp"])
    gross, net = run["gross_bp"][closed], run["net_bp"][closed]
    units = run["units"][closed]
    usd = run["net_bp"] * s.reference * SIZE / 1e4
    stats = dict(
        paired=int(pair.sum()),
        orphans=int(run["orphan"].sum()),
        neither=int((~(pair | run["orphan"])).sum()),
        retry=int(run["retried"].sum()),
        unresolved=int(run["unresolved"].sum()),
        unresolved_pairs=int((pair & ~resolved).sum()),
        unresolved_orphans=int((run["orphan"] & ~resolved).sum()),
        closed_signal_bp=mean(s.gap[closed]),
        closed_entry_bp=mean(run["entry_bp"][closed]),
        break_even_bp=float(gross.sum() / units.sum()) if len(gross) else None,
        closed=int(closed.sum()),
        positive_entry=int((run["entry_bp"] > 0).sum()),
        entry_bp=mean(run["entry_bp"][pair]),
        indicated_bp=mean(s.gap[pair]),
        gross_bp=mean(gross),
        net_bp=mean(net),
        wins=int((net > 0).sum()),
        closed_pair_usdt=float(usd[closed].sum()),
        recovered_orphan_usdt=float(usd[run["orphan"] & resolved].sum()),
        net_p05_bp=float(np.percentile(net, 5)) if len(net) else None,
        matched=int(matched.sum()),
        delta_bp=mean(run["net_bp"][matched] - baseline["net_bp"][matched]),
        cost_curve=[
            dict(bps=c, mean_bp=mean(gross - c * units), wins=int(((gross - c * units) > 0).sum()))
            for c in (0, 0.5, 1, 2, 4, 6, 8)
        ],
        failures={
            v: {reason: int((st == reason).sum()) for reason in ("thin", "stale")}
            for v, st in zip(VENUES, run["entry_status"])
        },
    )
    if stats["paired"] + stats["orphans"] + stats["neither"] != len(s.when):
        raise ValueError("Inconsistent attempts")
    return stats


def write_ledger(path, s, run):
    """Keep row-level attribution local. Publish only aggregate reports."""
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "decision_us",
                "buy_venue",
                "gap_bp",
                "entry_A",
                "entry_B",
                "exit_A",
                "exit_B",
                "retried",
                "unresolved",
                "entry_bp",
                "gross_bp",
                "net_bp",
            ]
        )
        for i, t in enumerate(s.when):
            writer.writerow(
                [
                    int(t),
                    VENUES[int(s.direction[i] < 0)],
                    s.gap[i],
                    *[x[i] for x in run["entry_status"] + run["exit_status"]],
                    int(run["retried"][i]),
                    int(run["unresolved"][i]),
                    *[
                        run[k][i] if np.isfinite(run[k][i]) else ""
                        for k in ("entry_bp", "gross_bp", "net_bp")
                    ],
                ]
            )


def run_day(folder, start, out):
    books = [Book.load(folder / f"{v}.parquet", start) for v in VENUES]
    s, screen = select(books, np.arange(start, start + DAY, GRID, dtype=np.int64))
    summary = dict(
        health={v: b.health() for v, b in zip(VENUES, books)}, screen=screen, scenarios=[]
    )
    baseline = simulate_ns(books, s, (0, 0))
    for a, b, clock in SPREAD_CASES:
        result = simulate_ns(books, s, (a, b), clock)
        row = dict(binance_ns=a, bybit_ns=b, clock=clock, **summarize(s, result, baseline))
        summary["scenarios"].append(row)
        write_ledger(out / f"{clock}-{a}ns-{b}ns.csv", s, result)
        print(
            clock,
            a,
            b,
            "signals",
            len(s.when),
            "pairs",
            row["closed"],
            "orphans",
            row["orphans"],
            "unresolved",
            row["unresolved"],
            "gross bp",
            row["gross_bp"],
            "net bp",
            row["net_bp"],
        )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--books", type=Path, required=True, help="Directory with two verified Parquet books"
    )
    cli.add_argument(
        "--day",
        type=date.fromisoformat,
        choices=[date.fromisoformat(k) for k in tardis_quotes.PINS],
        required=True,
    )
    cli.add_argument(
        "--out", type=Path, required=True, help="New directory for report and private ledgers"
    )
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = int(datetime.combine(args.day, datetime.min.time(), timezone.utc).timestamp()) * US
    report = run_day(args.books, start, args.out)
    report.update(
        day=args.day.isoformat(),
        symbol="BTCUSDT",
        size_btc=SIZE,
        hold_s=HOLD / US,
        freshness_ms=AGE / 1000,
        min_gap_bp=GAP,
        grid_ms=GRID / 1000,
        cost_per_fill_bp=COST_BP,
    )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
