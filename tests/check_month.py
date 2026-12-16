#!/usr/bin/env python3
"""Reconcile calendar-month BTCUSDT one-leg ledgers, separately for every delay pair."""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
from itertools import product
import json
from pathlib import Path

VENUES = ("Binance", "Bybit")
DELAYS_NS = (
    0,
    10,
    100,
    1_000,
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
CASES = set(product(DELAYS_NS, repeat=2))
RECOVERY_NS = {250_000_000 * attempt for attempt in range(1, 6)}
CASH = ("gross_usdt", "cost_usdt", "net_usdt")
HEADER = [
    "decision_us",
    "binance_ns",
    "bybit_ns",
    "filled_venue",
    "side",
    "miss",
    "entry",
    "exit",
    "exposure_ns",
    *CASH,
]
ZERO = Decimal(0)
EPSILON = Decimal("1e-8")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def amount(raw):
    value = Decimal(raw)
    require(value.is_finite(), "Nonfinite decimal")
    return value


def nanoseconds(raw):
    require(raw.isascii() and raw.isdecimal(), f"Expected integer nanoseconds, found {raw!r}")
    return int(raw)


def compare(actual, expected, context):
    for key, value in expected.items():
        found = actual[key]
        if isinstance(value, Decimal):
            ok = type(found) in (str, int, Decimal) and abs(amount(found) - value) <= EPSILON
        else:
            ok = type(found) is type(value) and found == value
        require(ok, f"{context}: {key} expected {value}, found {found}")


def empty():
    def base():
        return dict(orphans=0, unresolved_orphans=0, gross_usdt=ZERO, cost_usdt=ZERO, net_usdt=ZERO)

    return dict(
        base(),
        losses=0,
        loss_usdt=ZERO,
        gain_usdt=ZERO,
        worst_usdt=None,
        by_venue={venue: base() for venue in VENUES},
    )


def add(stats, venue, cash):
    for bucket in (stats, stats["by_venue"][venue]):
        bucket["orphans"] += 1
        if cash is None:
            bucket["unresolved_orphans"] += 1
        else:
            for field, value in cash.items():
                bucket[field] += value
    if cash is not None:
        net = cash["net_usdt"]
        stats["losses"] += int(net < 0)
        stats["loss_usdt"] += min(net, ZERO)
        stats["gain_usdt"] += max(net, ZERO)
        if stats["worst_usdt"] is None or net < stats["worst_usdt"]:
            stats["worst_usdt"] = net


def decode(row, delays):
    require(row["filled_venue"] in VENUES and row["side"] in ("buy", "sell"), "Invalid filled leg")
    require(row["miss"] in ("thin", "stale"), "Invalid miss reason")
    entry = amount(row["entry"])
    require(entry > 0, "Invalid entry price")
    if row["exit"] == "":
        require(all(row[k] == "" for k in HEADER[7:]), "Unresolved orphan has booked values")
        return None
    price = amount(row["exit"])
    require(price > 0, "Invalid exit price")
    # Outbound latency on the filled venue cancels in exit arrival minus entry arrival.
    elapsed = nanoseconds(row["exposure_ns"]) - max(delays)
    require(elapsed in RECOVERY_NS, "Impossible exposure time")
    signed_qty = Decimal("0.01") if row["side"] == "buy" else Decimal("-0.01")
    gross = signed_qty * (price - entry)
    cost = abs(signed_qty) * (entry + price) * Decimal("0.0006")
    result = dict(gross_usdt=gross, cost_usdt=cost, net_usdt=gross - cost)
    compare(row, result, "fill arithmetic")
    return result


def scenarios(rows, expected, label):
    seen = set()
    for row in rows:
        key = row.get("binance_ns"), row.get("bybit_ns")
        require(
            all(type(d) is int for d in key) and key in CASES and key not in seen,
            f"{label}: unknown or repeated delay {key}",
        )
        seen.add(key)
        ctx = f"{label} {key}"
        totals = expected[key]
        compare(row, {k: v for k, v in totals.items() if k != "by_venue"}, ctx)
        require(set(row["by_venue"]) == set(VENUES), f"{ctx}: incorrect venue coverage")
        for venue in VENUES:
            compare(row["by_venue"][venue], totals["by_venue"][venue], f"{ctx} {venue}")
    require(seen == CASES, f"{label}: incomplete delay grid")


def verify(out):
    report = json.loads((out / "month.json").read_bytes(), parse_float=Decimal)
    calendar = {"2023-07": 31, "2023-09": 30}
    require(report["month"] in calendar, "Unexpected calendar month")
    expected = {f"{report['month']}-{i:02}" for i in range(1, calendar[report["month"]] + 1)}
    days = report["days"]
    require(
        len(days) == len(expected) and {r["day"] for r in days} == expected,
        "Incomplete or repeated UTC days",
    )
    ledgers = out / "ledgers"
    require({p.stem for p in ledgers.glob("*.csv")} == expected, "Incorrect daily CSV coverage")
    month = {case: empty() for case in CASES}
    for day in days:
        date = day["day"]
        start = (
            int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()) * 1_000_000
        )
        totals = {case: empty() for case in CASES}
        seen = set()
        with (ledgers / f"{date}.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file, strict=True)
            require(reader.fieldnames == HEADER, f"{date}: unexpected ledger schema")
            for row in reader:
                try:
                    require(None not in row and None not in row.values(), "Malformed CSV row")
                    t = int(row["decision_us"])
                    pair = nanoseconds(row["binance_ns"]), nanoseconds(row["bybit_ns"])
                    require(
                        start <= t < start + 86_400_000_000 and pair in CASES,
                        "Wrong UTC day or delays",
                    )
                    require((t, pair) not in seen, "Duplicate one-leg attempt")
                    seen.add((t, pair))
                    cash = decode(row, pair)
                    for bucket in (totals[pair], month[pair]):
                        add(bucket, row["filled_venue"], cash)
                except (ArithmeticError, ValueError, TypeError) as error:
                    raise ValueError(f"{date}.csv:{reader.line_num}: {error}") from error
        require(
            type(day["signals"]) is int and len({t for t, _ in seen}) <= day["signals"],
            f"{date}: orphan decisions exceed signals",
        )
        scenarios(day["scenarios"], totals, date)
    scenarios(report["scenarios"], month, "month")
    print(
        f"Verified {len(days)} UTC days × {len(CASES)} delay pairs and {len(CASES)} monthly totals."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out", type=Path, required=True, help="Directory with month.json and ledgers/"
    )
    args = cli.parse_args()
    try:
        verify(args.out)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error) as error:
        cli.exit(1, f"Monthly reconciliation failed: {error}\n")
