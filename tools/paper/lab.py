#!/usr/bin/env python3
"""Build a self-contained research note from daily spread summaries and breakout checks."""
import argparse
import json
from pathlib import Path

from spread import DELAYS_NS, SPREAD_CASES

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def build(books, stress, checks):
    """Include aggregates only. Never embed raw quotes, ledgers or local diagnostics paths."""
    if sorted(x["day"] for x in books) != ["2025-01-01", "2025-02-01"]:
        raise ValueError("Both pinned UTC quote days are required")
    for day in books:
        if [(r["binance_ns"], r["bybit_ns"], r["clock"]) for r in day["scenarios"]] != SPREAD_CASES:
            raise ValueError("Missing delay scenarios")
        for r in day["scenarios"]:
            if (
                r["paired"] + r["orphans"] + r["neither"] != day["screen"]["signals"]
                or r["closed"] + r["unresolved_pairs"] != r["paired"]
                or r["unresolved_orphans"] + r["unresolved_pairs"] != r["unresolved"]
            ):
                raise ValueError("Entry and close counts do not reconcile")
    names = [
        "runtime",
        "feed",
        "account",
        "snapshot",
        "funding",
        "Binance native",
        "Binance paper",
        "Bybit native",
        "Bybit paper",
    ]
    if [r["check"] for r in checks] != names or any(r["ok"] is not True for r in checks):
        raise ValueError(
            "Run doctor.py --self-test --output RUN --json and resolve failed checks first"
        )
    for venue in ("Binance", "Bybit"):
        if [r["delay_bars"] for r in stress[venue]] != [0, 1, 2, 5]:
            raise ValueError("Missing delay stress cases")
    months = [read(HERE / "results" / (month + ".json")) for month in ("2023-07", "2023-09")]
    grid = [(a, b) for a in DELAYS_NS for b in DELAYS_NS]
    for m in months:
        if (
            tuple(m["delays_ns"]) != DELAYS_NS
            or [(r["binance_ns"], r["bybit_ns"]) for r in m["scenarios"]] != grid
        ):
            raise ValueError("Incomplete nanosecond delay grid")
    payload = dict(
        days=sorted(books, key=lambda x: x["day"]), stress=stress, checks=checks, months=months
    )
    page = (HERE / "lab.html").read_text(encoding="utf-8")
    page = page.replace("<!--MONTH-->", (HERE / "month.html").read_text(encoding="utf-8"))
    page = page.replace("/*MONTH_STYLES*/", (HERE / "month.css").read_text(encoding="utf-8"))
    page = page.replace(
        "/*LOGIC*/",
        "\n".join((HERE / f).read_text(encoding="utf-8") for f in ("lab.js", "month.js")),
    )
    return page.replace(
        "/*DATA*/",
        json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summaries", type=Path, nargs=2, required=True)
    cli.add_argument("--stress", type=Path, required=True)
    cli.add_argument("--checks", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    page = build([read(p) for p in args.summaries], read(args.stress), read(args.checks))
    with args.output.open("x", encoding="utf-8") as file:
        file.write(page)
