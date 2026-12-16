"""Reduce a verified month to public statistics for the offline lab."""

import argparse
import json
from math import isclose
from pathlib import Path

from month import CASES, COSTS
from month_books import calendar
from spread import VENUES

DAILY = ("orphans", "unresolved_orphans", "gross_usdt", "cost_usdt", "thin", "paired", "neither")


def coverage(days, venue):
    """Stitch holes split by midnight. Report only absences longer than one minute."""
    health = [d["health"][venue] for d in days]
    holes = []
    for feed in health:
        for start, end in feed["gaps_over_minute"]:
            if holes and start == holes[-1][1]:
                holes[-1][1] = end
            else:
                holes.append([start, end])
    return dict(
        messages=sum(f["messages"] for f in health),
        changes=sum(f["changes"] for f in health),
        holes=holes,
    )


def compact(report):
    dates = calendar(report["month"])
    days = report["days"]
    if tuple(d["day"] for d in days) != dates or report["signals"] != sum(
        d["signals"] for d in days
    ):
        raise ValueError("Missing days or inconsistent signal count")
    for d in [report, *days]:
        if tuple((r["binance_ms"], r["bybit_ms"]) for r in d["scenarios"]) != CASES:
            raise ValueError("Incomplete or reordered delay grid")
        for r in d["scenarios"]:
            if (
                r["paired"] + r["orphans"] + r["neither"] != d["signals"]
                or not 0 <= r["unresolved_orphans"] <= r["orphans"]
                or not 0 <= r["unresolved_pairs"] <= r["paired"]
            ):
                raise ValueError("Unbalanced fills")
    rows = []
    for i, row in enumerate(report["scenarios"]):
        daily = [d["scenarios"][i] for d in days]
        for key in (*DAILY, "unresolved_pairs", "net_usdt"):
            if not isclose(row[key], sum(r[key] for r in daily), rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Daily totals disagree for {key}")
        if tuple(c["bp"] for c in row["costs"]) != COSTS:
            raise ValueError("Missing repricing scenarios")
        for c in row["costs"]:
            net = row["gross_usdt"] - row["cost_usdt"] * c["bp"] / report["cost_per_fill_bp"]
            if not isclose(net, c["loss_usdt"] + c["gain_usdt"], abs_tol=1e-8):
                raise ValueError("Inconsistent cost curve")
        rows.append(dict(row, daily=[[r[k] for k in DAILY] for r in daily]))
    view = {k: v for k, v in report.items() if k not in ("days", "scenarios")}
    view.update(
        dates=dates,
        daily_fields=DAILY,
        scenarios=rows,
        health={v: coverage(days, v) for v in VENUES},
        fresh=sum(d["screen"]["fresh"] for d in days),
        ticks=sum(d["screen"]["ticks"] for d in days),
        attempts=[d["signals"] for d in days],
    )
    return view


def encode(data):
    """Round cash for display only after pooling. Keep one reviewable line per scenario."""

    def rounded(x):
        if isinstance(x, float):
            return round(x, 9)
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [rounded(v) for v in x]
        return x

    def line(x):
        return json.dumps(rounded(x), allow_nan=False, separators=(",", ":"), sort_keys=True)

    header = line({k: v for k, v in data.items() if k != "scenarios"})[:-1]
    return header + ',"scenarios":[\n' + ",\n".join(map(line, data["scenarios"])) + "\n]}\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path, help="month.json verified by tests/check_month.py")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    output = encode(compact(json.loads(args.report.read_bytes())))
    with args.output.open("x", encoding="utf-8") as file:
        file.write(output)
