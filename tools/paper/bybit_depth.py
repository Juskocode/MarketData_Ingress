"""Reconstruct BTCUSDT BBOs from Bybit's daily public 500-level JSONL ZIP."""

from array import array
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa

DAY_MS = 86_400_000
COLUMNS = ("time_ms", "bid", "ask", "bid_size", "ask_size")


def _apply(levels, changes, top, bid):
    # Size is absolute. Recompute the extreme only when the old top goes away.
    for p, q in changes:
        price, size = float(p), float(q)
        if not (price > 0 and isfinite(price) and size >= 0 and isfinite(size)):
            raise ValueError("Invalid Bybit price or amount")
        if size:
            levels[price] = size
            if price > top if bid else price < top:
                top = price
        else:
            levels.pop(price, None)
    if levels and top not in levels:
        top = max(levels) if bid else min(levels)
    return top


def read_bybit(path: Path, start_ms: int):
    """Emit the last valid book per exchange millisecond in a UTC day.

    A gap in u, a non-increasing seq, or an incoherent book invalidates the
    stream through the next snapshot. seq spans other channels and can jump.
    Use invalid_intervals_ms to block as-of joins across known gaps.
    """
    if start_ms % DAY_MS:
        raise ValueError("Expected UTC midnight in milliseconds")
    end = start_ms + DAY_MS
    cols = [array("q")] + [array("d") for _ in range(4)]
    timestamps = cols[0]
    bids, asks = {}, {}
    bid, ask = 0.0, float("inf")
    prior_u = prior_seq = prior_ts = -1
    gaps = []
    lost = None
    valid = False
    messages = snapshots = breaks = bad_books = skipped = spill = ties = 0
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 1 or members[0].is_dir() or members[0].file_size > 4_000_000_000:
            raise ValueError("Expected one bounded JSONL stream in Bybit ZIP")
        with archive.open(members[0]) as stream:
            for raw in stream:
                msg = json.loads(raw.decode("utf-8"))
                kind, ts, data = msg["type"], msg["ts"], msg["data"]
                u, seq = data["u"], data["seq"]
                if msg["topic"] != "orderbook.500.BTCUSDT" or data["s"] != "BTCUSDT":
                    raise ValueError("Unexpected Bybit instrument or depth")
                if kind not in ("snapshot", "delta"):
                    raise ValueError("Unknown Bybit event kind")
                if (
                    type(ts) is not int
                    or type(u) is not int
                    or type(seq) is not int
                    or min(ts, u, seq) < 0
                ):
                    raise ValueError("Invalid Bybit timestamp or identifiers")
                if ts < prior_ts:
                    raise ValueError("Bybit timestamps went backwards")
                messages += 1
                ties += ts == prior_ts
                prior_ts = ts
                if ts >= end:
                    spill += 1
                    continue
                if kind == "snapshot":
                    snapshots += 1
                    bids.clear()
                    asks.clear()
                    bid, ask = 0.0, float("inf")
                    valid = True
                elif valid and (u != prior_u + 1 or seq <= prior_seq):
                    breaks += 1
                    valid = False
                prior_u, prior_seq = u, seq
                if valid:
                    bid = _apply(bids, data["b"], bid, True)
                    ask = _apply(asks, data["a"], ask, False)
                    if not bids or not asks or bid >= ask or max(len(bids), len(asks)) > 500:
                        bad_books += 1
                        valid = False
                if not valid:
                    skipped += 1
                    if lost is None:
                        lost = max(start_ms, ts)
                    if timestamps and ts == timestamps[-1]:
                        for col in cols:
                            col.pop()
                    continue
                if lost is not None:
                    if ts > lost:
                        gaps.append([lost, ts])
                    lost = None
                if ts < start_ms:
                    continue
                if timestamps and timestamps[-1] == ts:
                    for col in cols:
                        col.pop()
                for col, value in zip(cols, (ts, bid, ask, bids[bid], asks[ask])):
                    col.append(value)
    if lost is not None:
        gaps.append([lost, end])
    if not timestamps:
        raise ValueError("No usable Bybit quotes for the requested UTC day")
    times = np.asarray(timestamps)
    deltas = np.diff(times)
    stats = dict(
        messages=messages,
        snapshots=snapshots,
        discontinuities=breaks,
        invalid_books=bad_books,
        discarded=skipped,
        spill=spill,
        tied_ms=ties,
        invalid_intervals_ms=gaps,
        rows=len(times),
        first_ms=int(times[0]),
        last_ms=int(times[-1]),
        leading_gap_ms=int(times[0]) - start_ms,
        trailing_gap_ms=end - int(times[-1]),
        max_gap_ms=int(deltas.max()) if len(deltas) else 0,
        gaps_over_1s=int(np.count_nonzero(deltas > 1000)),
    )
    table = pa.Table.from_arrays([pa.array(np.asarray(col)) for col in cols], names=list(COLUMNS))
    return table, stats
