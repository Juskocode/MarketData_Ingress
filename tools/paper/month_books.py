"""Verify July and September 2023 BTCUSDT archives and reconstruct both public books."""

from datetime import date, datetime, timezone
from hashlib import file_digest
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv

from bybit_depth import read_bybit
from spread import Book, VENUES

MONTHS = {"2023-07": 31, "2023-09": 30}
DAY_MS = 86_400_000
FEED_MS = 25
BINANCE_FIELDS = [
    "update_id",
    "best_bid_price",
    "best_bid_qty",
    "best_ask_price",
    "best_ask_qty",
    "transaction_time",
    "event_time",
]


def calendar(month):
    return tuple(f"{month}-{d:02}" for d in range(1, MONTHS[month] + 1))


def start_ms(day):
    midnight = datetime.combine(date.fromisoformat(day), datetime.min.time(), timezone.utc)
    return int(midnight.timestamp()) * 1000


def urls(day):
    return (
        "https://data.binance.vision/data/futures/um/daily/bookTicker/BTCUSDT/"
        f"BTCUSDT-bookTicker-{day}.zip",
        f"https://quote-saver.bycsi.com/orderbook/linear/BTCUSDT/{day}_BTCUSDT_ob500.data.zip",
    )


def archive(cache, day, venue, offline):
    """Check hashes before unpacking. Each download is published only on success."""
    name = f"{venue}-{day[-2:]}.zip"
    pins = Path(__file__).with_name(day[:7] + ".sha256")
    expected = {key: sha for sha, key in (line.split() for line in pins.read_text().splitlines())}[
        name
    ]
    path = cache / name

    def verify(file):
        with file.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} failed its SHA-256 check")

    if path.exists() or offline:
        verify(path)
    else:
        with NamedTemporaryFile(dir=cache) as tmp:
            url = urls(day)[VENUES.index(venue)]
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--retry",
                    "3",
                    "--max-time",
                    "300",
                    "--max-filesize",
                    "500000000",
                    "--output",
                    tmp.name,
                    url,
                ],
                check=True,
            )
            verify(Path(tmp.name))
            path.hardlink_to(tmp.name)
    return path


def read_binance(path, start):
    """Read bookTicker in sequence, coalescing equal publication times across batches."""
    chunks = []
    previous_id = previous_time = messages = spill = 0
    types = [pa.int64(), *([pa.float64()] * 4), pa.int64(), pa.int64()]
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 1 or members[0].file_size > 4_000_000_000:
            raise ValueError("Expected one bounded Binance bookTicker stream")
        with archive.open(members[0]) as stream:
            reader = csv.open_csv(
                stream,
                read_options=csv.ReadOptions(block_size=8 << 20),
                convert_options=csv.ConvertOptions(column_types=dict(zip(BINANCE_FIELDS, types))),
            )
            if reader.schema.names != BINANCE_FIELDS:
                raise ValueError("Unexpected bookTicker schema")
            for batch in reader:
                uid, bid, bq, ask, aq, tx, t = [c.to_numpy() for c in batch.columns]
                if (
                    any(c.null_count for c in batch.columns)
                    or uid[0] <= previous_id
                    or np.any(np.diff(uid) <= 0)
                    or t[0] < previous_time
                    or np.any(np.diff(t) < 0)
                    or np.any(tx > t)
                    or np.any(bid >= ask)
                    or any(not np.isfinite(x).all() or np.any(x <= 0) for x in (bid, bq, ask, aq))
                ):
                    raise ValueError(
                        f"Bad Binance sequence, clock, quote or size near row {messages}"
                    )
                previous_id, previous_time = uid[-1], t[-1]
                messages += len(t)
                inside = (t >= start) & (t < start + DAY_MS)
                spill += int((~inside).sum())
                keep = inside & np.r_[t[1:] != t[:-1], True]
                if keep.any():
                    if chunks and chunks[-1][0][-1] == t[keep][0]:
                        chunks[-1] = tuple(x[:-1] for x in chunks[-1])
                    chunks.append(tuple(x[keep] for x in (t, bid, ask, bq, aq)))
    if not chunks:
        raise ValueError("No Binance book in this UTC day")
    cols = [np.concatenate(xs) for xs in zip(*chunks)]
    table = pa.Table.from_arrays(cols, names=["time_ms", "bid", "ask", "bid_size", "ask_size"])
    return table, dict(messages=messages, spill=spill, rows=len(cols[0]))


def changes(table, stats, start):
    """Only a best price or displayed size change refreshes a quote on either venue."""
    t, *values = [col.to_numpy() for col in table.columns]
    if (
        t[0] < start
        or t[-1] >= start + DAY_MS
        or np.any(np.diff(t) <= 0)
        or t[-1] - t[0] < 18 * 3600_000
    ):
        raise ValueError("Invalid daily book coverage")
    if stats.get("invalid_intervals_ms"):
        raise ValueError("Discontinuous Bybit stream. Investigate before replay.")
    mask = np.zeros(len(t), dtype=bool)
    mask[0] = True
    for v in values:
        mask[1:] |= v[:-1] != v[1:]
    clock = t[mask] * 1000
    bounds = np.r_[start, t, start + DAY_MS]
    holes = np.flatnonzero(np.diff(bounds) > 60_000)
    stats.update(
        changes=len(clock),
        gaps_over_minute=[[int(bounds[i]), int(bounds[i + 1])] for i in holes],
        first_ms=int(t[0]),
        last_ms=int(t[-1]),
        max_gap_ms=int(np.diff(t).max()),
        bbo_gap_ms=int(np.diff(clock).max(initial=0)) // 1000,
    )
    return Book(clock, clock + FEED_MS * 1000, *(v[mask] for v in values))


def load_day(day, cache, offline):
    start = start_ms(day)
    books, health = [], {}
    for venue, decode in zip(VENUES, [read_binance, read_bybit]):
        path = archive(cache, day, venue, offline)
        table, stats = decode(path, start)
        books.append(changes(table, stats, start))
        health[venue] = stats
        del table
    return books, health
