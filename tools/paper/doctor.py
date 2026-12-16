#!/usr/bin/env python3
"""Read-only paper replay diagnostics. No network, order calls or cache writes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def expect_rejection(action, reason):
    try:
        action()
    except ValueError as exc:
        require(reason in str(exc), f"unexpected rejection: {exc}")
        return
    raise ValueError(f"accepted invalid input, expected {reason!r}")


def environment():
    require(sys.version_info >= (3, 11), "Python 3.11+ required")
    import numpy
    import pyarrow
    import replay

    require(20 <= int(pyarrow.__version__.split(".")[0]) < 24, "expected pyarrow >=20,<24")
    require(numpy.__version__.split(".")[0] == "2", "expected numpy >=2,<3")
    return f"Python {sys.version.split()[0]}, Arrow {pyarrow.__version__}, NumPy {numpy.__version__}"


def exercise_feed():
    import forward
    from engine import MINUTE

    def candle(i):
        return [i * MINUTE, 100, 101, 99, 100, 2, (i + 1) * MINUTE - 1]

    a, b, current = map(candle, (1, 2, 3))
    cutoff = current[0]

    def read(rows):
        return forward.closed_rows("Binance", rows, cutoff, 2)

    require([bar.ms for bar in read([a, b, current])] == [a[0], b[0]], "open candle consumed")
    for rows in ([candle(0), a, b], [a, a, current], [b, a, current], [a, b]):
        expect_rejection(lambda: read(rows), "ordered minutes")

    # Deterministic rollover while fetching. Neither side may advance on a late pair.
    with patch.object(forward.subprocess, "check_output", return_value=b"[]"), patch.object(
        forward, "now", return_value=cutoff + MINUTE
    ):
        expect_rejection(lambda: forward.observe(cutoff, 2), "missed observation window")
    return "stale, duplicate, reordered, missing witness and missed deadline rejected"


def exercise_account():
    from engine import Bar, ENTRY, MINUTE, Paper

    paper = Paper()
    for i in range(ENTRY):
        paper.warm(Bar(i * MINUTE, 99, 99, 99, 99, 1))
    t = ENTRY * MINUTE
    signal = paper.step(Bar(t, 100, 100, 100, 100, 1))
    require(signal["signal"] == 1 and not signal["fills"], "same-bar entry or missing signal")
    opened = paper.step(Bar(t + MINUTE, 100, 100, 100, 100, 1), (0.001, 100))
    require(opened["position"] == 1 and opened["funding"] == 0, "funding charged on new entry")
    gap = Bar(t + 2 * MINUTE, 98, 98, 98, 98, 1)
    expect_rejection(lambda: paper.step(gap, (float("nan"), 100)), "Invalid funding")
    stopped = paper.step(gap, (0.001, 100))
    require(stopped["funding"] == 0.2 and stopped["gross"] == -4, "funding timing or gap-stop fill")
    require(stopped["fills"][0]["reason"] == "Stop", "stop did not execute")
    return "next-open fill, invalid funding, pre-exit settlement and gap stop verified"


def exercise_snapshot():
    from replay_public_history import Fixture, prepare, verify_snapshot

    data = prepare.HEADER.pack(prepare.MAGIC, 1, 1, 4) + bytes(4)
    digest = sha256(data).hexdigest()
    fixture = Fixture("test", "", digest, ("close",), (), 1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.mdlake"
        path.write_bytes(data)
        verify_snapshot(path, fixture, {"sha256": digest}, 1)
        for damaged in (data[:-1], data[:-1] + b"\x01"):
            path.write_bytes(damaged)
            # Even a rewritten sidecar must not bypass the external pin.
            sidecar = {"sha256": sha256(damaged).hexdigest()}
            expect_rejection(lambda: verify_snapshot(path, fixture, sidecar, 1), "SHA-256")
    return "truncated and bit-flipped snapshots rejected, including rewritten digests"


def funding_inputs(cache, output):
    import funding
    import replay

    events = funding.normalize({k: (cache / k).read_bytes() for k in funding.SOURCES})
    require(
        sha256((json.dumps(events, indent=2) + "\n").encode()).hexdigest() == replay.FUNDING_SHA,
        "normalized settlement digest differs from the pin",
    )
    for path in (cache / "funding.json", output / "funding.json"):
        require(
            sha256(path.read_bytes()).hexdigest() == replay.FUNDING_SHA, f"{path} differs from the pin"
        )
    return f"{len(events)} settlements verified against raw inputs, cache and run"


def native(output, venue):
    import replay
    from replay_public_history import BATCH_SIZE, Fixture, verify_snapshot

    directory = output / venue
    manifest = json.loads((directory / "replay.mdlake.json").read_bytes())
    metrics = json.loads((directory / "metrics.json").read_bytes())
    native = json.loads((output / "report.json").read_bytes())[venue]["native"]
    pin = replay.PINS[venue][1]
    fixture = Fixture(venue, "", pin, replay.FIELDS, ("event_time",), replay.ROWS)
    require(manifest["columns"] == list(replay.FIELDS), "feature order mismatch")
    fingerprint = verify_snapshot(directory / "replay.mdlake", fixture, manifest, replay.ROWS)
    require(
        metrics["input"]["fingerprint"] == native["fingerprint"] == fingerprint,
        "native input fingerprint mismatch",
    )
    require(
        metrics["backend"] == native["backend"] == "mock-cpp-cpu" and not metrics["fallback_used"],
        "unexpected backend or fallback",
    )
    require(
        metrics["batch_size"] == native["batch_size"] == BATCH_SIZE
        and metrics["samples"] == native["requests"] == replay.ROWS // BATCH_SIZE
        and metrics["input_size"] == len(replay.FIELDS)
        and metrics["input"]["row_offset"] == 0
        and metrics["input"]["dataset_rows"] == native["replayed_rows"] == replay.ROWS,
        "partial replay or unexpected input shape",
    )
    require(
        native["snapshot_sha256"] == pin and native["bars_sha256"] == replay.PINS[venue][0],
        "report snapshot or bar digest mismatch",
    )
    return f"{metrics['samples']} batches, fingerprint {fingerprint}"


def account(cache, output, venue):
    import replay

    bars = replay.read_bars(cache / f"{venue}.parquet", venue)
    events = json.loads((output / "funding.json").read_bytes())
    settlements = {
        e["time_ms"] // replay.MINUTE * replay.MINUTE: (e["rate"], e["mark_price"])
        for e in events
        if e["venue"] == venue
    }
    expected = replay.simulate(bars, settlements)
    reported = json.loads((output / "report.json").read_bytes())[venue]
    html = (output / "Paper Replay.html").read_text(encoding="utf-8")
    payload = html.partition('<script id="data" type="application/json">')[2].partition("</script>")[0]
    widget = json.loads(payload)
    require(widget["start"] == bars[0].ms, "widget starts at a different minute")
    for field, value in expected.items():
        if field != "curve":
            require(reported[field] == value, f"report {field} differs from replay")
        require(widget["runs"][venue][field] == value, f"widget {field} differs from replay")
    return f"{len(bars)} minutes, {len(expected['trades'])} trades and every widget mark reproduced"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true", help="Exercise synthetic failure cases offline")
    cli.add_argument("--output", type=Path, help="Inspect a completed historical replay directory")
    cli.add_argument("--cache", type=Path, help="Replay input cache (default out/paper-cache)")
    cli.add_argument("--json", action="store_true", help="Print structured check results")
    args = cli.parse_args(argv)
    if args.cache and not args.output:
        cli.error("--cache requires --output")
    cache, output = args.cache or Path("out/paper-cache"), args.output
    checks = []

    def check(label, run, hint):
        try:
            checks.append(dict(check=label, ok=True, detail=run()))
        except Exception as exc:
            checks.append(dict(check=label, ok=False, detail=f"{type(exc).__name__}: {exc}", hint=hint))

    check("runtime", environment, "Use Python 3.11+ with tools/lake/requirements.txt installed.")
    if checks[0]["ok"]:
        if args.self_test:
            check("feed", exercise_feed, "Inspect UTC cutoffs and forward.closed_rows.")
            check("account", exercise_account, "Inspect settlement, pending fill and stop ordering.")
            check(
                "snapshot", exercise_snapshot, "Check the snapshot verifier and filesystem permissions."
            )
        if output:
            check(
                "funding",
                lambda: funding_inputs(cache, output),
                "Inspect UTC settlement slots, mark prices and the pinned week.",
            )
            for venue in ("Binance", "Bybit"):
                check(
                    f"{venue} native",
                    lambda: native(output, venue),
                    "Check the snapshot, manifest and native metrics belong to the same run.",
                )
                check(
                    f"{venue} paper",
                    lambda: account(cache, output, venue),
                    "Check input ordering and pins, then rebuild in a new output directory.",
                )
    if args.json:
        print(json.dumps(checks, indent=2))
    else:
        for c in checks:
            print("PASS" if c["ok"] else "FAIL", c["check"], "-", c["detail"])
            if not c["ok"]:
                print("    ", c["hint"])
    return int(any(not item["ok"] for item in checks))


if __name__ == "__main__":
    sys.exit(main())
