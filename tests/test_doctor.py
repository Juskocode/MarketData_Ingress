"""Synthetic, fully offline diagnostics and regressions for replay failure modes."""

from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper"))
import doctor
import funding
import replay
from engine import Bar, MINUTE


class ReplayDiagnostics(unittest.TestCase):
    def invoke(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            status = doctor.main(["--json", *args])
        return status, json.loads(buf.getvalue())

    def test_self_test(self):
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network call")):
            status, results = self.invoke("--self-test")
        self.assertEqual(status, 0, results)
        self.assertEqual([r["check"] for r in results], ["runtime", "feed", "account", "snapshot"])

    def test_missing_run_is_read_only_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp)
            status, results = self.invoke("--output", str(empty), "--cache", str(empty))
            self.assertEqual(status, 1)
            self.assertEqual(len([r for r in results if not r["ok"] and r["hint"]]), 5)
            self.assertFalse(list(empty.iterdir()))

    def test_detect_omitted_trade_and_changed_widget_mark(self):
        bars = [Bar(i * MINUTE, 99, 99, 99, 99, 1) for i in range(120)]
        bars += [Bar(120 * MINUTE, 100, 100, 100, 100, 1), Bar(121 * MINUTE, 100, 100, 98, 99, 1)]
        run = replay.simulate(bars, {})
        self.assertEqual(len(run["trades"]), 1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay, "read_bars", return_value=bars):
            out = Path(tmp)
            report = out / "report.json"
            (out / "funding.json").write_text("[]")

            def widget():
                data = json.dumps({"start": 0, "runs": {"Binance": run}})
                (out / "Paper Replay.html").write_text(
                    '<script id="data" type="application/json">' + data + "</script>"
                )

            widget()
            report.write_text(json.dumps({"Binance": run}))
            doctor.account(out, out, "Binance")
            report.write_text(json.dumps({"Binance": dict(run, trades=[])}))
            with self.assertRaisesRegex(ValueError, "report trades"):
                doctor.account(out, out, "Binance")
            report.write_text(json.dumps({"Binance": run}))
            run["curve"][0][0] += 1
            widget()
            with self.assertRaisesRegex(ValueError, "widget curve"):
                doctor.account(out, out, "Binance")

    def test_bybit_funding_uses_hour_slot_for_subsecond_timestamp(self):
        t = funding.START
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr(
                "BTCUSDT-fundingRate-2026-11.csv",
                f"calc_time,last_funding_rate,funding_interval_hours\n{t},0.0001,8\n",
            )

        def bybit(row):
            return json.dumps({"retCode": 0, "result": {"category": "linear", "list": [row]}})

        event = dict(symbol="BTCUSDT", fundingRate="0.0001")
        raw = {
            "binance.json": json.dumps([dict(event, fundingTime=t, markPrice="100")]),
            "binance.zip": data.getvalue(),
            "binance.zip.CHECKSUM": sha256(data.getvalue()).hexdigest().encode(),
            "bybit.json": bybit(dict(event, fundingRateTimestamp=t + 1)),
            "bybit-marks.json": bybit([t, "101"]),
        }
        with patch.object(funding, "END", t + funding.HOUR):
            _, record = funding.normalize(raw)
            self.assertEqual((record["time_ms"], record["mark_price"]), (t + 1, 101))
            raw["bybit.json"] = bybit(dict(event, fundingRateTimestamp=t + 1000))
            with self.assertRaisesRegex(ValueError, "Unexpected Bybit funding row"):
                funding.normalize(raw)


if __name__ == "__main__":
    unittest.main()
