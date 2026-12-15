# BTCUSDT paper replay

Compare a single breakout rule on Binance USD-M and Bybit linear perpetuals. Each venue has its own signal history, position, funding and equity. The Python research tools use public market data only. They have no account, order or exchange-key integration. No Python runs in the C++ inference path.

## Reproduce the historical test

Use Python 3.11+, curl, a C++23 toolchain and CMake. From the repository root, build the existing native executable and run the offline tests.

```bash
python3 -m venv build-lake-venv
PY=build-lake-venv/bin/python
"$PY" -m pip install -r tools/lake/requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMD_WITH_TENSORRT=OFF \
  -DMD_BUILD_LAKE_TESTS=ON -DPython3_EXECUTABLE="$PWD/$PY"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The first run downloads the public week. The second command independently checks each closed trade.

```bash
"$PY" tools/paper/replay.py --ingress build/bin/marketdata_ingress --output out/paper
"$PY" tests/check_paper_ledger.py --cache out/paper-cache --output out/paper
```

Open `out/paper/Paper Replay.html` in a browser. All chart data and code are embedded. The slider plays one hour of market time per second at 1×. Click the chart or move the time slider to inspect a minute. Choose a closed trade to see its signal, fill prices and costs. CSV export includes all closed trades through the selected minute for the selected venues, with the current fee assumptions. The two books are never summed.

Use `--offline --output out/repeat` with the same cache to rerun from verified sources. Every run needs a fresh output directory. Reports include per-venue trades, funding, native metrics and source URLs. Cached remote responses can include a server clock. Validation pins normalized timestamped FP64 bars, FP32 native snapshots and normalized funding data. Any mismatch stops the run. Keep raw and derived data local under ignored `out/` paths.

The window is fixed at 2–8 November 2026 UTC, 10,080 consecutive one-minute bars per venue. Each Parquet file goes through the repository's existing lake preparation and C++ CPU mock replay. Each replay checks 1,260 batches of eight with no unused rows. The paper engine works directly on the original double-precision Parquet prices to avoid changing breakout decisions through FP32 rounding. Mock model output never drives trades.

## Accounting and timing

- Bar timestamps identify the start of the minute in UTC. The first 120 bars provide context. At a completed close, a strict break above the previous 120 bars’ highest high queues a long. A break below their lowest low queues a short. Only a flat book can enter.
- Fill at the next bar's open. With a position open, a strict opposite break of the prior 60 bars queues a flatten at the next open. A fill never depends on the close of its own bar.
- One unit of risk (1R) is 1 USDT of price risk at a 0.5% stop, before costs. The simulated quantity in BTC is `1 / (0.005 × entry)`. No compounding. The stop is active from the entry bar, including touches. Gap stops fill at the worse of the stop or open. A queued channel exit takes precedence at the open. After a flatten, a fresh signal can queue at that minute's close.
- Apply funding at the start of each settlement minute to the incoming signed quantity, before queued fills. Positive cost is `signed BTC × mark × rate`. Binance publishes the mark with the event. Bybit uses the opening price of the settlement hour's mark candle as a proxy. Subsecond publication offsets are grouped into the settlement minute.
- Deduct 5 bps in assumed fees and 1 bp in assumed slippage on each fill, plus 2 bps on stop fills. One basis point is 0.01% of fill value. These are scenario inputs. The sliders reprice costs without changing fills. Gross excludes all costs. The average all-in break-even cost in bps equals `10,000 × (gross − funding cost) / total absolute fill value`.
- Net equity marks open inventory to every minute close. Maximum drawdown is the largest drop from a previous equity peak, including zero at the start. There is no forced final fill. Both books happen to finish flat.

This is a one-week integration test on one instrument. It excludes actual queue position, bid/ask depth, price impact, latency, tick and lot rounding, collateral and liquidation. The strategy and time window do not establish predictive performance.

## Bounded forward observation

```bash
python3 tools/paper/forward.py --minutes 2 --output out/forward.ndjson
```

Use a new output file. The observer starts flat, warms each account with 120 completed minutes, then processes 1–60 newly closed minutes. It requires the next open candle as confirmation and checks timestamps and continuity on both feeds before advancing. Stale or incomplete data stops the session. A session crossing 00, 08 or 16 UTC is rejected because this short observer has no forward funding feed. All paper state is local to this run. The process exits on completion and leaves outstanding positions marked.

Each JSON line records the venue, observation time, close and paper state. A positive or negative signal queues a buy or sell for the next bar, including exits. The open-price assumption is the same as in historical replay. The actual poll takes place after the close, so the recorded prices do not establish executable fills. No account credentials are needed.

## Public sources

Historical bars adapted from [Binance Vision](https://github.com/binance/binance-public-data#klines) for non-commercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md). Daily ZIP files are checked against fixed SHA-256 values and the publisher's checksums. The Binance funding API is cross-checked against the monthly archive.

Bybit supplies [minute candles](https://bybit-exchange.github.io/docs/v5/market/kline), [funding history](https://bybit-exchange.github.io/docs/v5/market/history-fund-rate) and [mark prices](https://bybit-exchange.github.io/docs/v5/market/mark-kline). See [lake replay](lake-replay.md) for the separate Binance spot and Crypto Lake quote tests.

## Diagnose a paper replay

```bash
PY=build-lake-venv/bin/python
"$PY" tools/paper/doctor.py --self-test
"$PY" tools/paper/doctor.py --cache out/paper-cache --output out/paper --json
"$PY" tests/check_paper_ledger.py --cache out/paper-cache --output out/paper
```

All checks work offline. The first command exercises intentional failures with synthetic inputs in memory and an isolated temporary directory. The second reads an existing full replay directory, checks the environment and settlement data, verifies each native fingerprint, and reruns the paper engine on pinned FP64 bars. It compares all reported trades and minute marks with the embedded widget data. The third uses a separate calculation to test the timing and accounting of each trade. Use the original local run directory, which includes the binary snapshots.

| Failed check | What to inspect |
| --- | --- |
| Runtime | Confirm the Python executable and install the lake requirements in the virtual environment. |
| Feed | Inspect the expected UTC minute, rollover candle, actual reception time and duplicates. Keep the observer stopped if either venue missed the cutoff. |
| Account | Compare signal close, next open, settlement timing and stop price. A gap through a stop can lose more than 1R before costs. |
| Snapshot | Check the binary version, dimensions, digest and free temporary space. |
| Funding | Compare event time against the 00, 08 and 16 UTC slots. Bybit uses the opening mark of the slot containing the event. |
| Venue native | Check the sidecar, build revision and input fingerprint. The expected batch size is eight and the entire 10,080-row input must be covered. |
| Venue paper | Confirm the Parquet symbol and minute order. Keep the failing run and rebuild into a new directory. A report and HTML from separate runs can disagree. |

The doctor returns 0 when selected checks pass, 1 for a failed check and 2 for invalid arguments. JSON includes a remediation hint for each failure. No data downloads or real orders occur.
