# Cross-venue execution lab

The lab opens on [One leg](one-leg.md), a monthly study of unhedged positions, missed fills, exit costs and decision timing. Choose **Cross-venue** to reproduce the paired quote study below. The monthly study uses exchange publication times with simulated feed delay. The two dates below have recorded receipt times.

A positive spread is an opening quote. For two perpetuals it leaves an open long on one exchange and an open short on the other. The question is how much of that gap remains after both positions close.

![Simulated gross return, one-sided fills and cost attribution by delay](execution-lab.png)

## Reproduce the study

Use Python 3.11+, curl, CMake and a C++23 toolchain from the repository root. The only Python packages are the existing lake dependencies. No exchange accounts or keys are used.

```bash
python3 -m venv build-lake-venv
PY=build-lake-venv/bin/python
"$PY" -m pip install -r tools/lake/requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMD_WITH_TENSORRT=OFF \
  -DMD_BUILD_LAKE_TESTS=ON -DPython3_EXECUTABLE="$PWD/$PY"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
scripts/paper_research.sh out/research
```

Open **out/research/Execution Lab.html** in a browser. The monthly panel uses the [bundled aggregate results](../tools/paper/results/). Its [raw archive replay](one-leg.md#replay-the-raw-archives) is an optional separate download. Choose **Cross-venue**, use the date buttons, choose a delay and set the cost per fill. The Breakout tab changes the horizon to minutes and switches to the independent November 2026 bar replay. **out/research/paper/Paper Replay.html** includes its trade ledger and visual replay. Both pages work offline.

Use `scripts/paper_research.sh out/repeat --offline` to validate the caches and repeat into a new directory. Override `PYTHON` and `INGRESS` to use another Python or executable. The runner stops on a failed check. CTest exercises small local cases without downloading market data. Public downloads are opt-in through the research script.

## What was observed

The same rules were run on two separate UTC receipt days, 1 January and 1 February 2025. The [Tardis quotes](https://docs.tardis.dev/downloadable-csv-files/data-types#quotes) are changes to the best bid, best ask and displayed sizes derived from the order book. The two feeds contain **4,871,958 updates** of the BTCUSDT linear perpetual. The two days are convenience samples. Neither is evidence about current fees or execution.

### What changes when both orders take 100 ms?

| Stage | 1 Jan | 1 Feb |
|---|---:|---:|
| Decisions on a 100 ms grid | 864,000 | 864,000 |
| Both books fresh | 719,254 | 773,817 |
| Gap ≥2 bp, sufficient size and outside blackout | 167,986 | 211,295 |
| Attempts after 10 s cooldown | 3,106 | 3,404 |
| Both entry legs filled | 2,868 | 3,198 |
| Exactly one entry leg filled | 235 | 204 |
| Neither filled | 3 | 2 |
| Unresolved pair exits | 7 | 0 |
| Fully closed pairs | 2,861 | 3,198 |
| Profitable closed pairs at 6 bp per fill | 0 | 0 |

Only four January signals and 18 February signals bought Binance. The opposite direction dominated. This persistent price difference makes the exit price particularly important. The largest fresh, sufficiently sized displayed gap was 10.57 bp in January and 9.15 bp in February. No observation outside blackout reached 24 bp, the approximate four-fill cost if the spread later goes to zero. The low 2 bp trigger deliberately samples small gaps to test what happens to them.

| Mean contribution on those same closed pairs, bp | 1 Jan | 1 Feb |
|---|---:|---:|
| Gap visible at decision | +2.360 | +2.510 |
| Change by order arrival | −0.096 | −0.086 |
| Reversing the hedge | −2.117 | −2.272 |
| Gross after closing | +0.147 | +0.152 |
| Costs on four fills | −24.000 | −24.000 |
| **Net per completed pair** | **−23.854** | **−23.848** |
| Average break-even cost per fill | 0.0366 | 0.0380 |

Numbers are rounded independently. A basis point is 0.01%. At zero assumed costs, 1,415 and 1,329 of these pairs respectively had positive gross returns. At just 0.5 bp per fill only 3 and 11 remained positive. These are conditional averages. Recovered single-leg attempts are accounted for separately. Seven unresolved cases have unknown exposure and no assigned return.

### Is faster always better?

| Added outbound delay per leg | Jan gross bp | Jan one leg | Feb gross bp | Feb one leg |
|---|---:|---:|---:|---:|
| 0 ms | 0.189 | 154 | 0.187 | 83 |
| 10 ns | 0.189 | 154 | 0.187 | 83 |
| 100 ns | 0.189 | 154 | 0.187 | 83 |
| 1–100 µs | 0.189 | 154 | 0.187 | 83 |
| 1 ms | 0.189 | 154 | 0.187 | 84 |
| 10 ms | 0.169 | 169 | 0.189 | 133 |
| 25 ms | 0.152 | 178 | 0.173 | 194 |
| 100 ms | 0.147 | 235 | 0.152 | 204 |
| 250 ms | 0.128 | 305 | 0.141 | 327 |
| 500 ms | 0.112 | 376 | 0.112 | 296 |
| 1,000 ms | 0.083 | 387 | 0.098 | 303 |

The attempted signals stay fixed, but which pairs finish changes with delay. For the 2,742 January and 3,131 February signals that closed at **both** 0 and 100 ms, mean net declined by about 0.033 bp on each day. The four-fill cost is much larger. One-leg risk also depends on the venue. At 25 ms to Binance and 250 ms to Bybit there were 285 and 308 one-leg entries. Reversing those delays reduced the counts to 212 and 221.

The 13 equal-delay runs and three sensitivity runs on each day produce 104,160 scenario records. The engine schedules orders in integer nanoseconds. It can only look up prices that are present in the recorded feed. At 10 ns and 100 ns the same quote is visible on each venue. Equal outbound delays from zero to 100 µs gave the same one-leg counts and final returns. In January one more attempt needed an exit retry at positive sub-millisecond delays. Timing precision in the simulator cannot establish how a real exchange would fill an order between updates.

## From clocks to cash flows

1. **Observe.** Every 100 ms take the last quote received at or before that time. Reject an absent quote, a quote whose exchange timestamp is over 250 ms old, or insufficient displayed quantity on either entry side. Rightmost update wins ties. No sorting, interpolation or backward fill from the future.
2. **Choose.** Compare both executable directions. Buy the lower ask and sell the higher bid if the cross is at least 2 bp of their average price. Fix each leg at 0.01 BTC. Wait at least 10 seconds between attempts. Skip the final 10 seconds of every eight-hour UTC funding interval. All modeled retries fit inside this guard.
3. **Arrive.** Price each order independently at its arrival time, using the last exchange event at or before arrival. The simulation assumes the exchange clocks are comparable to the recorder. An exchange update can therefore price an order before the recorder sees it. Only the decision uses receipt time. The alternative receipt-clock fills at 100 ms close 2,809 and 3,143 pairs, with mean net −23.846 and −23.836 bp. Neither clock observes a private acknowledgement.
4. **Fill or miss.** Buy at the ask, sell at the bid. Require a fresh quote and the full displayed quantity. A miss can leave one position exposed. After the slower arrival allow 250 ms for acknowledgement, then send a flatten order with its own outbound delay. On two successful entries, hold five seconds from the slower arrival before sending both closes. A failed close has four further attempts, 250 ms apart. This models repeated liquidity checks, without a separate round-trip acknowledgement for every retry.
5. **Account.** Use the decision price average as a fixed one-leg denominator. For equal size, gross price change is `(long exit − long entry) + (short entry − short exit)`. Multiply by BTC quantity for USDT. Deduct each actual fill notional times its assumed cost. Divide by the one-leg reference notional and multiply by 10,000 for bp. A 5 bp fee plus 1 bp slippage applies per fill by default. Displayed bid/ask already includes the spread. Repricing does not change fills.
6. **Reconcile.** The scalar checker walks the two receipt streams, searches each venue clock separately and reconstructs signed cash flows with Decimal arithmetic. It checks every attempt, missing fill, retry, recovered single leg and unresolved outcome. Gross, net and latency comparisons use completed pairs only. All probes are independent. There is no portfolio return or claim that an unresolved position could safely be ignored by the next probe.

## Troubleshoot a disagreement

Keep the failing run unchanged. Use these commands for one day.

```bash
DAY=2025-01-01
PY=build-lake-venv/bin/python
"$PY" tools/paper/tardis_quotes.py --date "$DAY" --output "out/quotes/$DAY" --offline
"$PY" tools/paper/spread.py --day "$DAY" --books "out/quotes/$DAY" --out out/recheck
"$PY" -O tests/check_spread.py --books "out/quotes/$DAY" --out out/recheck
```

| Symptom | First check | Operational interpretation |
|---|---|---|
| Digest or symbol mismatch | Compare gzip and normalized column pins with the source date. Check for an error page or a cache from another day. | Preserve the suspect cache. Stage a separate verified copy before comparing runs. |
| Too many apparent crosses | Inspect exchange and receipt clocks, their units, contract type, and quote age at the decision. | A join on the nearest timestamp can see an update early. Each signal must use only received quotes. |
| Large gaps in updates | Read `feed-DAY.json` and compare the two lag distributions. Check underlying incremental sequence and connection logs if available. | A quiet top of book can produce long intervals. These quotes alone cannot establish packet loss. |
| Weak hedge completion | Group the two entry status fields by `stale` and `thin`. Inspect the asymmetric delay scenarios. | Stale means missing or older than the cutoff. Thin means displayed size on the required side was below 0.01 BTC. |
| Cash-flow mismatch | Look up the first decision timestamp reported by the checker in `event-100000000ns-100000000ns.csv` for 100 ms per venue. A is Binance and B is Bybit. Check both exit sides, retries and all four costs. | Blanks are unscored. A one-leg flatten has two fills. An unresolved exit is an exposure incident, never a zero return. |
| Signal counts change across outbound delays | Compare decision timestamps before fill pricing. | The candidate set must be fixed. Only execution and the resulting completed subset may change. |
| Bar and quote tests disagree | Check the instrument, date, time unit and input trigger. | The November bars test trend signals. The 2025 quotes test cross-venue convergence. They answer different questions. |

For the original bar account, see [paper diagnostics](paper-replay.md#diagnose-a-paper-replay) and [delay and concentration tests](stress.md). Native benchmarking remains a separate [lake replay](lake-replay.md) check. Its warm-cache CPU timing measures neither network lag nor strategy execution.

## Limits and next experiment

The input captures public L2-derived quotes at the publisher's cadence. Real size may disappear before an order arrives. The study excludes queue position, partial fills, market impact, collateral constraints, liquidation and clock drift correction. Both venues are assumed prefunded. The delay grid is simulated. A 0 ms row still contains the original data collection lag. The first-day-of-month samples cannot support an annualized estimate.

A prospective test should lock the signal definition and horizon, log independent monotonic receipt times and sequence gaps, retain rejected signals, and compare the full distribution of one-leg exposure duration on new days. Measure the feed and execution paths separately. Treat book divergence and delayed acknowledgement as different failure modes.

[Binance Futures](https://docs.tardis.dev/historical-data-details/binance-futures) and [Bybit](https://docs.tardis.dev/historical-data-details/bybit) sample feeds come from Tardis. Review the [data terms](https://docs.tardis.dev/legal/terms-of-service) before reuse. Keep archives, normalized quotes and event ledgers local. The visualization reports daily aggregate research results.
