# How fragile was the breakout?

Run this after the [paper replay](paper-replay.md). The stress test reads the cached Parquet and verified funding file offline. Use the same cache and run paths as the original replay and give the report a new filename.

```bash
build-lake-venv/bin/python tools/paper/stress.py \
  --cache out/paper-cache --run out/paper --output out/stress.json
```

The first scenario must reproduce every trade, the terminal position, P&L components and maximum drawdown of the original report. Each run also checks that daily and split contributions sum to the full-week values and that closed trades reconcile when the book finishes flat.

## How much does timing matter?

A signal on minute *t* fills at the open of *t + 1 + delay*. The account queues one action, ignores fresh signals while waiting, keeps protective stops active and cancels any delayed exit when stopped. Funding applies while a position is held. An order still pending at the end stays unfilled. These are whole-minute timing shocks. Minute bars cannot resolve subsecond trading latency.

| Extra minutes | Binance closed | Binance gross | Binance net | Bybit closed | Bybit gross | Bybit net |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 67 | +1.27R | −15.05R | 65 | +3.11R | −12.64R |
| 1 | 65 | +2.77R | −13.07R | 64 | +2.77R | −12.85R |
| 2 | 64 | +1.96R | −13.71R | 64 | +0.54R | −15.15R |
| 5 | 63 | +6.73R | −8.73R | 63 | +5.98R | −9.38R |

The five-minute delay lost less on this sample. Delays change which signals reach the book, entry prices, stop levels and the number of trades. Selecting the best delay after seeing the results would fit this week to the test. Every row still loses after the assumed 5 bps in fees and 1 bp in slippage per fill, plus 2 extra bps on stops and actual historical funding rates.

## Can one event explain the positive gross result?

| Baseline measure | Binance | Bybit |
|---|---:|---:|
| Gross, 2–5 November | +4.64R | +6.01R |
| Gross, 6–8 November | −3.37R | −2.90R |
| Weekly gross excluding 4 November | −5.38R | −5.07R |
| Weekly gross excluding the largest winning trade | −6.79R | −3.33R |
| Winning trades after costs | 11 of 67 | 10 of 65 |

Daily P&L is the change between consecutive UTC end-of-day equity marks. A position crossing midnight contributes to both days. The account carries its history, orders and positions across the four-day / three-day split. The full week was already observed, so the split provides a retrospective check only.

The exclusion rows subtract observed contributions from the total. No signals or exits are rerun for these rows. The sensitivity to a single winner is worth testing on multiple unseen weeks before drawing conclusions.

## Reading the JSON

Each venue has a separate array, ordered by `delay_bars`. Each scenario includes `daily`, `split`, `totals`, `dependence` and `costs`. Cost rows reprice the same fills at fee/slippage pairs of 0/0, 0/1, 2/1, 5/1 and 10/3 bps. Funding and the 2 bp stop surcharge survive every repricing, including 0/0. Gross removes all costs. Drawdown uses minute close marks from an initial zero peak. The sample covers a single contract and a single week. Venue results are always separate.
