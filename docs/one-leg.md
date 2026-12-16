# What if only one order fills?

The replay submits two hypothetical orders for 0.01 BTC of linear BTCUSDT perpetuals. If only one would fill, the model closes that position on the same exchange. This study measures the price change and costs while exposed. The [paired spread study](execution-lab.md) measures the round trip when both venues fill.

![July one-leg P&L across 169 delay pairs. The selected 1 ms Binance and 10 ms Bybit route lost 171.84 USDT on 490 recoveries.](one-leg.png)

Open the **One leg** tab in the [offline lab](execution-lab.md#reproduce-the-study). The rows are Binance delays, the columns Bybit delays. Choose a cell, swap the delays, then change the cost per fill. The matrix can also show the one-leg rate, mean recovery P&L or unresolved count. Daily and matrix CSV exports reflect the selected month and cost. The small default reports are already in the repository. Building the widget does not download the monthly archives.

## Results

The model replays **64,357 July signals** and **33,662 September signals** independently in each cell. The 169 combinations produce 16,565,211 simulated attempts across the two months. One signal can appear in many cells. Compare cells separately.

### Can the archive distinguish 10 ns from 100 ns?

No. The simulation schedules orders and retries in integer nanoseconds. The monthly exchange timestamps advance in whole milliseconds. A 10 ns order and a 100 ns order encounter the same recorded quote on this grid. The only possible change between zero and those delays is whether the age limit expires. All tested positive sub-millisecond delays from 10 ns through 100 µs gave identical counts and cash results for a fixed opposite leg. Their modeled exposure durations can differ.

| Equal outbound delay | July single fills | July net USDT | September single fills | September net USDT |
|---|---:|---:|---:|---:|
| Zero | 350 | −121.05 | 474 | −135.98 |
| 10 ns | 432 | −150.89 | 476 | −136.61 |
| 100 ns | 432 | −150.89 | 476 | −136.61 |
| 1, 10 or 100 µs | 432 | −150.89 | 476 | −136.61 |
| 1 ms | 448 | −156.59 | 470 | −134.27 |
| 10 ms | 534 | −186.38 | 532 | −153.44 |

These six comparisons have no unresolved single fills. On September 1 at 23:09:59.700 UTC, the last Bybit update was exactly 250 ms old. Zero delay passed. A 10 ns delay made that same quote 250,000,010 ns old and left only Binance filled. The simulated unwind after 250,000,010 ns lost 0.31 USDT. This is a consequence of the inclusive age rule. It provides no evidence of a change to the actual order book within 10 ns.

The monthly CSVs use `binance_ns` and `bybit_ns` for outbound delays and `source_tick_ns` for archive precision. The matrix export includes mean and maximum exposure in ns. The private ledgers retain microsecond decision times and integer nanosecond exposure. Price lookup floors each arrival to the source clock and searches backward. The expiration check compares the unrounded arrival against the original quote timestamp. No intermediate prices are generated.

### Longer and asymmetric routes

| UTC month in 2023 | Binance / Bybit ms | Only one filled | Unresolved | Price change USDT | Costs USDT | Net recovered USDT |
|---|---:|---:|---:|---:|---:|---:|
| July | 0 / 0 | 350 | 0 | +6.44 | 127.50 | −121.05 |
| July | 1 / 10 | 490 | 0 | +6.30 | 178.14 | −171.84 |
| July | 10 / 1 | 492 | 0 | +7.53 | 178.65 | −171.13 |
| July | 25 / 250 | 4,376 | 1 | −7.77 | 1,582.70 | **−1,590.47** |
| July | 250 / 25 | 599 | 0 | +5.63 | 217.32 | **−211.70** |
| July | 100 / 100 | 3,955 | 1 | −6.35 | 1,431.87 | −1,438.22 |
| July | 1,000 / 1,000 | 9,546 | 0 | −22.86 | 3,452.66 | −3,475.51 |
| September | 0 / 0 | 474 | 0 | +13.59 | 149.57 | −135.98 |
| September | 1 / 10 | 474 | 0 | +14.04 | 149.55 | −135.51 |
| September | 10 / 1 | 528 | 0 | +14.65 | 166.84 | −152.19 |
| September | 25 / 250 | 1,855 | 0 | −4.25 | 584.82 | **−589.07** |
| September | 250 / 25 | 516 | 1 | +10.55 | 162.47 | **−151.92** |
| September | 100 / 100 | 2,012 | 2 | −4.52 | 635.25 | −639.77 |
| September | 1,000 / 1,000 | 4,546 | 0 | −11.58 | 1,434.06 | −1,445.65 |

Each total includes profitable and losing recoveries. Unknown exits have no assigned return. Rounding is independent. These are sums from independent probes. They exclude paired trades, capital limits, margin, partial fills and persistent inventory after an unresolved close. They cannot establish account profit or venue reliability.

### Swap the two routes

Start at **1 ms to Binance and 10 ms to Bybit**. Swap the delays in September. Single fills rise from 474 to 528. Of the 54 extra misses, 47 come from insufficient displayed size and seven from the age rule. Price movement improves by 0.61 USDT, but modeled costs rise by 17.28 USDT. Net loss increases by 16.68 USDT. In July the same swap cuts the loss by 0.72 USDT. Compare the miss reasons and the cost per fill before drawing conclusions about which route to speed up.

### Follow one cell

In July at **25 ms to Binance and 250 ms to Bybit**, 59,972 attempts entered both legs, 4,376 entered one and nine missed both. Of the 4,376 single fills, 3,908 were on Binance and 468 on Bybit. The model rejected the other side for age 3,727 times and size 649 times. One Binance position had no usable closing quote within the retry limit.

The 4,375 completed recoveries were exposed for 504 ms on average, with a maximum of 1,500 ms. Each lost money after costs, averaging **−0.364 USDT**. The fifth percentile was −0.376 USDT and the worst was −0.582 USDT. Setting the widget cost to zero leaves −7.77 USDT across the entire cell. The large default loss comes primarily from paying fees and slippage repeatedly.

## Model and clocks

1. **Rebuild the books.** Use Binance USDⓈ-M [bookTicker](https://data.binance.vision/?prefix=data/futures/um/daily/bookTicker/BTCUSDT/) event_time and Bybit linear [orderbook.500](https://www.bybit.com/en/history-data) ts, in milliseconds. Bybit snapshots replace the book. Deltas set absolute size and zero removes a level. The adapter checks update ordering and book validity. Each daily archive starts independently. Keep the final state per publication millisecond inside the UTC day. Only a price or size change at the best level refreshes the quote. Deeper book updates cannot keep a stale top fresh.
2. **Generate signals once per day.** Assume comparable publication clocks and a fixed 25 ms inbound delay on both feeds. The archives have no local receipt clock. At each 100 ms tick, consider only published updates that would already have arrived. Require age at most 250 ms since publication and 0.01 BTC of displayed size per leg. Buy the lower ask and sell the higher bid if the gap is at least 2 bp of their mean. Wait ten seconds between attempts and skip the last ten seconds before each eight-hour UTC funding boundary.
3. **Test independent routes.** At each venue's arrival use the last published side and quantity, subject to the same age and size tests. The 13 choices are zero, 10 and 100 ns, 1, 10 and 100 µs, and 1, 10, 25, 100, 250, 500 and 1,000 ms. Even zero outbound delay can miss because of the inbound delay. A stale public quote is an assumption about availability. No private rejection, queue or execution event was observed.
4. **Flatten the exposed leg.** Wait for the slower entry arrival plus a 250 ms acknowledgement allowance. Then send the opposite order to the filled venue with its own outbound delay. Sell at the bid to close a buy, or buy at the ask to close a sale. Retry up to four more times, 250 ms apart. Exposure starts at the entry fill. Its duration is the slower outbound delay plus 250 ms for each close attempt. If both legs entered, the separate five-second paired hold applies.
5. **Account in USDT.** For a buy, gross is 0.01 × (exit − entry). Reverse the sign for a sale. The default cost is 0.01 × (entry + exit) × 0.0006, assuming 5 bp fees and 1 bp slippage on each actual fill. Subtract cost from gross. Missing exits remain blank. Report losses, gains, mean and quantiles across completed recoveries only. The cost menu reprices the same fills.

## Clock and coverage checks

July had **200,811,420** best-quote updates. Neither venue had a gap over one minute between archive messages. Both books met the freshness test on 80.16% of the grid. A quiet book can fail this check. September had **180,923,717** best-quote updates and 69.55% fresh ticks. The three Binance gaps over a minute were 12 September 08:33–08:53, 21 September 07:52–07:55 and 21 September 22:14 through 22 September 05:19 UTC. Prices were never interpolated. Excluding all three affected dates gives −513.02 USDT at 25 / 250 ms and −131.00 at 250 / 25 ms.

The Bybit archive publishes roughly every 100 ms. A periodic decision can repeatedly land just before or after a book update. Shifting September's decision grid changes the eligible signals and the results. Each cell below shows the one-leg rate and signed net USDT on resolved recoveries at 6 bp per fill.

| First tick after midnight | Signals | 25 / 250 ms | 250 / 25 ms | 100 / 100 ms |
|---|---:|---:|---:|---:|
| 0 ms | 33,662 | 5.51% / −589.07 | 1.53% / −151.92 | 5.98% / −639.77 |
| 25 ms | 35,864 | 5.09% / −579.98 | 4.59% / −522.79 | 6.89% / −786.15 |
| 50 ms | 37,387 | 8.24% / −977.84 | 4.91% / −581.35 | 3.53% / −421.64 |
| 75 ms | 32,209 | 8.92% / −912.07 | 6.17% / −621.94 | 4.24% / −435.03 |

The slower Bybit route had more single fills at all four offsets. The 100 / 100 ms route moved from the highest to the lowest rate among the three. Before using these rankings for routing decisions, measure actual ingress and order acknowledgement times and test a range of clock offsets.

## Replay the raw archives

Use Python 3.11+, curl and the [lake environment](execution-lab.md#reproduce-the-study). No native build is needed for the monthly study alone. Downloads for July total about 6.67 GB and September about 6.43 GB. Use a new output directory per run. The example uses temporary day-by-day ZIPs to limit disk usage.

```bash
PY=build-lake-venv/bin/python
for month in 2023-07 2023-09; do
    run="out/month-$month"
    "$PY" tools/paper/month.py --month "$month" --out "$run" --stream
    "$PY" -O tests/check_month.py --out "$run"
    "$PY" tools/paper/month_view.py "$run/month.json" --output "$run/view.json"
    cmp "$run/view.json" "tools/paper/results/$month.json"
done
```

Omit `--stream` to retain archives under `out/archives/YYYY-MM`. Then use `--offline` to replay the same inputs with a new output directory. Add `--phase-ms 25`, `50` or `75` to shift the decision grid. The bundled results use zero offset. Each source ZIP is checked against its monthly SHA-256 manifest before decoding. The Binance archives also matched the publisher's CHECKSUM files when collected. Bybit hashes pin the bytes observed at collection.

The independent checker reads every local `ledgers/YYYY-MM-DD.csv` with decimal arithmetic. It checks signed quantities, fill costs, unique times per scenario, exposure durations, blank unresolved values, daily totals and monthly venue totals. A separate scalar replay of the normalized 1 September books reproduced all 8,022 single-fill records across 169 scenarios. The original 36 scenarios also matched the earlier raw-archive check. This independent price check covered one day. The full ledger arithmetic check covered both months.

## Investigate a mismatch

- **One-sided fills spike.** Filter the daily ledger by both delay columns. Group by filled_venue and miss. Stale indicates that the other book had no recent update. Thin means that its displayed size was insufficient. Check the clock offset before blaming a venue.
- **The loss appears implausible.** Compare gross_usdt, cost_usdt and net_usdt. Confirm 0.01 BTC size and two fills. Unresolved rows have an entry price but blank exit, duration and cash fields. The retries count covers successful recoveries that required a retry. Unresolved rows exhausted the retry budget.
- **A day is missing.** Inspect the archive hash and the time coverage in month.json. The replay rejects incomplete date lists, invalid book intervals and streams spanning under 18 hours. UTC edge gaps are combined for the display. Preserve the suspect files and use a separate cache for a fresh run.

The monthly summaries are aggregate research statistics. Binance data was transformed under the [Binance public-data terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The lab also derives aggregate statistics from [Bybit historical data](https://www.bybit.com/en/history-data). Raw books and individual execution ledgers stay local.
