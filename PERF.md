# Performance

Measured on the night of 2026-12-24 on an Apple M5 laptop that was busy with other work, so the
times are high. Compare the columns, not the absolute numbers. The old and the new version ran in
turns, five times each, in fresh processes. The table shows the middle values.

"Before" is the version from 2026-12-23, one day older and never released. It was already faster
than 0.5.0: see the end of this page.

| Work | Before | Now | Faster |
| --- | ---: | ---: | ---: |
| 25 symbols, 20 years of days, one rule for the whole history | 916 ms | 246 ms | 3.7 times |
| One symbol, one year of minutes (98,280 bars) | 242 ms | 95 ms | 2.6 times |
| 50 versions on that year of minutes | 4,092 ms | 832 ms | 4.9 times |
| 64 versions of a rule written bar by bar, 20 years | 8.8 s | 1.8 s | 4.9 times |
| 1,000 versions, 20 years of days | 546 ms | 522 ms | the same |
| 1,000 versions with a stop, 20 years of days | 506 ms | 512 ms | the same |
| One rule written bar by bar, 20 years of days | 223 ms | 171 ms | 1.3 times |
| One rule written bar by bar, 20,000 minutes | 816 ms | 757 ms | 1.1 times |

These are processor times, except the line with 64 versions: it now uses all processor cores, so it
shows the time on the clock.

- 500 symbols with 20 years of days take about 5 s, worked out from 25 symbols. Before: 18 s.
- The search on the website, 1,013 versions on 3,393 days: 0.55 s with a busy laptop tonight, 0.33 to
  0.38 s the day before. The site says half a second.
- The goal was 5 times. Two kinds of work came close, 4.9 times. A single test did not.
- What is left in a rule written bar by bar is mostly the rule itself: Python calls it once for
  every bar. Write it as a `VectorStrategy` when speed matters.

## Why it is fast

- A search works on all versions at once, as arrays, and follows the money without a loop over the
  bars (`simple_backtest/core/batch.py`). Custom or tiered fees, volume limits, and rules
  written bar by bar go through a slower road with the same results.
- Prices are checked in one pass and read as arrays. A rule sees its own copy of the window.
- Worker processes start only when the first run shows that they would save time.

Equal results are part of the speed work: tests compare the fast and the slow road on random markets.

## Website on a slow phone

Processor 4 times slower, 1.6 Mbit/s, 150 ms delay, no cache, middle of 5 visits in turns.

| With compression, like the real host | First site | One day before | Now |
| --- | ---: | ---: | ---: |
| Main content visible | 0.81 s | 0.52 s | 0.51 s |
| Everything loaded | 0.81 s | 1.12 s | 0.74 s |
| Downloaded | 60 KB | 200 KB | 71 KB |

Without compression everything is loaded in 1.07 s now, 1.93 s one day before, and 0.93 s on the
first site. The home page shows only the first part of the real report. The whole report loads when a visitor
opens it.

## Compared with 0.5.0

Measured on 2026-12-23, processor time, best of several rounds. Ten years of days (2,520), a
moving-average rule, fees on. "Now" was the version of that day.

| One test inside a search | 0.5.0 | Before that work | Now |
| --- | ---: | ---: | ---: |
| Rule written bar by bar | 274 ms | 368 ms | 123 ms |
| Rule for the whole history (`VectorStrategy`) | not available | 6.51 ms | 0.52 ms |
| The same with a stop-loss | not available | 7.12 ms | 0.63 ms |

## Measure again

```bash
uv run python scripts/benchmark_search.py
PYTHONPATH=/path/to/other/copy uv run python scripts/benchmark_search.py
```
