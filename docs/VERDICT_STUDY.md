# How often is the verdict right?

The report ends in one headline, such as "Probably luck." or "Holds up so far." This study checks
that headline on markets where we know the truth, because we made them.

A result is **right** or **wrong** when the headline agrees or disagrees with the truth, and **not
sure** when it says "Not proven." These rules were written before the runs, in `CASES` in
[`scripts/verdict_study.py`](../scripts/verdict_study.py).

<!-- tables -->

### Pure noise

The prices are random, or the decisions are. There is nothing to find. Right means it said probably luck, lost money, or holding was better.

| Strategy | Runs | Right | Not sure | Wrong |
| --- | ---: | ---: | ---: | ---: |
| Buys and sells at random | 1,000 | 89.8% | 10.2% | 0% |
| Random, long and short | 1,000 | 96.8% | 3.2% | 0% |
| Random, in a market that rises 20% a year | 1,000 | 97.1% | 2.9% | 0% |
| A trend rule where there is no trend | 1,000 | 90.9% | 9.1% | 0% |
| Random, but invested 90% of 30 good years | 1,000 | 79.2% | 20.6% | 0.2% |

### Luck after many tries

We tried many useless versions and kept the best one. Right means it said probably luck, lost money, or holding was better.

| Strategy | Runs | Right | Not sure | Wrong |
| --- | ---: | ---: | ---: | ---: |
| The best of 1,000 random strategies | 300 | 74.3% | 25.7% | 0% |
| The best of 10, invested 90% of 30 good years | 300 | 55.7% | 43.3% | 1% |
| The best of 1,000 trend settings, no trend | 300 | 80% | 20% | 0% |
| The best of 1,000 random ones, and nobody told the report | 300 | 0% | 99.3% | 0.7% |

### Sees the future

The rule uses prices it could not have known on that day. Right means it said that the strategy saw the future.

| Strategy | Runs | Right | Not sure | Wrong |
| --- | ---: | ---: | ---: | ---: |
| Uses tomorrow's close | 1,000 | 100% | 0% | 0% |
| Compares with the average of the whole history | 1,000 | 100% | 0% | 0% |
| Smooths the price with the next two days | 1,000 | 100% | 0% | 0% |
| Hides it in a ready-made column | 1,000 | 100% | 0% | 0% |

### Dies after costs

The pattern in the prices is real. Trading it costs more than it brings. Right means it said probably luck, lost money, or holding was better.

| Strategy | Runs | Right | Not sure | Wrong |
| --- | ---: | ---: | ---: | ---: |
| Real pattern, costs eat it | 1,000 | 99.6% | 0.4% | 0% |
| The same, but the costs were left at zero | 1,000 | 0.9% | 99.1% | 0% |

### A real edge

We put a real pattern into the prices and gave the rule that uses it. Right means it said that the result holds up so far.

| Strategy | Runs | Right | Not sure | Wrong |
| --- | ---: | ---: | ---: | ---: |
| Small edge, 10 years | 1,000 | 3.6% | 81.6% | 14.8% |
| Small edge, 30 years | 1,000 | 36% | 61.9% | 2.1% |
| Clear edge, 10 years | 1,000 | 49.8% | 49.7% | 0.5% |
| Clear edge, best of 1,000 settings | 300 | 40.3% | 49.3% | 10.3% |

### Tries nobody mentioned

We kept the best of many useless versions and did not tell the report. No program can count tries that it cannot see. Right means it said probably luck, lost money, or holding was better.

| Strategy | Runs | Right | Not sure | Wrong |
| --- | ---: | ---: | ---: | ---: |
| The best of 300, invested 80% of 20 good years | 300 | 0% | 85.7% | 14.3% |

<!-- end of tables -->

## How it was done

- Every run builds a new market of daily prices, ten years when the name says nothing else: fat
  tails, calm and wild periods, about 16% movement and 7% growth a year. Costs are 5 hundredths of a
  percent for each fill.
- The two cases with 30 good years grow 9% a year and cost 1 hundredth of a percent. We made them
  hard on purpose: a rule that owns the market almost all the time looks good there without skill.
- Every run makes the real report with the public `results.report()` and reads its headline.
- The small edge moves an average day by 0.05%, the clear edge by 0.10%. Over 1,000 simulated
  years these rules have a Sharpe ratio of about 1.0 and 1.6 after costs.
- With 300 runs a share can be off by about 6 points at most, with 1,000 runs by about 3.
  Shares close to 0% or 100% are much more exact.

## What it changed

We ran the study, found weak spots, changed the report, and ran it again on markets that were not
used before. The results of the first rules, on markets made the same way, are in
[`verdict-study-before.json`](verdict-study-before.json).

- A strategy that read tomorrow's price from a ready-made column was called good every time. The
  report now looks for columns that move with the next price, and says "not checked" about every
  other prepared column.
- Without a search, a result now has to survive 1,000 tries, not 100.
- The winner of a search needs an 80% chance to beat cash, not 50%, to avoid "Probably luck."
- The question "Could luck do the same?" did not count the tries. In 30 good years about 5 in 100
  winners of 10 worthless versions were told "Holds up so far." Now the winner must beat the luckiest
  of all tries, and every strategy must reach 1%, not 5%. The price: the best of 1,000 settings of a
  clear edge is now confirmed 40 times in 100, not 67.

These rules make the report more careful, so a real edge gets "Not proven." more often than before.
We chose that side on purpose: a false "it works" costs money, a false "not proven" costs time.

## A second look with other markets

We wrote a second simulation with a different kind of market: jumps, months that are calm or wild,
and a trend that changes slowly over the years. Ten kinds, 250 to 1,000 runs each.

- Worthless strategies told "Holds up so far.": at most 0.5% in seven kinds where the report knew
  the number of tries. The best of 300, not mentioned to the report: 13.6%.
- Clear real edges in ten years told "Holds up so far.": 42% and 46%.
- When the report asked for more years, we let the same market run for that long. Of 95 clear edges
  64 were then confirmed. Of 40 worthless strategies none was.

That second simulation is not in this repository.

## What it does not show

The markets are invented, and the edges are of two simple kinds. Real markets change their
behaviour, and real mistakes are more creative. The study says how the report behaves, not what
your strategy will earn.

## Repeat it

```bash
python scripts/verdict_study.py --runs 1000 --search-runs 300 --save docs/verdict-study.json
python scripts/make_verdict_page.py
```

The seeds are fixed, so the same version gives the same table. It takes about an hour on two cores.
