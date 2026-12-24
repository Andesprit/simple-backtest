# Product

## Register

brand

## Platform

web

## Users

The primary audience is Python developers and quantitative hobbyists who want to test single-asset trading ideas against their own OHLC(V) data. They need to understand the accounting model, inspect the strategy logic, and compare results without adopting a large trading platform.

## Product Purpose

Test a trading rule on past prices and know how far to trust the answer. The library runs the test; the report page questions it.

## Positioning

A backtest that argues back. Small, open, and honest about its limits. Bring your own data; it covers one instrument at a time, long or short.

## The one thing to protect

`results.report("report.html")` must stay one line, one file, and one careful page. The best verdict it can give is "Holds up so far." Never add a promise of profit, a score to compete on, or a hidden warning.

## Conversion & proof

- Primary action: install from PyPI. Secondary: open the full report, then the source.
- Remembered after ten seconds: it told me my best strategy was not proven.
- Proof: a real report on real Bitcoin prices, made by a script in the repository; results checked against hand-worked examples and a second, independent engine.

## What it will not do

Connect to a broker, place orders, supply market data, or simulate futures, options, leverage, margin calls, taxes, or portfolios.

## Brand Personality

Precise, quietly confident, and technically honest. The experience should create calm confidence through clear explanations and real product artifacts rather than trading hype.

## Anti-references

Avoid speculative-performance claims, trading-floor theatrics, generic dark terminal styling, stock SaaS card grids, and visuals that imply unsupported leverage, derivatives, or live execution.

## Design Principles

1. Show real output only. Never a drawn or invented chart presented as a result.
2. Make scope a trust signal rather than hiding limitations.
3. Let visitors move from understanding to installation without friction.
4. Prefer technical clarity over marketing superlatives.
5. Keep the marketing surface independent from the Python package.

## Accessibility & Inclusion

Meet WCAG 2.1 AA contrast and interaction requirements. Support keyboard navigation, clear focus states, readable code at narrow widths, touch-friendly targets, and a reduced-motion experience.
