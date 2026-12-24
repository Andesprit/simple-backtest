"""A second engine, written only from the documented rules, to check the real ones.

Plain Python floats, one bar at a time, no code shared with the package. It is slow
and obvious on purpose: when it disagrees with the fast engines, read this one.
"""


def commission(kind, value, quantity, price):
    """Fee for one fill."""
    worth = quantity * price
    if kind == "flat":
        return value
    if kind == "percentage":
        return worth * value
    fee, floor = 0.0, 0.0
    for ceiling, rate in value:  # each slice of the trade pays its own tier's rate
        if worth > floor:
            fee += (min(worth, ceiling) - floor) * rate
        floor = ceiling
    return fee


def largest_quantity(kind, value, budget, price):
    """Most units whose cost plus fee stays within the budget."""
    low, high = 0.0, budget / price
    for _ in range(100):
        middle = (low + high) / 2
        if middle * price + commission(kind, value, middle, price) <= budget:
            low = middle
        else:
            high = middle
    return low


def simulate(bars, targets, start, end, capital, rules):
    """Return equity per bar, fills, and the total of every cost.

    ``bars`` holds (open, high, low, close) tuples. ``targets[i]`` is the position
    wanted at the close of bar i, so it is filled on bar i + 1.
    """
    kind, value = rules.get("commission", ("flat", 0.0))
    adverse = (rules.get("slippage_bps", 0) + rules.get("spread_bps", 0) / 2) / 10_000
    fill_at = rules.get("execution_price", "open")
    stop_loss = rules.get("stop_loss")
    per_year = rules.get("periods_per_year", 252)
    rates = rules.get("cash_rates", [0.0] * len(bars))
    borrow = rules.get("borrow_rate", 0.0)

    cash, units, stop = capital, 0.0, None
    equity, fills = [], []
    totals = {"commission": 0.0, "slippage": 0.0, "interest": 0.0, "borrow": 0.0, "market": 0.0}
    last_target = 0.0

    def trade(bar, signed_units, reference):
        nonlocal cash, units
        price = reference * (1 + adverse if signed_units > 0 else 1 - adverse)
        fee = commission(kind, value, abs(signed_units), price)
        cash -= signed_units * price + fee
        units += signed_units
        totals["commission"] += fee
        totals["slippage"] += abs(signed_units) * abs(price - reference)
        totals["market"] -= signed_units * reference
        fills.append((bar, signed_units, price, fee))
        return price

    def check_stop(bar):
        nonlocal stop, units
        if stop is None or units == 0:
            return
        opened, high, low, _ = bars[bar]
        if units > 0 and low <= stop:
            trade(bar, -units, min(opened, stop))
        elif units < 0 and high >= stop:
            trade(bar, -units, max(opened, stop))
        else:
            return
        units, stop = 0.0, None

    for bar in range(start, end + 1):
        opened, high, low, close = bars[bar]
        price = {"open": opened, "close": close, "typical": (high + low + close) / 3}[fill_at]
        if fill_at != "open":
            check_stop(bar)

        target = targets[bar - 1]
        if target != last_target:
            if units != 0:
                trade(bar, -units, price)
                units, stop = 0.0, None
            if target != 0 and cash > 0:
                direction = 1 if target > 0 else -1
                paid = price * (1 + direction * adverse)
                quantity = largest_quantity(kind, value, abs(target) * cash, paid)
                if quantity > 0:
                    trade(bar, direction * quantity, price)
                    if stop_loss is not None:
                        stop = paid * (1 - direction * stop_loss)
            last_target = target

        if bar == end and rules.get("final_liquidation") and units != 0:
            trade(bar, -units, price)
            units, stop = 0.0, None
        if fill_at == "open":
            check_stop(bar)

        if units < 0:
            fee = -units * close * borrow / per_year
            cash -= fee
            totals["borrow"] += fee
        if cash > 0:
            earned = cash * rates[bar] / per_year
            cash += earned
            totals["interest"] += earned
        equity.append(cash + units * close)

    totals["market"] += units * bars[end][3]
    return equity, fills, totals
