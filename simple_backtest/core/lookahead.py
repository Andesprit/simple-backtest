"""Catch strategies that read the future."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from simple_backtest.core.outside import brought_along
from simple_backtest.strategy.vector import VectorStrategy

MAX_CUTS, SLOW_CUTS = 100, 16
SLOW = 0.05  # seconds for one call of signals()


@dataclass(frozen=True)
class LookaheadCheck:
    """Result of ``check_lookahead``.

    ``passed`` is None when nothing is proven: the strategy cannot run on a shorter history, or it
    reads prices, a file, or a trained model of its own (``brought``), which hiding rows cannot test.
    """

    passed: bool | None
    cuts: int
    first_change: pd.Timestamp | None = None
    reason: str | None = None
    brought: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.passed is True


def _positions(strategy: VectorStrategy, data: pd.DataFrame) -> np.ndarray:
    strategy.reset_state()
    values = np.asarray(strategy.signals(data.copy()), dtype=float)
    if values.shape != (len(data),):
        raise ValueError(f"signals() returned {values.shape} values for {len(data)} rows")
    return np.nan_to_num(values, nan=0.0)


def check_lookahead(strategy: VectorStrategy, data: pd.DataFrame) -> LookaheadCheck:
    """Hide the end of the history, again and again, and see whether earlier signals change.

    A decision made on a given day cannot depend on what happened later. If cutting off the
    later rows changes it, the strategy used information it could not have had.

    :param strategy: Strategy to check
    :param data: The same data used in the backtest
    :return: ``LookaheadCheck``, true only when every signal stayed the same
    """
    started = perf_counter()
    whole = _positions(strategy, data)
    most = MAX_CUTS if perf_counter() - started < SLOW else SLOW_CUTS
    # Decision days reveal the most, so most of the cuts fall on them.
    changes = np.flatnonzero(np.diff(whole)) + 1
    first = min(max(strategy.required_history, 1), len(data) - 1)
    wanted = np.concatenate(
        [
            np.linspace(first, len(data) - 2, most // 4),
            changes[np.linspace(0, len(changes) - 1, most - most // 4).astype(int)]
            if len(changes)
            else [],
        ]
    ).astype(int)
    cuts = np.unique(wanted[(wanted >= first) & (wanted < len(data) - 1)])
    if not len(cuts):
        return LookaheadCheck(None, 0, reason="the history is too short to cut")

    for cut in cuts:
        try:
            shorter = _positions(strategy, data.iloc[: cut + 1])
        except Exception as error:
            return LookaheadCheck(None, len(cuts), reason=f"{type(error).__name__}: {error}")
        changed = np.flatnonzero(np.abs(shorter - whole[: cut + 1]) > 1e-9)
        if len(changed):
            return LookaheadCheck(False, len(cuts), first_change=data.index[changed[0]])
    # After a short history, anything longer in the strategy's memory came from somewhere else.
    _positions(strategy, data.iloc[: cuts[0] + 1])
    brought = brought_along(strategy, int(cuts[0]) + 1, data.index[cuts[0]])
    brought += [name for name in strategy._brought if name not in brought]
    if brought:
        reason = f"it reads {', '.join(brought)}, which this test cannot hide"
        return LookaheadCheck(None, len(cuts), reason=reason, brought=tuple(brought))
    return LookaheadCheck(True, len(cuts))
