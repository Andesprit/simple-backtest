"""How much of a result can be explained by trying many versions and keeping the best.

Two published tests, in plain numpy:

- The deflated Sharpe ratio (Bailey and Lopez de Prado, 2014) asks how likely it is that
  the true Sharpe ratio is above zero after counting every version that was tried.
- The probability of backtest overfitting (Bailey, Borwein, Lopez de Prado and Zhu, 2015)
  picks the winner on one half of the history and looks up its rank on the other half,
  for every way of splitting the history into halves.
"""

from itertools import combinations
from math import e, sqrt
from statistics import NormalDist

import numpy as np

BLOCKS = 10  # 252 ways to choose five of ten blocks
NORMAL = NormalDist()
EULER = 0.5772156649015329


def expected_best(trials: float) -> float:
    """Return how many standard errors above zero the best of ``trials`` useless versions lands."""
    if trials <= 1:
        return 0.0
    return (1 - EULER) * NORMAL.inv_cdf(1 - 1 / trials) + EULER * NORMAL.inv_cdf(
        1 - 1 / (trials * e)
    )


def sharpe_error(returns: np.ndarray) -> tuple[float, float]:
    """Return the per-period Sharpe ratio and its standard error, allowing for fat tails."""
    count, spread = len(returns), returns.std(ddof=1) if len(returns) > 2 else 0.0
    if spread < 1e-13:
        return 0.0, 0.0
    sharpe = returns.mean() / spread
    scores = (returns - returns.mean()) / returns.std()
    skew, kurtosis = (scores**3).mean(), (scores**4).mean()
    variance = (1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2) / (count - 1)
    return float(sharpe), sqrt(max(float(variance), 1e-18))


def deflated_sharpe(returns: np.ndarray, trials: float, trial_spread: float | None = None) -> float:
    """Return the probability that the true Sharpe ratio is above zero after ``trials`` tries.

    :param returns: Returns per period above the risk-free rate
    :param trials: Number of versions tried
    :param trial_spread: Standard deviation of the per-period Sharpe ratios of all versions;
        the standard error of this one is used when it is unknown
    """
    sharpe, error = sharpe_error(returns)
    if error == 0:
        return 0.0
    luck = (error if trial_spread is None else trial_spread) * expected_best(trials)
    return NORMAL.cdf((sharpe - luck) / error)


def allowed_tries(returns: np.ndarray, confidence: float = 0.95) -> int:
    """Return how many versions may have been tried before the result stops being convincing."""
    if deflated_sharpe(returns, 1) < confidence:
        return 0
    low, high = 1, 2
    while high < 10**9 and deflated_sharpe(returns, high) >= confidence:
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        if deflated_sharpe(returns, middle) >= confidence:
            low = middle
        else:
            high = middle
    return low


def block_sums(returns: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """Return count, sum, sum of squares, and timing score per block and candidate.

    The timing score is what a candidate earned beyond its usual share of the market's move,
    in standard errors. The result has the shape (4, blocks, candidates).

    :param returns: Returns per period, one column per candidate
    :param hold: Returns of buying and holding over the same periods
    """
    edges = np.linspace(0, len(returns), BLOCKS + 1).astype(int)
    parts = [returns[a:b] for a, b in zip(edges[:-1], edges[1:])]
    market = hold - hold.mean()
    share = market @ returns / max(float(market @ market), 1e-18)
    rest = [part - np.outer(hold[a:b], share) for part, a, b in zip(parts, edges, edges[1:])]
    noise = np.sqrt(sum(np.square(part - part.mean(axis=0)).sum(axis=0) for part in rest))
    noise = np.maximum(noise / np.sqrt(max(len(returns), 1)), 1e-12)
    return np.array(
        [
            [np.full(returns.shape[1], len(part)) for part in parts],
            [part.sum(axis=0) for part in parts],
            [np.square(part).sum(axis=0) for part in parts],
            [part.sum(axis=0) / noise / np.sqrt(max(len(part), 1)) for part in rest],
        ],
        dtype=float,
    )


def timing_spread(blocks: np.ndarray) -> float | None:
    """Return how much luck differs between the candidates: 1 when they have nothing in common.

    Skill shows in every block, so only the part that changes from block to block counts.

    :param blocks: Output of ``block_sums`` for all candidates
    """
    scores = blocks[3]
    if scores.shape[1] < 2 or not np.isfinite(scores).all():
        return None
    luck = scores - scores.mean(axis=0) - scores.mean(axis=1, keepdims=True) + scores.mean()
    freedom = (scores.shape[0] - 1) * (scores.shape[1] - 1)
    return min(float(np.sqrt(np.square(luck).sum() / freedom)), 1.0)


def overfitting_probability(blocks: np.ndarray) -> float | None:
    """Return how often the best version of one half ends below the middle in the other half.

    :param blocks: Output of ``block_sums`` for all candidates
    """
    if blocks.shape[2] < 2 or (blocks[0] < 2).any() or not np.isfinite(blocks).all():
        return None

    def sharpe(chosen: tuple[int, ...]) -> np.ndarray:
        count, total, squares = blocks[:3, list(chosen)].sum(axis=1)
        mean = total / count
        spread = np.sqrt(np.maximum(squares / count - mean**2, 0))
        return np.where(spread < 1e-12, 0.0, mean / np.maximum(spread, 1e-12))

    failures = []
    for train in combinations(range(BLOCKS), BLOCKS // 2):
        test = tuple(set(range(BLOCKS)) - set(train))
        winner, scores = int(sharpe(train).argmax()), sharpe(test)
        # Ties count half, so identical versions sit in the middle rather than at the bottom.
        below = (scores < scores[winner]).sum() + ((scores == scores[winner]).sum() - 1) / 2
        failures.append(below / (len(scores) - 1) < 0.5)
    return float(np.mean(failures))
