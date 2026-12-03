"""
How much do the vulnerability rankings depend on the chosen weights?

Three checks, all standard in multi-criteria decision analysis:

1. Entropy weights — an objective, data-driven weighting: criteria whose values differ more
   between wards carry more information and get more weight. Compared with the expert weights.
2. Leave-one-out — drop each criterion in turn (re-normalise the rest) and see how much the
   ranking changes. Answers "does indicator X drive the results?" (e.g. SC/ST share).
3. Monte Carlo — re-run TOPSIS with thousands of random weight sets and count how often each
   ward stays in the top 20. Wards that are top-20 under almost any weights are robust priorities.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config
from .topsis import run_topsis

COLS = [c.column for c in config.CRITERIA]
DIRS = np.array([c.direction for c in config.CRITERIA])
TOP_N = 20


def _scores(wards: pd.DataFrame, weights) -> np.ndarray:
    return run_topsis(wards[COLS].values, weights, DIRS).scores


def _ranks(scores: np.ndarray) -> np.ndarray:
    return pd.Series(scores).rank(ascending=False, method="min").to_numpy()


def entropy_weights(wards: pd.DataFrame) -> dict:
    x = wards[COLS].to_numpy(dtype=float)
    lo, hi = x.min(axis=0), x.max(axis=0)
    norm = (x - lo) / np.where(hi > lo, hi - lo, 1)
    norm = np.where(DIRS > 0, norm, 1 - norm) + 1e-9          # higher = more vulnerable
    p = norm / norm.sum(axis=0)
    e = -(p * np.log(p)).sum(axis=0) / np.log(len(x))
    d = 1 - e
    return dict(zip(COLS, d / d.sum()))


def compare(wards: pd.DataFrame, w_a: dict, w_b: dict) -> dict:
    a, b = _scores(wards, [w_a[c] for c in COLS]), _scores(wards, [w_b[c] for c in COLS])
    top_a = set(np.argsort(-a)[:TOP_N])
    top_b = set(np.argsort(-b)[:TOP_N])
    return {"spearman": spearmanr(a, b).statistic, "top_overlap": len(top_a & top_b)}


def leave_one_out(wards: pd.DataFrame, weights: dict) -> pd.DataFrame:
    base_w = [weights[c] for c in COLS]
    base = _scores(wards, base_w)
    base_top = set(np.argsort(-base)[:TOP_N])
    rows = []
    for i, crit in enumerate(config.CRITERIA):
        w = list(base_w)
        w[i] = 0.0
        s = _scores(wards, w)
        top = set(np.argsort(-s)[:TOP_N])
        moved = np.abs(_ranks(s) - _ranks(base))
        rows.append({"Indicator removed": crit.label, "Weight": weights[crit.column],
                     "Rank correlation with baseline": spearmanr(base, s).statistic,
                     f"Top-{TOP_N} wards unchanged": len(base_top & top),
                     "Median rank shift": float(np.median(moved)), "Largest rank shift": int(moved.max())})
    return pd.DataFrame(rows)


def monte_carlo(wards: pd.DataFrame, weights: dict, n: int = 2000, concentration: float | None = 20.0,
                seed: int = 0) -> pd.DataFrame:
    """
    concentration=None → weights drawn uniformly from all possible weightings (Dirichlet(1,…,1)).
    concentration=k    → weights drawn around the expert weights (Dirichlet(k·w)); larger k = closer.
    """
    rng = np.random.default_rng(seed)
    w0 = np.array([weights[c] for c in COLS])
    alpha = np.ones(len(COLS)) if concentration is None else concentration * w0 / w0.sum()
    samples = rng.dirichlet(alpha, size=n)
    ranks = np.empty((n, len(wards)))
    for k, w in enumerate(samples):
        ranks[k] = _ranks(_scores(wards, w))
    return pd.DataFrame({
        "Ward": wards["Ward"].values,
        f"% of runs in top {TOP_N}": (ranks <= TOP_N).mean(axis=0) * 100,
        "Median rank": np.median(ranks, axis=0),
        "Best rank (5th pct)": np.percentile(ranks, 5, axis=0),
        "Worst rank (95th pct)": np.percentile(ranks, 95, axis=0),
    })
