"""
TOPSIS — Technique for Order of Preference by Similarity to Ideal Solution.

Here it ranks wards by heat VULNERABILITY. For each ward:

1. Normalise every criterion to 0–1 with min–max scaling so units don't matter.
   (Classic vector normalisation is avoided on purpose: it divides by the column's
   length, so criteria with a large offset and small spread — e.g. temperatures of
   36–41 °C — end up almost identical for every ward and silently lose their weight.)
2. Multiply by the criterion weight.
3. Find two reference profiles:
     * most-vulnerable  — worst observed value of every criterion
     * least-vulnerable — best observed value of every criterion
4. Score = distance to least-vulnerable / (distance to most + distance to least).
   Score 1.0 = identical to the most-vulnerable profile, 0.0 = the safest.

`reference` lets us score modified data (policy simulations, counterfactuals)
against the BASELINE reference profiles. Without that, improving every ward
equally would change nothing, because plain TOPSIS is purely relative.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class TopsisReference:
    mins: np.ndarray             # column minimum (baseline)
    spans: np.ndarray            # column max − min (baseline)
    most_vulnerable: np.ndarray  # weighted, normalised
    least_vulnerable: np.ndarray


@dataclass
class TopsisResult:
    scores: np.ndarray       # closeness to the most-vulnerable profile (0–1)
    weighted: np.ndarray     # weighted normalised matrix
    reference: TopsisReference


def run_topsis(matrix, weights, directions, reference: TopsisReference | None = None) -> TopsisResult:
    x = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    d = np.asarray(directions)
    if x.ndim != 2 or x.shape[1] != len(w) or len(w) != len(d):
        raise ValueError("matrix columns, weights and directions must have the same length")
    if np.any(w < 0) or w.sum() == 0:
        raise ValueError("weights must be non-negative and not all zero")
    w = w / w.sum()

    if reference is None:
        mins = x.min(axis=0)
        spans = x.max(axis=0) - mins
        spans[spans == 0] = 1.0
        v = (x - mins) / spans * w
        most = np.where(d > 0, v.max(axis=0), v.min(axis=0))
        least = np.where(d > 0, v.min(axis=0), v.max(axis=0))
        reference = TopsisReference(mins, spans, most, least)
    else:
        v = (x - reference.mins) / reference.spans * w
        # Don't extrapolate beyond the observed range: a ward can become
        # as good as the best ward we've seen, but not "better than best".
        lo = np.minimum(reference.most_vulnerable, reference.least_vulnerable)
        hi = np.maximum(reference.most_vulnerable, reference.least_vulnerable)
        v = np.clip(v, lo, hi)

    d_most = np.sqrt(((v - reference.most_vulnerable) ** 2).sum(axis=1))
    d_least = np.sqrt(((v - reference.least_vulnerable) ** 2).sum(axis=1))
    total = d_most + d_least
    scores = np.divide(d_least, total, out=np.zeros_like(total), where=total > 0)
    return TopsisResult(scores, v, reference)


def contributions(result: TopsisResult) -> np.ndarray:
    """
    Share of each criterion in a ward's distance from the least-vulnerable profile.
    Rows sum to 1 (or 0 for a ward that IS the least-vulnerable profile).
    This answers: "which factors make this ward differ from the safest ward?"
    """
    sq = (result.weighted - result.reference.least_vulnerable) ** 2
    total = sq.sum(axis=1, keepdims=True)
    return np.divide(sq, total, out=np.zeros_like(sq), where=total > 0)
