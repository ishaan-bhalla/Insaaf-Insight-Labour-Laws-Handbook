"""Significance helpers shared by run_eval.py and sweep_retrieval.py.

Both scripts report differences between two measurements over the same questions, and both
need the same two things: an interval around a single rate, and a test for whether a change
between two rates means anything. They each carried their own copy, which is how two copies
of one formula drift apart.

Nothing here is specific to this project except the size of the eval set, which is the whole
reason these functions exist: on 56 questions, most of the differences worth reporting are
indistinguishable from noise, and reporting them without a p-value is how a sweep's luckiest
configuration becomes a finding.
"""
from __future__ import annotations

from math import comb, sqrt

# Six one-directional flips is the smallest number that reaches p<0.05, because the two-sided
# exact p for an all-one-direction result is 2 / 2**n. Quoted in both scripts' output.
FLIPS_FOR_SIGNIFICANCE = 6


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials.

    The normal approximation (k/n +/- 1.96*sqrt(p(1-p)/n)) is badly wrong near 0 and 1, and
    this eval lives near 1: at 24/24 it gives [1.0, 1.0], claiming certainty from 24 questions.
    Wilson gives [0.86, 1.00].
    """
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes on the same questions.

    Only the discordant pairs carry information: questions both runs get right (or both get
    wrong) say nothing about which is better. So a config that gains 8 and loses 1 is tested
    on 9 observations, not on 56.

    With few discordant pairs the test cannot reach significance at all. Five one-directional
    flips give p=0.0625, so a 24-question set whose baseline fails 3 cannot demonstrate ANY
    retrieval improvement -- a property of the eval set's size, not of the change being tested.
    """
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n, 1.0)


def verdict(p: float) -> str:
    """The sentence that goes next to a p-value, so neither script has to phrase it itself."""
    return ("distinguishable from noise (p<0.05)" if p < 0.05
            else "NOT distinguishable from noise -- do not report as an improvement")
