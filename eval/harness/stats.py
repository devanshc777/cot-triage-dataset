"""Significance testing for paired binary outcomes. Stdlib only.

McNemar's exact test is used because the same scripts are run through every system, so
the outcomes are paired. The exact binomial form is used rather than the chi-square
approximation: at 30 scripts the discordant-pair counts are small enough that the
approximation is not trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb


@dataclass
class TestResult:
    metric: str
    system_a: str
    system_b: str
    n_pairs: int
    b: int  # a correct, b wrong
    c: int  # a wrong, b correct
    delta: float
    p_value: float
    alpha: float
    significant: bool

    def as_row(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "comparison": f"{self.system_a} vs {self.system_b}",
            "n_pairs": self.n_pairs,
            "discordant_b": self.b,
            "discordant_c": self.c,
            "delta": round(self.delta, 4),
            "p_value": round(self.p_value, 5),
            "alpha_corrected": round(self.alpha, 5),
            "significant": "yes" if self.significant else "no",
        }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def compare_binary(
    metric: str,
    outcomes_a: dict[str, int],
    outcomes_b: dict[str, int],
    system_a: str,
    system_b: str,
    alpha: float,
) -> TestResult:
    """outcomes_* map script_id -> 1 (success) / 0 (failure)."""
    ids = sorted(set(outcomes_a) & set(outcomes_b))
    b = sum(1 for i in ids if outcomes_a[i] == 1 and outcomes_b[i] == 0)
    c = sum(1 for i in ids if outcomes_a[i] == 0 and outcomes_b[i] == 1)
    p = mcnemar_exact(b, c)
    rate_a = sum(outcomes_a[i] for i in ids) / len(ids) if ids else 0.0
    rate_b = sum(outcomes_b[i] for i in ids) / len(ids) if ids else 0.0
    return TestResult(
        metric=metric,
        system_a=system_a,
        system_b=system_b,
        n_pairs=len(ids),
        b=b,
        c=c,
        delta=rate_b - rate_a,
        p_value=p,
        alpha=alpha,
        significant=p < alpha,
    )


def bonferroni(alpha: float, n_comparisons: int) -> float:
    return alpha / n_comparisons if n_comparisons else alpha
