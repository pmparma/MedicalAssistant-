"""Small statistics helpers (no heavy dependencies)."""

import math
from math import comb
from typing import Dict, List


def accuracy_ci95(acc: float, n: int) -> float:
    """Half-width of the 95% normal-approximation confidence interval."""
    return 1.96 * math.sqrt(acc * (1 - acc) / n) if n else 0.0


def mcnemar(preds_a: List[str], preds_b: List[str], gold: List[str]) -> Dict:
    """Paired comparison of two systems on the same questions (exact McNemar test).

    fixed  = wrong in A, right in B
    broken = right in A, wrong in B
    """
    fixed = sum(a != g and b == g for a, b, g in zip(preds_a, preds_b, gold))
    broken = sum(a == g and b != g for a, b, g in zip(preds_a, preds_b, gold))
    n, k = fixed + broken, min(fixed, broken)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"fixed": fixed, "broken": broken, "p_value": p}
