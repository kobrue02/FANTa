"""FANTA grid search objective from parity efficiency, MED and Gini relative to the untuned baseline."""

PARITY_EFFICIENCY_BASELINE = 7.962342244537929 / 6.026569559145317  # ~1.3213
MED_BASELINE = 2.550
GINI_BASELINE = 0.06458277370883629


def parity_efficiency(token_parity_spread: float, avg_compression: float) -> float:
    """Return token-parity spread over average compression (lower is better), +inf without compression."""
    if avg_compression <= 0:
        return float("inf")
    return token_parity_spread / avg_compression


def tuning_objective(token_parity_spread: float, avg_compression: float, mean_med: float, gini: float) -> float:
    """Return the scalar a grid search minimizes, exactly 3.0 at the untuned baseline."""
    return (
        parity_efficiency(token_parity_spread, avg_compression) / PARITY_EFFICIENCY_BASELINE
        + mean_med / MED_BASELINE
        + gini / GINI_BASELINE
    )
