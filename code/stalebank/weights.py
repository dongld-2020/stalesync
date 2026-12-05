"""Scalar weighting rules of the spec (pure python; shared by all backends).

Spec v1, "Server flush":
  1. s_k = (1 + tau_k)^(-a)            (variants: constant s=1; exponential exp(-b tau))
  2. Ltil_k = L_k / sum_j L_j ; q_k = (1 - Ltil_k) / sum_j (1 - Ltil_j)   (FedNolowe, M >= 2)
     quality disabled -> q_k = 1/M
  3. a_k = s_k q_k / sum_j s_j q_j
  5. spec v2 (DEFAULT "decoupled"): sbar = (1/M) sum_k s_k ; ablation "coupled": sbar = sum_k q_k s_k
     lambda_eff = 1 - (1 - lambda_t) sbar
     lambda_t = l_init + (l_final - l_init) (1 - exp(-gamma t))
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

STALENESS_FORMS = ("none", "poly", "exp")
QUALITY_MODES = ("off", "current", "lagged")
RETENTION_MODES = ("decoupled", "coupled")


def staleness_discount(tau: int, form: str = "poly", a: float = 0.5, b: float = 0.1) -> float:
    """s(tau). ``none`` -> 1; ``poly`` -> (1+tau)^-a ; ``exp`` -> exp(-b tau)."""
    if tau < 0:
        raise ValueError(f"negative staleness {tau}")
    if form == "none":
        return 1.0
    if form == "poly":
        if a < 0:
            raise ValueError("a must be >= 0")
        return float((1.0 + tau) ** (-a))
    if form == "exp":
        if b < 0:
            raise ValueError("b must be >= 0")
        return float(math.exp(-b * tau))
    raise ValueError(f"unknown staleness form {form!r}; expected one of {STALENESS_FORMS}")


def fednolowe_quality(losses: Sequence[float]) -> List[float]:
    """Two-stage FedNolowe normalisation within the buffer (spec step 2).

    Edge cases (Open decision OD-Q1 in README): M == 1 -> [1.0]; all losses zero (sum L == 0)
    -> uniform. Negative or non-finite losses raise.
    """
    m = len(losses)
    if m == 0:
        return []
    for x in losses:
        if not math.isfinite(x) or x < 0:
            raise ValueError(f"quality signal must be finite and >= 0, got {x}")
    if m == 1:
        return [1.0]
    total = float(sum(losses))
    if total <= 0.0:
        return [1.0 / m] * m
    ltil = [x / total for x in losses]
    num = [1.0 - lt for lt in ltil]
    den = float(sum(num))  # == m - 1 analytically
    return [x / den for x in num]


def lambda_schedule(t: int, l_init: float, l_final: float, gamma: float) -> float:
    """SelfDistillCore schedule lambda_t = l_init + (l_final - l_init)(1 - exp(-gamma t))."""
    lam = l_init + (l_final - l_init) * (1.0 - math.exp(-gamma * t))
    if not (0.0 <= lam < 1.0 + 1e-12):
        raise ValueError(f"lambda_t={lam} outside [0,1]")
    return lam


@dataclass
class MixingResult:
    s: List[float]
    q: List[float]
    a: List[float]
    sbar: float


def stalebank_mixing(
    taus: Sequence[int],
    losses: Optional[Sequence[float]],
    staleness_form: str,
    a_exp: float,
    b_exp: float,
    retention: str = "decoupled",
) -> MixingResult:
    """Steps 1-3 and the sbar of step 5. ``losses=None`` means quality disabled (q_k = 1/M).

    retention="decoupled" (spec v2 default): sbar = mean_k s_k ; "coupled" (v1, ablation): sum_k q_k s_k.
    """
    if retention not in RETENTION_MODES:
        raise ValueError(f"unknown retention {retention!r}; expected one of {RETENTION_MODES}")
    m = len(taus)
    s = [staleness_discount(int(t), staleness_form, a_exp, b_exp) for t in taus]
    q = [1.0 / m] * m if losses is None else fednolowe_quality(losses)
    raw = [sk * qk for sk, qk in zip(s, q)]
    z = float(sum(raw))
    if z <= 0.0 or not math.isfinite(z):
        # only reachable if every s_k underflows to 0 (huge tau with exp form): fall back to q
        a = list(q)
    else:
        a = [r / z for r in raw]
    sbar = float(sum(raw)) if retention == "coupled" else float(sum(s)) / m
    return MixingResult(s=s, q=q, a=a, sbar=sbar)


def lambda_effective(lambda_t: float, sbar: float) -> float:
    """lambda_eff = 1 - (1 - lambda_t) * sbar  (spec step 5)."""
    return 1.0 - (1.0 - lambda_t) * sbar
