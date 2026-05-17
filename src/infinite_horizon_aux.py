"""
Infinite-Horizon Auxiliary Market-Making Model
===============================================
Reproduces the paper's auxiliary infinite-horizon market-making result with
discounted exponential utility, focusing on:
  - Stationary reservation bid and ask price formulas
  - Admissibility condition verification
  - Sensitivity analysis over inventory, gamma, sigma, and omega

All formulas are implemented exactly as described in the paper.
Custom implementation — Context7 found no library equivalent for this
specific infinite-horizon control model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Union


# ---------------------------------------------------------------------------
# Admissibility and omega construction
# ---------------------------------------------------------------------------

def omega_bound(gamma: float, sigma: float, qmax: int) -> float:
    """
    Compute the paper's suggested discount parameter omega for a bounded
    inventory grid [-qmax, qmax].

    omega = (1/2) * gamma^2 * sigma^2 * (qmax + 1)^2

    This choice ensures the admissibility condition omega > (1/2)*gamma^2*sigma^2*q^2
    holds for all q in [-qmax, qmax].

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient (> 0).
    sigma : float
        Mid-price volatility (> 0).
    qmax : int
        Maximum absolute inventory level.

    Returns
    -------
    float
        Discount parameter omega.
    """
    assert gamma > 0, "gamma must be positive"
    assert sigma > 0, "sigma must be positive"
    assert qmax > 0, "qmax must be positive"
    return 0.5 * gamma**2 * sigma**2 * (qmax + 1)**2


def check_admissibility(gamma: float, sigma: float, omega: float,
                         q_grid: np.ndarray) -> dict:
    """
    Check the admissibility condition omega > (1/2)*gamma^2*sigma^2*q^2
    for all inventory states in q_grid.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    omega : float
        Discount parameter.
    q_grid : np.ndarray
        Array of inventory states to check.

    Returns
    -------
    dict
        Dictionary with keys:
          'admissible': bool — True if condition holds for all q
          'min_margin': float — minimum (omega - threshold) across q_grid
          'violations': np.ndarray — q values where condition fails
    """
    thresholds = 0.5 * gamma**2 * sigma**2 * q_grid**2
    margins = omega - thresholds
    violations = q_grid[margins <= 0]
    return {
        "admissible": bool(len(violations) == 0),
        "min_margin": float(np.min(margins)),
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Stationary reservation price functions
# ---------------------------------------------------------------------------

def _denominator(gamma: float, sigma: float, omega: float, q: float) -> float:
    """
    Compute the denominator 2*omega - gamma^2*q^2*sigma^2 used in the
    stationary reservation price formulas.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    omega : float
        Discount parameter.
    q : float
        Inventory state.

    Returns
    -------
    float
        Denominator value (must be strictly positive for admissibility).
    """
    return 2 * omega - gamma**2 * q**2 * sigma**2


def stationary_reservation_ask(s: float, q: float,
                                gamma: float, sigma: float,
                                omega: float) -> float:
    """
    Compute the stationary reservation ask price under the infinite-horizon
    discounted exponential utility objective.

    r_bar^a(s,q) = s + (1/gamma) * ln(1 + ((1-2q)*gamma^2*sigma^2)
                                          / (2*omega - gamma^2*q^2*sigma^2))

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    gamma : float
        Risk aversion coefficient (> 0).
    sigma : float
        Volatility (> 0).
    omega : float
        Discount parameter (must satisfy admissibility condition).

    Returns
    -------
    float
        Stationary reservation ask price.

    Raises
    ------
    ValueError
        If the admissibility condition is violated or log argument is non-positive.
    """
    assert gamma > 0, "gamma must be positive"
    assert sigma > 0, "sigma must be positive"

    denom = _denominator(gamma, sigma, omega, q)
    if denom <= 0:
        raise ValueError(
            f"Admissibility violated: denominator={denom:.6f} <= 0 for q={q}. "
            f"Increase omega or reduce |q|."
        )

    numerator = (1 - 2 * q) * gamma**2 * sigma**2
    log_arg = 1 + numerator / denom

    if log_arg <= 0:
        raise ValueError(
            f"Log argument non-positive: {log_arg:.6f} for q={q}. "
            f"Check parameter values."
        )

    return s + (1 / gamma) * np.log(log_arg)


def stationary_reservation_bid(s: float, q: float,
                                gamma: float, sigma: float,
                                omega: float) -> float:
    """
    Compute the stationary reservation bid price under the infinite-horizon
    discounted exponential utility objective.

    r_bar^b(s,q) = s + (1/gamma) * ln(1 + ((-1-2q)*gamma^2*sigma^2)
                                          / (2*omega - gamma^2*q^2*sigma^2))

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    gamma : float
        Risk aversion coefficient (> 0).
    sigma : float
        Volatility (> 0).
    omega : float
        Discount parameter (must satisfy admissibility condition).

    Returns
    -------
    float
        Stationary reservation bid price.

    Raises
    ------
    ValueError
        If the admissibility condition is violated or log argument is non-positive.
    """
    assert gamma > 0, "gamma must be positive"
    assert sigma > 0, "sigma must be positive"

    denom = _denominator(gamma, sigma, omega, q)
    if denom <= 0:
        raise ValueError(
            f"Admissibility violated: denominator={denom:.6f} <= 0 for q={q}."
        )

    numerator = (-1 - 2 * q) * gamma**2 * sigma**2
    log_arg = 1 + numerator / denom

    if log_arg <= 0:
        raise ValueError(
            f"Log argument non-positive: {log_arg:.6f} for q={q}. "
            f"Check parameter values."
        )

    return s + (1 / gamma) * np.log(log_arg)


def stationary_reservation_mid(s: float, q: float,
                                gamma: float, sigma: float,
                                omega: float) -> float:
    """
    Compute the stationary average reservation price.

    r_bar(s,q) = (r_bar^a + r_bar^b) / 2

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    omega : float
        Discount parameter.

    Returns
    -------
    float
        Stationary average reservation price.
    """
    r_a = stationary_reservation_ask(s, q, gamma, sigma, omega)
    r_b = stationary_reservation_bid(s, q, gamma, sigma, omega)
    return (r_a + r_b) / 2


# ---------------------------------------------------------------------------
# Grid evaluation and tabulation utilities
# ---------------------------------------------------------------------------

def evaluate_stationary_prices(s: float, q_grid: np.ndarray,
                                gamma: float, sigma: float,
                                omega: float) -> pd.DataFrame:
    """
    Evaluate stationary reservation prices over an inventory grid.

    Parameters
    ----------
    s : float
        Current mid-price.
    q_grid : np.ndarray
        Array of inventory states.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    omega : float
        Discount parameter.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: q, r_ask, r_bid, r_mid, ask_spread, bid_spread.
    """
    records = []
    for q in q_grid:
        try:
            r_a = stationary_reservation_ask(s, q, gamma, sigma, omega)
            r_b = stationary_reservation_bid(s, q, gamma, sigma, omega)
            r_m = (r_a + r_b) / 2
            records.append({
                "q": int(q),
                "r_ask": r_a,
                "r_bid": r_b,
                "r_mid": r_m,
                "ask_spread": r_a - s,
                "bid_spread": s - r_b,
            })
        except ValueError as e:
            records.append({
                "q": int(q),
                "r_ask": np.nan,
                "r_bid": np.nan,
                "r_mid": np.nan,
                "ask_spread": np.nan,
                "bid_spread": np.nan,
            })
    return pd.DataFrame(records)


def sensitivity_to_qmax(s: float, gamma: float, sigma: float,
                         qmax_values: list[int]) -> dict[int, pd.DataFrame]:
    """
    Study sensitivity of stationary prices to the choice of qmax.

    For each qmax, constructs the bounded inventory grid and the corresponding
    omega via the paper's suggested formula, then evaluates stationary prices.

    Parameters
    ----------
    s : float
        Current mid-price.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    qmax_values : list of int
        List of qmax values to evaluate.

    Returns
    -------
    dict
        Dictionary mapping qmax -> DataFrame of stationary prices.
    """
    results = {}
    for qmax in qmax_values:
        q_grid = np.arange(-qmax, qmax + 1, dtype=float)
        omega = omega_bound(gamma, sigma, qmax)
        df = evaluate_stationary_prices(s, q_grid, gamma, sigma, omega)
        results[qmax] = df
    return results
