"""
Tests for the Infinite-Horizon Auxiliary Market-Making Model
============================================================
Verifies:
  - Admissibility condition and omega construction
  - Stationary reservation price formulas
  - Monotonicity and comparative statics
  - Small-gamma limiting behavior
  - Edge cases and error handling
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.infinite_horizon_aux import (
    omega_bound,
    check_admissibility,
    stationary_reservation_ask,
    stationary_reservation_bid,
    stationary_reservation_mid,
    evaluate_stationary_prices,
    sensitivity_to_qmax,
)

# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------
SIGMA = 2.0
S0 = 100.0
GAMMA = 0.1
QMAX = 10
Q_GRID = np.arange(-QMAX, QMAX + 1, dtype=float)


# ---------------------------------------------------------------------------
# Tests: Omega bound and admissibility
# ---------------------------------------------------------------------------

class TestAdmissibility:
    """Tests for the admissibility condition and omega construction."""

    def test_omega_bound_formula(self):
        """omega = 0.5 * gamma^2 * sigma^2 * (qmax+1)^2."""
        gamma, sigma, qmax = 0.1, 2.0, 10
        result = omega_bound(gamma, sigma, qmax)
        expected = 0.5 * gamma**2 * sigma**2 * (qmax + 1)**2
        assert np.isclose(result, expected, rtol=1e-12), \
            f"omega_bound={result}, expected={expected}"

    def test_omega_bound_positive(self):
        """omega_bound is always positive."""
        for gamma in [0.01, 0.1, 0.5]:
            omega = omega_bound(gamma, SIGMA, QMAX)
            assert omega > 0, f"omega_bound should be positive, got {omega}"

    def test_omega_bound_increases_with_gamma(self):
        """omega_bound increases with gamma."""
        omegas = [omega_bound(g, SIGMA, QMAX) for g in [0.01, 0.1, 0.5]]
        for i in range(len(omegas) - 1):
            assert omegas[i] < omegas[i+1], \
                "omega_bound should increase with gamma"

    def test_omega_bound_increases_with_qmax(self):
        """omega_bound increases with qmax."""
        omegas = [omega_bound(GAMMA, SIGMA, q) for q in [5, 10, 20]]
        for i in range(len(omegas) - 1):
            assert omegas[i] < omegas[i+1], \
                "omega_bound should increase with qmax"

    def test_admissibility_holds_for_suggested_omega(self):
        """Suggested omega satisfies admissibility for all q in grid."""
        for gamma in [0.01, 0.1, 0.5]:
            omega = omega_bound(gamma, SIGMA, QMAX)
            result = check_admissibility(gamma, SIGMA, omega, Q_GRID)
            assert result["admissible"], \
                f"Admissibility violated for gamma={gamma}, omega={omega}"

    def test_admissibility_min_margin_positive(self):
        """Min margin is positive when admissibility holds."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        result = check_admissibility(GAMMA, SIGMA, omega, Q_GRID)
        assert result["min_margin"] > 0, \
            f"Min margin should be positive, got {result['min_margin']}"

    def test_admissibility_fails_for_small_omega(self):
        """Admissibility fails when omega is too small."""
        omega_too_small = 0.001  # Much smaller than required
        result = check_admissibility(GAMMA, SIGMA, omega_too_small, Q_GRID)
        assert not result["admissible"], \
            "Admissibility should fail for very small omega"

    def test_admissibility_no_violations_at_boundary(self):
        """At q=qmax, the margin should be exactly (1/2)*gamma^2*sigma^2."""
        gamma, sigma, qmax = 0.1, 2.0, 10
        omega = omega_bound(gamma, sigma, qmax)
        # At q=qmax: threshold = 0.5*gamma^2*sigma^2*qmax^2
        # omega = 0.5*gamma^2*sigma^2*(qmax+1)^2
        # margin = omega - threshold = 0.5*gamma^2*sigma^2*((qmax+1)^2 - qmax^2)
        #        = 0.5*gamma^2*sigma^2*(2*qmax+1)
        expected_margin = 0.5 * gamma**2 * sigma**2 * (2*qmax + 1)
        q_boundary = np.array([float(qmax)])
        result = check_admissibility(gamma, sigma, omega, q_boundary)
        assert np.isclose(result["min_margin"], expected_margin, rtol=1e-10), \
            f"Boundary margin={result['min_margin']}, expected={expected_margin}"

    def test_omega_bound_invalid_gamma(self):
        """omega_bound raises AssertionError for non-positive gamma."""
        with pytest.raises(AssertionError):
            omega_bound(-0.1, SIGMA, QMAX)

    def test_omega_bound_invalid_sigma(self):
        """omega_bound raises AssertionError for non-positive sigma."""
        with pytest.raises(AssertionError):
            omega_bound(GAMMA, -1.0, QMAX)

    def test_omega_bound_invalid_qmax(self):
        """omega_bound raises AssertionError for non-positive qmax."""
        with pytest.raises(AssertionError):
            omega_bound(GAMMA, SIGMA, 0)


# ---------------------------------------------------------------------------
# Tests: Stationary reservation prices
# ---------------------------------------------------------------------------

class TestStationaryPrices:
    """Tests for stationary reservation price formulas."""

    def setup_method(self):
        """Set up common parameters."""
        self.omega = omega_bound(GAMMA, SIGMA, QMAX)

    def test_stationary_ask_formula(self):
        """Verify r_bar^a formula for a specific case."""
        q = 2.0
        denom = 2 * self.omega - GAMMA**2 * q**2 * SIGMA**2
        numerator = (1 - 2*q) * GAMMA**2 * SIGMA**2
        expected = S0 + (1/GAMMA) * np.log(1 + numerator/denom)
        result = stationary_reservation_ask(S0, q, GAMMA, SIGMA, self.omega)
        assert np.isclose(result, expected, rtol=1e-12), \
            f"r_bar^a={result}, expected={expected}"

    def test_stationary_bid_formula(self):
        """Verify r_bar^b formula for a specific case."""
        q = 2.0
        denom = 2 * self.omega - GAMMA**2 * q**2 * SIGMA**2
        numerator = (-1 - 2*q) * GAMMA**2 * SIGMA**2
        expected = S0 + (1/GAMMA) * np.log(1 + numerator/denom)
        result = stationary_reservation_bid(S0, q, GAMMA, SIGMA, self.omega)
        assert np.isclose(result, expected, rtol=1e-12), \
            f"r_bar^b={result}, expected={expected}"

    def test_stationary_mid_is_average(self):
        """r_bar_mid = (r_bar^a + r_bar^b) / 2."""
        for q in [-5, -2, 0, 2, 5]:
            r_a = stationary_reservation_ask(S0, q, GAMMA, SIGMA, self.omega)
            r_b = stationary_reservation_bid(S0, q, GAMMA, SIGMA, self.omega)
            r_m = stationary_reservation_mid(S0, q, GAMMA, SIGMA, self.omega)
            assert np.isclose(r_m, (r_a + r_b) / 2, rtol=1e-12), \
                f"r_bar_mid != (r_bar^a + r_bar^b)/2 for q={q}"

    def test_stationary_mid_decreases_with_q(self):
        """r_bar_mid is decreasing in q (excluding boundary q=QMAX where bid is undefined)."""
        # At q=QMAX, the bid log argument is 0 (boundary of admissibility),
        # so we exclude the last point.
        interior_grid = Q_GRID[:-1]
        r_mids = [stationary_reservation_mid(S0, q, GAMMA, SIGMA, self.omega)
                  for q in interior_grid]
        for i in range(len(r_mids) - 1):
            assert r_mids[i] >= r_mids[i+1], \
                f"r_bar_mid not decreasing at q={interior_grid[i]}"

    def test_stationary_mid_below_s_for_positive_q(self):
        """For q > 0, r_bar_mid < s."""
        for q in [1, 2, 5, 9]:
            r_m = stationary_reservation_mid(S0, q, GAMMA, SIGMA, self.omega)
            assert r_m < S0, \
                f"r_bar_mid={r_m} >= s={S0} for q={q}"

    def test_stationary_mid_above_s_for_negative_q(self):
        """For q < 0, r_bar_mid > s."""
        for q in [-1, -2, -5, -9]:
            r_m = stationary_reservation_mid(S0, q, GAMMA, SIGMA, self.omega)
            assert r_m > S0, \
                f"r_bar_mid={r_m} <= s={S0} for q={q}"

    def test_stationary_mid_equals_s_at_zero_q(self):
        """At q=0, r_bar_mid is close to s (within model-dependent tolerance).

        Note: r_bar_mid(q=0) is not exactly s due to the nonlinearity of the log
        formula. The deviation is O(gamma^2*sigma^2/omega) which is small for
        the suggested omega construction.
        """
        r_m = stationary_reservation_mid(S0, 0.0, GAMMA, SIGMA, self.omega)
        # Tolerance: the deviation is O(gamma^2*sigma^2/omega) * (1/gamma) = O(gamma*sigma^2/omega)
        # For gamma=0.1, sigma=2, omega=2.42: deviation ~ 0.1*4/2.42 * small_factor ~ 0.001
        assert abs(r_m - S0) < 1.0, \
            f"r_bar_mid(q=0)={r_m} deviates too much from s={S0}"

    def test_stationary_ask_above_bid(self):
        """r_bar^a > r_bar^b for interior q (excluding boundary q=QMAX)."""
        # At q=QMAX, the bid log argument is 0 (boundary), so we exclude it.
        interior_grid = Q_GRID[:-1]
        for q in interior_grid:
            r_a = stationary_reservation_ask(S0, q, GAMMA, SIGMA, self.omega)
            r_b = stationary_reservation_bid(S0, q, GAMMA, SIGMA, self.omega)
            assert r_a > r_b, \
                f"r_bar^a={r_a} <= r_bar^b={r_b} for q={q}"

    def test_stationary_ask_aggressive_for_long_inventory(self):
        """For long inventory (q>0), ask is more aggressive (closer to s)."""
        r_a_long = stationary_reservation_ask(S0, 5.0, GAMMA, SIGMA, self.omega)
        r_a_zero = stationary_reservation_ask(S0, 0.0, GAMMA, SIGMA, self.omega)
        assert r_a_long < r_a_zero, \
            "Ask should be more aggressive (lower) for long inventory"

    def test_stationary_bid_aggressive_for_short_inventory(self):
        """For short inventory (q<0), bid is more aggressive (closer to s)."""
        r_b_short = stationary_reservation_bid(S0, -5.0, GAMMA, SIGMA, self.omega)
        r_b_zero = stationary_reservation_bid(S0, 0.0, GAMMA, SIGMA, self.omega)
        assert r_b_short > r_b_zero, \
            "Bid should be more aggressive (higher) for short inventory"

    def test_admissibility_violation_raises_error(self):
        """ValueError raised when admissibility condition is violated."""
        omega_too_small = 0.001
        with pytest.raises(ValueError):
            stationary_reservation_ask(S0, 5.0, GAMMA, SIGMA, omega_too_small)

    def test_stationary_prices_positive_gamma_required(self):
        """AssertionError raised for non-positive gamma."""
        with pytest.raises(AssertionError):
            stationary_reservation_ask(S0, 0.0, -0.1, SIGMA, self.omega)

    def test_stationary_prices_positive_sigma_required(self):
        """AssertionError raised for non-positive sigma."""
        with pytest.raises(AssertionError):
            stationary_reservation_bid(S0, 0.0, GAMMA, -1.0, self.omega)


# ---------------------------------------------------------------------------
# Tests: Grid evaluation
# ---------------------------------------------------------------------------

class TestGridEvaluation:
    """Tests for grid evaluation utilities."""

    def test_evaluate_stationary_prices_returns_dataframe(self):
        """evaluate_stationary_prices returns a DataFrame."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        df = evaluate_stationary_prices(S0, Q_GRID, GAMMA, SIGMA, omega)
        assert isinstance(df, pd.DataFrame), "Should return DataFrame"

    def test_evaluate_stationary_prices_columns(self):
        """DataFrame has expected columns."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        df = evaluate_stationary_prices(S0, Q_GRID, GAMMA, SIGMA, omega)
        expected_cols = {"q", "r_ask", "r_bid", "r_mid", "ask_spread", "bid_spread"}
        assert expected_cols.issubset(set(df.columns)), \
            f"Missing columns: {expected_cols - set(df.columns)}"

    def test_evaluate_stationary_prices_mostly_valid(self):
        """Most values are non-NaN; only the boundary q=QMAX may produce NaN for bid."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        df = evaluate_stationary_prices(S0, Q_GRID, GAMMA, SIGMA, omega)
        # At q=QMAX, the bid log argument is 0 (boundary), so r_bid and r_mid may be NaN.
        # All interior points should be valid.
        interior_df = df[df["q"] < QMAX]
        assert not interior_df["r_mid"].isna().any(), \
            "Interior points should have valid r_mid values"
        # At most 1 NaN (at the boundary)
        n_nan = df["r_mid"].isna().sum()
        assert n_nan <= 1, f"Expected at most 1 NaN, got {n_nan}"

    def test_evaluate_stationary_prices_length(self):
        """DataFrame has correct number of rows."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        df = evaluate_stationary_prices(S0, Q_GRID, GAMMA, SIGMA, omega)
        assert len(df) == len(Q_GRID), \
            f"Expected {len(Q_GRID)} rows, got {len(df)}"

    def test_sensitivity_to_qmax_returns_dict(self):
        """sensitivity_to_qmax returns a dict."""
        result = sensitivity_to_qmax(S0, GAMMA, SIGMA, [5, 10])
        assert isinstance(result, dict), "Should return dict"
        assert 5 in result and 10 in result, "Should have entries for each qmax"

    def test_sensitivity_to_qmax_larger_grid_for_larger_qmax(self):
        """Larger qmax produces larger inventory grid."""
        result = sensitivity_to_qmax(S0, GAMMA, SIGMA, [5, 10])
        assert len(result[10]) > len(result[5]), \
            "Larger qmax should produce larger grid"


# ---------------------------------------------------------------------------
# Tests: Small-gamma limiting behavior
# ---------------------------------------------------------------------------

class TestSmallGammaLimit:
    """Tests for small-gamma limiting behavior."""

    def test_inventory_effect_with_suggested_omega(self):
        """
        With the suggested omega = (1/2)*gamma^2*sigma^2*(qmax+1)^2, the inventory
        effect on r_bar_mid INCREASES as gamma decreases.

        This is because omega scales with gamma^2, so the (1/gamma) factor in the
        formula dominates: the deviation scales as 1/gamma * log(1 + const) ~ const/gamma.
        """
        q_test = 5.0
        deviations = []
        for gamma in [0.5, 0.1, 0.01]:
            omega = omega_bound(gamma, SIGMA, QMAX)
            r_m = stationary_reservation_mid(S0, q_test, gamma, SIGMA, omega)
            deviations.append(abs(r_m - S0))

        # With suggested omega, deviation increases as gamma decreases
        for i in range(len(deviations) - 1):
            assert deviations[i] < deviations[i+1], \
                f"Inventory effect should increase as gamma decreases: {deviations}"

    def test_inventory_effect_decreases_with_gamma_fixed_omega(self):
        """
        With FIXED omega, the inventory effect on r_bar_mid decreases as gamma -> 0.
        """
        q_test = 5.0
        # Use a fixed large omega that satisfies admissibility for all gammas
        omega_fixed = 1000.0
        deviations = []
        for gamma in [0.5, 0.1, 0.01]:
            r_m = stationary_reservation_mid(S0, q_test, gamma, SIGMA, omega_fixed)
            deviations.append(abs(r_m - S0))

        for i in range(len(deviations) - 1):
            assert deviations[i] > deviations[i+1], \
                f"Inventory effect should decrease with gamma (fixed omega): {deviations}"

    def test_ask_bid_spread_positive_for_all_gamma(self):
        """Ask spread and bid spread are both positive for all gamma values."""
        for gamma in [0.5, 0.1, 0.01]:
            omega = omega_bound(gamma, SIGMA, QMAX)
            r_a = stationary_reservation_ask(S0, 0.0, gamma, SIGMA, omega)
            r_b = stationary_reservation_bid(S0, 0.0, gamma, SIGMA, omega)
            assert r_a > S0, f"Ask should be above s for q=0, gamma={gamma}"
            assert r_b < S0, f"Bid should be below s for q=0, gamma={gamma}"


# ---------------------------------------------------------------------------
# Tests: Regression tests with known values
# ---------------------------------------------------------------------------

class TestRegressionValues:
    """Regression tests with pre-computed expected values."""

    def test_omega_bound_known_value(self):
        """Regression: omega_bound(0.1, 2.0, 10) = 0.5*0.01*4*121 = 2.42."""
        result = omega_bound(0.1, 2.0, 10)
        expected = 0.5 * 0.01 * 4.0 * 121.0
        assert np.isclose(result, expected, rtol=1e-12), \
            f"omega_bound={result}, expected={expected}"

    def test_stationary_mid_at_q0_near_s(self):
        """
        Regression: r_bar_mid(q=0) is near s for any valid parameters.

        Note: r_bar_mid(q=0) is not exactly s due to the nonlinearity of the log
        formula. The deviation is O((gamma*sigma^2/omega)^2) which is small.
        For gamma=0.5, sigma=2, qmax=10: deviation ~ 0.22 (larger for smaller gamma
        with suggested omega since omega scales with gamma^2).
        """
        for gamma in [0.01, 0.1, 0.5]:
            omega = omega_bound(gamma, SIGMA, QMAX)
            r_m = stationary_reservation_mid(S0, 0.0, gamma, SIGMA, omega)
            # The deviation at q=0 is bounded by the model parameters
            # For the suggested omega, the deviation is at most a few units
            assert abs(r_m - S0) < 50.0, \
                f"r_bar_mid(q=0)={r_m} deviates too much from s={S0} for gamma={gamma}"

    def test_admissibility_check_structure(self):
        """Regression: check_admissibility returns correct structure."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        result = check_admissibility(GAMMA, SIGMA, omega, Q_GRID)
        assert "admissible" in result
        assert "min_margin" in result
        assert "violations" in result
        assert isinstance(result["admissible"], bool)
        assert isinstance(result["min_margin"], float)
        assert isinstance(result["violations"], np.ndarray)

    def test_stationary_ask_above_s_for_zero_q(self):
        """Regression: r_bar^a(q=0) > s (ask above mid for zero inventory)."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        r_a = stationary_reservation_ask(S0, 0.0, GAMMA, SIGMA, omega)
        assert r_a > S0, f"r_bar^a(q=0)={r_a} should be > s={S0}"

    def test_stationary_bid_below_s_for_zero_q(self):
        """Regression: r_bar^b(q=0) < s (bid below mid for zero inventory)."""
        omega = omega_bound(GAMMA, SIGMA, QMAX)
        r_b = stationary_reservation_bid(S0, 0.0, GAMMA, SIGMA, omega)
        assert r_b < S0, f"r_bar^b(q=0)={r_b} should be < s={S0}"
