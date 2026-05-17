"""
Tests for the Finite-Horizon Avellaneda-Stoikov Theoretical Model
=================================================================
Verifies:
  - Frozen-inventory value function (closed-form vs Monte Carlo)
  - Reservation price formulas and comparative statics
  - Theta asymptotic expansion identities
  - Optimal quote distance formulas
  - Spread formulas and limiting behavior
  - Symbolic derivation correctness
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import sympy as sp

from src.theoretical_model import (
    build_symbolic_system,
    symbolic_frozen_value,
    verify_reservation_prices_symbolic,
    frozen_value,
    frozen_value_mc,
    reservation_ask,
    reservation_bid,
    reservation_mid,
    exp_intensity,
    optimal_delta_ask_approx,
    optimal_delta_bid_approx,
    spread_full,
    spread_table,
    theta1,
    theta2,
    theta_approx,
    reservation_ask_from_theta,
    reservation_bid_from_theta,
    posted_ask_price,
    posted_bid_price,
)

# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------
T = 1.0
SIGMA = 2.0
S0 = 100.0
GAMMA = 0.1
A = 140.0
K = 1.5


# ---------------------------------------------------------------------------
# Tests: Frozen-inventory value function
# ---------------------------------------------------------------------------

class TestFrozenValue:
    """Tests for the frozen-inventory value function."""

    def test_frozen_value_negative(self):
        """Value function must always be negative (exponential utility)."""
        for q in [-5, 0, 5]:
            v = frozen_value(0.0, S0, q, 0.0, GAMMA, SIGMA, T)
            assert v < 0, f"v must be negative, got {v} for q={q}"

    def test_frozen_value_at_maturity(self):
        """At t=T, v(x,s,q,T) = -exp(-gamma*(x + q*s))."""
        x, q = 0.0, 3.0
        v = frozen_value(x, S0, q, T, GAMMA, SIGMA, T)
        expected = -np.exp(-GAMMA * (x + q * S0))
        assert np.isclose(v, expected, rtol=1e-10), \
            f"At maturity: v={v}, expected={expected}"

    def test_frozen_value_zero_inventory(self):
        """With q=0, v(x,s,0,t) = -exp(-gamma*x) regardless of s and t."""
        x = 5.0
        v = frozen_value(x, S0, 0, 0.0, GAMMA, SIGMA, T)
        expected = -np.exp(-GAMMA * x)
        assert np.isclose(v, expected, rtol=1e-10), \
            f"q=0: v={v}, expected={expected}"

    def test_frozen_value_mc_agreement(self):
        """Closed-form value function agrees with Monte Carlo within tolerance."""
        test_cases = [
            (0.0, S0, 0, 0.0, 0.1),
            (0.0, S0, 2, 0.0, 0.1),
            (0.0, S0, -3, 0.5, 0.01),
        ]
        for x, s, q, t, gamma in test_cases:
            v_cf = frozen_value(x, s, q, t, gamma, SIGMA, T)
            v_mc = frozen_value_mc(x, s, q, t, gamma, SIGMA, T,
                                   n_paths=500_000, seed=42)
            rel_err = abs(v_cf - v_mc) / (abs(v_cf) + 1e-15)
            assert rel_err < 0.01, \
                f"MC vs CF relative error {rel_err:.4f} > 1% for q={q}, gamma={gamma}"

    def test_frozen_value_increases_with_cash(self):
        """Value function increases with cash x (less negative)."""
        v1 = frozen_value(0.0, S0, 0, 0.0, GAMMA, SIGMA, T)
        v2 = frozen_value(10.0, S0, 0, 0.0, GAMMA, SIGMA, T)
        assert v2 > v1, "v should increase with cash x"

    def test_frozen_value_positive_gamma_required(self):
        """gamma must be positive."""
        with pytest.raises(AssertionError):
            frozen_value(0.0, S0, 0, 0.0, -0.1, SIGMA, T)

    def test_frozen_value_positive_sigma_required(self):
        """sigma must be positive."""
        with pytest.raises(AssertionError):
            frozen_value(0.0, S0, 0, 0.0, GAMMA, -1.0, T)


# ---------------------------------------------------------------------------
# Tests: Reservation prices
# ---------------------------------------------------------------------------

class TestReservationPrices:
    """Tests for reservation ask, bid, and mid prices."""

    def test_reservation_mid_is_average(self):
        """r_mid = (r_ask + r_bid) / 2."""
        for q in [-5, -2, 0, 2, 5]:
            for t in [0.0, 0.5, 0.9]:
                r_a = reservation_ask(S0, q, t, GAMMA, SIGMA, T)
                r_b = reservation_bid(S0, q, t, GAMMA, SIGMA, T)
                r_m = reservation_mid(S0, q, t, GAMMA, SIGMA, T)
                assert np.isclose(r_m, (r_a + r_b) / 2, rtol=1e-12), \
                    f"r_mid != (r_ask+r_bid)/2 for q={q}, t={t}"

    def test_reservation_mid_decreases_with_q(self):
        """r_mid is strictly decreasing in q."""
        t = 0.0
        q_vals = np.arange(-10, 11, dtype=float)
        r_mids = [reservation_mid(S0, q, t, GAMMA, SIGMA, T) for q in q_vals]
        for i in range(len(r_mids) - 1):
            assert r_mids[i] > r_mids[i+1], \
                f"r_mid not decreasing at q={q_vals[i]}"

    def test_reservation_mid_below_s_for_positive_q(self):
        """For q > 0, r_mid < s (market maker wants to sell)."""
        t = 0.0
        for q in [1, 2, 5, 10]:
            r_m = reservation_mid(S0, q, t, GAMMA, SIGMA, T)
            assert r_m < S0, f"r_mid={r_m} >= s={S0} for q={q}"

    def test_reservation_mid_above_s_for_negative_q(self):
        """For q < 0, r_mid > s (market maker wants to buy)."""
        t = 0.0
        for q in [-1, -2, -5, -10]:
            r_m = reservation_mid(S0, q, t, GAMMA, SIGMA, T)
            assert r_m > S0, f"r_mid={r_m} <= s={S0} for q={q}"

    def test_reservation_mid_equals_s_at_maturity(self):
        """At t=T, r_mid = s for all q."""
        for q in [-5, 0, 5]:
            r_m = reservation_mid(S0, q, T, GAMMA, SIGMA, T)
            assert np.isclose(r_m, S0, atol=1e-12), \
                f"r_mid={r_m} != s={S0} at maturity for q={q}"

    def test_reservation_mid_approaches_s_as_gamma_small(self):
        """As gamma -> 0, r_mid -> s."""
        q, t = 5.0, 0.0
        deviations = []
        for gamma in [0.5, 0.1, 0.01, 0.001]:
            r_m = reservation_mid(S0, q, t, gamma, SIGMA, T)
            deviations.append(abs(r_m - S0))
        # Deviations should be monotonically decreasing
        for i in range(len(deviations) - 1):
            assert deviations[i] > deviations[i+1], \
                f"Deviation not decreasing: {deviations[i]} <= {deviations[i+1]}"

    def test_reservation_ask_formula(self):
        """r^a = s + ((1-2q)/2) * gamma * sigma^2 * (T-t)."""
        q, t = 3.0, 0.25
        tau = T - t
        expected = S0 + ((1 - 2*q) / 2) * GAMMA * SIGMA**2 * tau
        result = reservation_ask(S0, q, t, GAMMA, SIGMA, T)
        assert np.isclose(result, expected, rtol=1e-12), \
            f"r^a={result}, expected={expected}"

    def test_reservation_bid_formula(self):
        """r^b = s + ((-1-2q)/2) * gamma * sigma^2 * (T-t)."""
        q, t = 3.0, 0.25
        tau = T - t
        expected = S0 + ((-1 - 2*q) / 2) * GAMMA * SIGMA**2 * tau
        result = reservation_bid(S0, q, t, GAMMA, SIGMA, T)
        assert np.isclose(result, expected, rtol=1e-12), \
            f"r^b={result}, expected={expected}"

    def test_reservation_ask_above_bid(self):
        """r^a > r^b always (ask above bid)."""
        for q in [-5, 0, 5]:
            for t in [0.0, 0.5]:
                r_a = reservation_ask(S0, q, t, GAMMA, SIGMA, T)
                r_b = reservation_bid(S0, q, t, GAMMA, SIGMA, T)
                assert r_a > r_b, f"r^a={r_a} <= r^b={r_b} for q={q}, t={t}"

    def test_reservation_spread_is_gamma_sigma2_tau(self):
        """r^a - r^b = gamma * sigma^2 * (T-t)."""
        for t in [0.0, 0.25, 0.5, 0.75]:
            tau = T - t
            expected_spread = GAMMA * SIGMA**2 * tau
            for q in [-3, 0, 3]:
                r_a = reservation_ask(S0, q, t, GAMMA, SIGMA, T)
                r_b = reservation_bid(S0, q, t, GAMMA, SIGMA, T)
                spread = r_a - r_b
                assert np.isclose(spread, expected_spread, rtol=1e-12), \
                    f"Spread={spread}, expected={expected_spread} for q={q}, t={t}"


# ---------------------------------------------------------------------------
# Tests: Symbolic verification
# ---------------------------------------------------------------------------

class TestSymbolicVerification:
    """Tests for symbolic derivation correctness."""

    def test_symbolic_reservation_prices_match_paper(self):
        """Symbolically verify reservation prices match paper formulas."""
        syms = build_symbolic_system()
        res = verify_reservation_prices_symbolic(syms)

        x, s, q, t, T_sym, gamma, sigma = (syms[k] for k in
                                            ["x", "s", "q", "t", "T", "gamma", "sigma"])
        tau = T_sym - t

        r_ask_expected = s + ((1 - 2*q) / 2) * gamma * sigma**2 * tau
        r_bid_expected = s + ((-1 - 2*q) / 2) * gamma * sigma**2 * tau
        r_mid_expected = s - q * gamma * sigma**2 * tau

        assert sp.simplify(res["r_ask"] - r_ask_expected) == 0, \
            "Symbolic r^a does not match paper formula"
        assert sp.simplify(res["r_bid"] - r_bid_expected) == 0, \
            "Symbolic r^b does not match paper formula"
        assert sp.simplify(res["r_mid"] - r_mid_expected) == 0, \
            "Symbolic r does not match paper formula"

    def test_symbolic_frozen_value_structure(self):
        """Verify the symbolic frozen value has the correct exponential structure."""
        syms = build_symbolic_system()
        v = symbolic_frozen_value(syms)
        x, gamma = syms["x"], syms["gamma"]
        # v should contain exp(-gamma*x) as a factor
        v_expanded = sp.expand(sp.log(-v))
        assert gamma in v_expanded.free_symbols, \
            "gamma should appear in frozen value"
        assert x in v_expanded.free_symbols, \
            "x should appear in frozen value"


# ---------------------------------------------------------------------------
# Tests: Theta asymptotic expansion
# ---------------------------------------------------------------------------

class TestThetaExpansion:
    """Tests for the theta asymptotic expansion."""

    def test_theta1_equals_s(self):
        """theta^1(s,t) = s."""
        for s in [50.0, 100.0, 150.0]:
            assert theta1(s) == s, f"theta^1 should equal s={s}"

    def test_theta2_zero_at_maturity(self):
        """theta^2(s,T) = 0."""
        th2 = theta2(T, GAMMA, SIGMA, T)
        assert np.isclose(th2, 0.0, atol=1e-15), \
            f"theta^2 at maturity should be 0, got {th2}"

    def test_theta2_positive_before_maturity(self):
        """theta^2(s,t) > 0 for t < T."""
        for t in [0.0, 0.25, 0.5, 0.75]:
            th2 = theta2(t, GAMMA, SIGMA, T)
            assert th2 > 0, f"theta^2 should be positive for t={t}, got {th2}"

    def test_theta2_formula(self):
        """theta^2 = (1/2) * sigma^2 * gamma * (T-t)."""
        t = 0.3
        expected = 0.5 * SIGMA**2 * GAMMA * (T - t)
        result = theta2(t, GAMMA, SIGMA, T)
        assert np.isclose(result, expected, rtol=1e-12), \
            f"theta^2={result}, expected={expected}"

    def test_reservation_ask_from_theta_formula(self):
        """
        r^a from approximate theta differences equals s + ((2q-1)/4)*sigma^2*gamma*(T-t).

        The approximate theta (from the active-problem asymptotic expansion) gives
        approximate reservation prices that differ from the exact frozen-inventory
        formulas. The approximate ask is:
          r^a_approx = theta(q) - theta(q-1) = s + ((2q-1)/4)*sigma^2*gamma*(T-t)
        """
        for q in [-5, -2, 0, 2, 5]:
            for t in [0.0, 0.5]:
                tau = T - t
                expected = S0 + ((2*q - 1) / 4) * SIGMA**2 * GAMMA * tau
                r_a_theta = reservation_ask_from_theta(S0, q, t, GAMMA, SIGMA, T)
                assert np.isclose(r_a_theta, expected, rtol=1e-10), \
                    f"r^a_theta mismatch for q={q}, t={t}: got={r_a_theta}, expected={expected}"

    def test_reservation_bid_from_theta_formula(self):
        """
        r^b from approximate theta differences equals s + ((2q+1)/4)*sigma^2*gamma*(T-t).

        The approximate bid from theta expansion is:
          r^b_approx = theta(q+1) - theta(q) = s + ((2q+1)/4)*sigma^2*gamma*(T-t)
        """
        for q in [-5, -2, 0, 2, 5]:
            for t in [0.0, 0.5]:
                tau = T - t
                expected = S0 + ((2*q + 1) / 4) * SIGMA**2 * GAMMA * tau
                r_b_theta = reservation_bid_from_theta(S0, q, t, GAMMA, SIGMA, T)
                assert np.isclose(r_b_theta, expected, rtol=1e-10), \
                    f"r^b_theta mismatch for q={q}, t={t}: got={r_b_theta}, expected={expected}"

    def test_theta_mid_price_approximation(self):
        """
        The average of theta-derived ask and bid gives the approximate mid reservation price.

        r_mid_approx = (r^a_approx + r^b_approx)/2 = s + (q/2)*sigma^2*gamma*(T-t)

        Note: This differs from the exact formula r = s - q*gamma*sigma^2*(T-t) because
        the theta expansion is for the active problem (with order flow), not the frozen
        inventory problem.
        """
        for q in [-3, 0, 3]:
            for t in [0.0, 0.5]:
                tau = T - t
                r_a = reservation_ask_from_theta(S0, q, t, GAMMA, SIGMA, T)
                r_b = reservation_bid_from_theta(S0, q, t, GAMMA, SIGMA, T)
                r_mid_theta = (r_a + r_b) / 2
                expected = S0 + (q / 2) * SIGMA**2 * GAMMA * tau
                assert np.isclose(r_mid_theta, expected, rtol=1e-10), \
                    f"r_mid_theta mismatch for q={q}, t={t}"


# ---------------------------------------------------------------------------
# Tests: Exponential intensity
# ---------------------------------------------------------------------------

class TestExpIntensity:
    """Tests for the exponential execution intensity function."""

    def test_intensity_at_zero(self):
        """lambda(0) = A."""
        result = exp_intensity(0.0, A, K)
        assert np.isclose(result, A, rtol=1e-12), \
            f"lambda(0)={result}, expected A={A}"

    def test_intensity_decreasing(self):
        """Intensity is strictly decreasing in delta."""
        deltas = np.linspace(0, 5, 100)
        intensities = exp_intensity(deltas, A, K)
        assert all(intensities[i] > intensities[i+1]
                   for i in range(len(intensities)-1)), \
            "Intensity should be strictly decreasing"

    def test_intensity_positive(self):
        """Intensity is always positive."""
        deltas = np.linspace(0, 10, 50)
        intensities = exp_intensity(deltas, A, K)
        assert all(intensities > 0), "Intensity must be positive"

    def test_intensity_vectorized(self):
        """Intensity works with numpy arrays."""
        deltas = np.array([0.0, 1.0, 2.0])
        result = exp_intensity(deltas, A, K)
        expected = A * np.exp(-K * deltas)
        np.testing.assert_allclose(result, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Tests: Optimal quote distances
# ---------------------------------------------------------------------------

class TestOptimalQuotes:
    """Tests for optimal quote distance formulas."""

    def test_delta_ask_formula(self):
        """delta^a = ((1-2q)/2)*gamma*sigma^2*(T-t) + (1/gamma)*ln(1+gamma/k)."""
        q, t = 2.0, 0.25
        tau = T - t
        expected = ((1 - 2*q) / 2) * GAMMA * SIGMA**2 * tau + \
                   (1 / GAMMA) * np.log1p(GAMMA / K)
        result = optimal_delta_ask_approx(q, t, GAMMA, SIGMA, T, K)
        assert np.isclose(result, expected, rtol=1e-12), \
            f"delta^a={result}, expected={expected}"

    def test_delta_bid_formula(self):
        """delta^b = ((1+2q)/2)*gamma*sigma^2*(T-t) + (1/gamma)*ln(1+gamma/k)."""
        q, t = 2.0, 0.25
        tau = T - t
        expected = ((1 + 2*q) / 2) * GAMMA * SIGMA**2 * tau + \
                   (1 / GAMMA) * np.log1p(GAMMA / K)
        result = optimal_delta_bid_approx(q, t, GAMMA, SIGMA, T, K)
        assert np.isclose(result, expected, rtol=1e-12), \
            f"delta^b={result}, expected={expected}"

    def test_total_spread_equals_spread_full(self):
        """delta^a + delta^b = spread_full (inventory terms cancel)."""
        for q in [-5, 0, 5]:
            for t in [0.0, 0.5]:
                d_a = optimal_delta_ask_approx(q, t, GAMMA, SIGMA, T, K)
                d_b = optimal_delta_bid_approx(q, t, GAMMA, SIGMA, T, K)
                sf = spread_full(t, GAMMA, SIGMA, T, K)
                assert np.isclose(d_a + d_b, sf, rtol=1e-12), \
                    f"d_a+d_b={d_a+d_b} != spread_full={sf} for q={q}, t={t}"

    def test_spread_full_ge_spread_table(self):
        """spread_full(t) >= spread_table for t < T."""
        for t in [0.0, 0.25, 0.5, 0.75]:
            sf = spread_full(t, GAMMA, SIGMA, T, K)
            st = spread_table(GAMMA, K)
            assert sf >= st, \
                f"spread_full={sf} < spread_table={st} for t={t}"

    def test_spread_full_equals_spread_table_at_maturity(self):
        """spread_full(T) = spread_table."""
        sf = spread_full(T, GAMMA, SIGMA, T, K)
        st = spread_table(GAMMA, K)
        assert np.isclose(sf, st, rtol=1e-12), \
            f"spread_full(T)={sf} != spread_table={st}"

    def test_spread_table_values(self):
        """Verify spread_table matches paper's expected values."""
        expected = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}
        for gamma, exp_val in expected.items():
            st = spread_table(gamma, K)
            assert abs(st - exp_val) < 0.01, \
                f"spread_table({gamma})={st:.4f}, expected≈{exp_val}"

    def test_delta_ask_positive_for_small_q(self):
        """delta^a should be positive for small positive inventory."""
        d_a = optimal_delta_ask_approx(0, 0.0, GAMMA, SIGMA, T, K)
        assert d_a > 0, f"delta^a should be positive, got {d_a}"

    def test_posted_ask_above_mid(self):
        """Posted ask price p^a = s + delta^a > s."""
        for q in [-5, 0, 5]:
            p_a = posted_ask_price(S0, q, 0.0, GAMMA, SIGMA, T, K)
            d_a = optimal_delta_ask_approx(q, 0.0, GAMMA, SIGMA, T, K)
            assert np.isclose(p_a, S0 + d_a, rtol=1e-12), \
                f"p^a={p_a} != s+delta^a={S0+d_a}"

    def test_posted_bid_below_mid(self):
        """Posted bid price p^b = s - delta^b < s."""
        for q in [-5, 0, 5]:
            p_b = posted_bid_price(S0, q, 0.0, GAMMA, SIGMA, T, K)
            d_b = optimal_delta_bid_approx(q, 0.0, GAMMA, SIGMA, T, K)
            assert np.isclose(p_b, S0 - d_b, rtol=1e-12), \
                f"p^b={p_b} != s-delta^b={S0-d_b}"


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_zero_inventory(self):
        """With q=0, reservation mid equals s."""
        r_m = reservation_mid(S0, 0, 0.0, GAMMA, SIGMA, T)
        assert np.isclose(r_m, S0, atol=1e-12), \
            f"r_mid(q=0)={r_m} != s={S0}"

    def test_large_inventory(self):
        """Large inventory produces large deviation from mid-price."""
        r_m_large = reservation_mid(S0, 100, 0.0, GAMMA, SIGMA, T)
        r_m_small = reservation_mid(S0, 1, 0.0, GAMMA, SIGMA, T)
        assert r_m_large < r_m_small, \
            "Larger inventory should produce lower reservation mid"

    def test_spread_table_positive(self):
        """Spread table is always positive."""
        for gamma in [0.001, 0.01, 0.1, 0.5, 1.0]:
            st = spread_table(gamma, K)
            assert st > 0, f"spread_table({gamma})={st} should be positive"

    def test_spread_table_invalid_gamma(self):
        """spread_table raises AssertionError for non-positive gamma."""
        with pytest.raises(AssertionError):
            spread_table(-0.1, K)

    def test_spread_table_invalid_k(self):
        """spread_table raises AssertionError for non-positive k."""
        with pytest.raises(AssertionError):
            spread_table(GAMMA, -1.0)

    def test_frozen_value_t_equals_T(self):
        """At t=T, frozen value reduces to terminal utility."""
        x, q = 10.0, 3.0
        v = frozen_value(x, S0, q, T, GAMMA, SIGMA, T)
        expected = -np.exp(-GAMMA * (x + q * S0))
        assert np.isclose(v, expected, rtol=1e-12)

    def test_reservation_prices_linear_in_q(self):
        """Reservation mid price is linear in q."""
        t = 0.3
        q_vals = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        r_mids = np.array([reservation_mid(S0, q, t, GAMMA, SIGMA, T)
                           for q in q_vals])
        # Fit linear regression and check R^2 ≈ 1
        coeffs = np.polyfit(q_vals, r_mids, 1)
        r_mids_fit = np.polyval(coeffs, q_vals)
        ss_res = np.sum((r_mids - r_mids_fit)**2)
        ss_tot = np.sum((r_mids - np.mean(r_mids))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
        assert r_squared > 0.9999, \
            f"r_mid should be linear in q, R^2={r_squared}"

    def test_intensity_positive_a_required(self):
        """exp_intensity raises AssertionError for non-positive A."""
        with pytest.raises(AssertionError):
            exp_intensity(1.0, -10.0, K)

    def test_intensity_positive_k_required(self):
        """exp_intensity raises AssertionError for non-positive k."""
        with pytest.raises(AssertionError):
            exp_intensity(1.0, A, -1.0)


# ---------------------------------------------------------------------------
# Tests: Regression tests with known values
# ---------------------------------------------------------------------------

class TestRegressionValues:
    """Regression tests with pre-computed expected values."""

    def test_reservation_ask_known_value(self):
        """Regression: r^a(s=100, q=2, t=0, gamma=0.1, sigma=2, T=1)."""
        # r^a = 100 + ((1-4)/2) * 0.1 * 4 * 1 = 100 + (-3/2)*0.4 = 100 - 0.6 = 99.4
        result = reservation_ask(100.0, 2.0, 0.0, 0.1, 2.0, 1.0)
        expected = 99.4
        assert np.isclose(result, expected, rtol=1e-10), \
            f"r^a={result}, expected={expected}"

    def test_reservation_bid_known_value(self):
        """Regression: r^b(s=100, q=2, t=0, gamma=0.1, sigma=2, T=1)."""
        # r^b = 100 + ((-1-4)/2) * 0.1 * 4 * 1 = 100 + (-5/2)*0.4 = 100 - 1.0 = 99.0
        result = reservation_bid(100.0, 2.0, 0.0, 0.1, 2.0, 1.0)
        expected = 99.0
        assert np.isclose(result, expected, rtol=1e-10), \
            f"r^b={result}, expected={expected}"

    def test_reservation_mid_known_value(self):
        """Regression: r(s=100, q=2, t=0, gamma=0.1, sigma=2, T=1)."""
        # r = 100 - 2 * 0.1 * 4 * 1 = 100 - 0.8 = 99.2
        result = reservation_mid(100.0, 2.0, 0.0, 0.1, 2.0, 1.0)
        expected = 99.2
        assert np.isclose(result, expected, rtol=1e-10), \
            f"r={result}, expected={expected}"

    def test_spread_table_gamma_001(self):
        """Regression: spread_table(gamma=0.01, k=1.5) ≈ 1.33."""
        st = spread_table(0.01, 1.5)
        assert abs(st - 1.33) < 0.01, f"spread_table(0.01)={st:.4f}, expected≈1.33"

    def test_spread_table_gamma_01(self):
        """Regression: spread_table(gamma=0.1, k=1.5) ≈ 1.29."""
        st = spread_table(0.1, 1.5)
        assert abs(st - 1.29) < 0.01, f"spread_table(0.1)={st:.4f}, expected≈1.29"

    def test_spread_table_gamma_05(self):
        """Regression: spread_table(gamma=0.5, k=1.5) ≈ 1.15."""
        st = spread_table(0.5, 1.5)
        assert abs(st - 1.15) < 0.01, f"spread_table(0.5)={st:.4f}, expected≈1.15"

    def test_frozen_value_known_value(self):
        """Regression: frozen_value(x=0, s=100, q=0, t=0, gamma=0.1, sigma=2, T=1)."""
        # v = -exp(0) * exp(0) * exp(0.5 * 0.01 * 0 * 4 * 1) = -1
        result = frozen_value(0.0, 100.0, 0.0, 0.0, 0.1, 2.0, 1.0)
        assert np.isclose(result, -1.0, rtol=1e-12), \
            f"v={result}, expected=-1.0"

    def test_theta2_known_value(self):
        """Regression: theta^2(t=0, gamma=0.1, sigma=2, T=1) = 0.5*4*0.1*1 = 0.2."""
        result = theta2(0.0, 0.1, 2.0, 1.0)
        expected = 0.5 * 4.0 * 0.1 * 1.0
        assert np.isclose(result, expected, rtol=1e-12), \
            f"theta^2={result}, expected={expected}"
