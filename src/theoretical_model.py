"""
Finite-Horizon Avellaneda-Stoikov Market-Making Theoretical Model
=================================================================
Reproduces the paper's finite-horizon theoretical results for a single-asset
market maker with exponential utility, including:
  - Frozen-inventory indifference prices
  - HJB reduction under exponential utility
  - Approximate optimal quotes under exponential execution intensities
  - Asymptotic expansion formulas

All formulas are implemented exactly as described in the paper.
Custom implementation — Context7 found no library equivalent for this
specific market-making control model.
"""

from __future__ import annotations

import numpy as np
import sympy as sp
from typing import Union

# ---------------------------------------------------------------------------
# Symbolic verification helpers
# ---------------------------------------------------------------------------

def build_symbolic_system() -> dict:
    """
    Define all symbolic variables used in the Avellaneda-Stoikov model.

    Returns
    -------
    dict
        Dictionary of sympy Symbol objects keyed by name.
    """
    x, s, q, t, T = sp.symbols("x s q t T", real=True)
    gamma, sigma = sp.symbols("gamma sigma", positive=True)
    A, k, delta = sp.symbols("A k delta", positive=True)
    omega = sp.symbols("omega", positive=True)
    return dict(x=x, s=s, q=q, t=t, T=T,
                gamma=gamma, sigma=sigma, A=A, k=k, delta=delta, omega=omega)


def symbolic_frozen_value(syms: dict) -> sp.Expr:
    """
    Return the symbolic frozen-inventory value function.

    v(x,s,q,t) = -exp(-gamma*x) * exp(-gamma*q*s)
                 * exp((gamma^2 * q^2 * sigma^2 * (T-t)) / 2)

    This is derived from the moment-generating function of the Gaussian
    terminal price S_T = s + sigma*(W_T - W_t).

    Parameters
    ----------
    syms : dict
        Dictionary of sympy symbols from build_symbolic_system().

    Returns
    -------
    sp.Expr
        Symbolic expression for v(x,s,q,t).
    """
    x, s, q, t, T, gamma, sigma = (syms[k] for k in
                                    ["x", "s", "q", "t", "T", "gamma", "sigma"])
    v = (-sp.exp(-gamma * x)
         * sp.exp(-gamma * q * s)
         * sp.exp(gamma**2 * q**2 * sigma**2 * (T - t) / 2))
    return v


def verify_reservation_prices_symbolic(syms: dict) -> dict:
    """
    Symbolically verify the reservation ask and bid price formulas by solving
    the utility-indifference equations.

    Indifference conditions:
      ask: v(x + r^a, s, q-1, t) = v(x, s, q, t)
      bid: v(x - r^b, s, q+1, t) = v(x, s, q, t)

    Parameters
    ----------
    syms : dict
        Dictionary of sympy symbols.

    Returns
    -------
    dict
        Dictionary with keys 'r_ask', 'r_bid', 'r_mid' containing
        symbolic expressions.
    """
    x, s, q, t, T, gamma, sigma = (syms[k] for k in
                                    ["x", "s", "q", "t", "T", "gamma", "sigma"])
    r_a, r_b = sp.symbols("r_a r_b", real=True)

    v = symbolic_frozen_value(syms)

    # Ask indifference: v(x + r_a, s, q-1, t) = v(x, s, q, t)
    v_ask_lhs = v.subs([(x, x + r_a), (q, q - 1)])
    ask_eq = sp.Eq(v_ask_lhs, v)
    r_ask_sol = sp.solve(ask_eq, r_a)

    # Bid indifference: v(x - r_b, s, q+1, t) = v(x, s, q, t)
    v_bid_lhs = v.subs([(x, x - r_b), (q, q + 1)])
    bid_eq = sp.Eq(v_bid_lhs, v)
    r_bid_sol = sp.solve(bid_eq, r_b)

    r_ask_sym = sp.simplify(r_ask_sol[0])
    r_bid_sym = sp.simplify(r_bid_sol[0])
    r_mid_sym = sp.simplify((r_ask_sym + r_bid_sym) / 2)

    return {"r_ask": r_ask_sym, "r_bid": r_bid_sym, "r_mid": r_mid_sym}


def verify_hjb_ansatz_symbolic(syms: dict) -> sp.Expr:
    """
    Verify the HJB ansatz substitution symbolically.

    The ansatz u(x,s,q,t) = -exp(-gamma*x) * exp(-gamma*theta(s,q,t))
    is substituted into the HJB equation. This function returns the
    simplified expression for the diffusion term after substitution,
    confirming the reduction to a theta-based PDE.

    Parameters
    ----------
    syms : dict
        Dictionary of sympy symbols.

    Returns
    -------
    sp.Expr
        Simplified diffusion contribution to the theta PDE.
    """
    s, t, T, gamma, sigma = (syms[k] for k in
                              ["s", "t", "T", "gamma", "sigma"])
    theta = sp.Function("theta")(s, t)

    # u = -exp(-gamma*x) * exp(-gamma*theta)
    # u_t = -exp(-gamma*x) * (-gamma) * theta_t * exp(-gamma*theta)
    # u_ss = -exp(-gamma*x) * exp(-gamma*theta) * [(-gamma*theta_ss) + gamma^2*(theta_s)^2]
    # (1/2)*sigma^2 * u_ss / u = (1/2)*sigma^2 * [(-gamma*theta_ss) + gamma^2*(theta_s)^2]
    # Dividing through by u (which is negative), the diffusion term in theta PDE is:
    diffusion_theta = (sp.Rational(1, 2) * sigma**2
                       * (-gamma * theta.diff(s, 2)
                          + gamma**2 * theta.diff(s)**2))
    return sp.simplify(diffusion_theta)


# ---------------------------------------------------------------------------
# Numerical core functions
# ---------------------------------------------------------------------------

def frozen_value(x: float, s: float, q: float, t: float,
                 gamma: float, sigma: float, T: float) -> float:
    """
    Compute the frozen-inventory exponential utility value function.

    v(x,s,q,t) = -exp(-gamma*x) * exp(-gamma*q*s)
                 * exp((gamma^2 * q^2 * sigma^2 * (T-t)) / 2)

    Derived from E_t[-exp(-gamma*(x + q*S_T))] where S_T ~ N(s, q^2*sigma^2*(T-t)).

    Parameters
    ----------
    x : float
        Current cash wealth.
    s : float
        Current mid-price.
    q : float
        Current inventory (shares held).
    t : float
        Current time.
    gamma : float
        Absolute risk aversion coefficient (> 0).
    sigma : float
        Mid-price volatility (> 0).
    T : float
        Horizon time.

    Returns
    -------
    float
        Value of the frozen-inventory utility function.
    """
    assert gamma > 0, "gamma must be positive"
    assert sigma > 0, "sigma must be positive"
    assert T >= t, "T must be >= t"

    tau = T - t  # time to maturity
    return (-np.exp(-gamma * x)
            * np.exp(-gamma * q * s)
            * np.exp(0.5 * gamma**2 * q**2 * sigma**2 * tau))


def frozen_value_mc(x: float, s: float, q: float, t: float,
                    gamma: float, sigma: float, T: float,
                    n_paths: int = 100_000, seed: int = 42) -> float:
    """
    Monte Carlo verification of the frozen-inventory value function.

    Computes E_t[-exp(-gamma*(x + q*S_T))] by simulating S_T ~ N(s, sigma^2*(T-t)).

    Parameters
    ----------
    x : float
        Current cash wealth.
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    float
        Monte Carlo estimate of the value function.
    """
    rng = np.random.default_rng(seed)
    tau = T - t
    # S_T = s + sigma * sqrt(tau) * Z, Z ~ N(0,1)
    S_T = s + sigma * np.sqrt(tau) * rng.standard_normal(n_paths)
    payoffs = -np.exp(-gamma * (x + q * S_T))
    return float(np.mean(payoffs))


def reservation_ask(s: float, q: float, t: float,
                    gamma: float, sigma: float, T: float) -> float:
    """
    Compute the reservation ask price (utility-indifference ask).

    r^a(s,q,t) = s + ((1 - 2*q) / 2) * gamma * sigma^2 * (T - t)

    Derived from v(x + r^a, s, q-1, t) = v(x, s, q, t).

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.

    Returns
    -------
    float
        Reservation ask price.
    """
    tau = T - t
    return s + ((1 - 2 * q) / 2) * gamma * sigma**2 * tau


def reservation_bid(s: float, q: float, t: float,
                    gamma: float, sigma: float, T: float) -> float:
    """
    Compute the reservation bid price (utility-indifference bid).

    r^b(s,q,t) = s + ((-1 - 2*q) / 2) * gamma * sigma^2 * (T - t)

    Derived from v(x - r^b, s, q+1, t) = v(x, s, q, t).

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.

    Returns
    -------
    float
        Reservation bid price.
    """
    tau = T - t
    return s + ((-1 - 2 * q) / 2) * gamma * sigma**2 * tau


def reservation_mid(s: float, q: float, t: float,
                    gamma: float, sigma: float, T: float) -> float:
    """
    Compute the average reservation price (mid of ask and bid indifference prices).

    r(s,q,t) = (r^a + r^b) / 2 = s - q * gamma * sigma^2 * (T - t)

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.

    Returns
    -------
    float
        Average reservation price.
    """
    tau = T - t
    return s - q * gamma * sigma**2 * tau


def exp_intensity(delta: Union[float, np.ndarray],
                  A: float, k: float) -> Union[float, np.ndarray]:
    """
    Compute the symmetric exponential execution intensity.

    lambda(delta) = A * exp(-k * delta)

    Parameters
    ----------
    delta : float or np.ndarray
        Quote distance from mid-price (>= 0).
    A : float
        Baseline arrival rate (> 0).
    k : float
        Decay rate (> 0).

    Returns
    -------
    float or np.ndarray
        Execution intensity at the given quote distance.
    """
    assert A > 0, "A must be positive"
    assert k > 0, "k must be positive"
    return A * np.exp(-k * delta)


def optimal_delta_ask_approx(q: float, t: float,
                              gamma: float, sigma: float, T: float,
                              k: float) -> float:
    """
    Compute the approximate optimal ask quote distance from mid-price.

    Under exponential intensity lambda(delta) = A*exp(-k*delta), the
    first-order condition simplifies to:

    delta^a(s,q,t) = ((1 - 2*q) / 2) * gamma * sigma^2 * (T-t)
                     + (1/gamma) * ln(1 + gamma/k)

    This is the paper's asymptotic approximation (Eq. from methodology step 11).

    Parameters
    ----------
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.
    k : float
        Intensity decay rate.

    Returns
    -------
    float
        Optimal ask quote distance.
    """
    tau = T - t
    inventory_term = ((1 - 2 * q) / 2) * gamma * sigma**2 * tau
    log_term = (1 / gamma) * np.log1p(gamma / k)
    return inventory_term + log_term


def optimal_delta_bid_approx(q: float, t: float,
                              gamma: float, sigma: float, T: float,
                              k: float) -> float:
    """
    Compute the approximate optimal bid quote distance from mid-price.

    Under exponential intensity lambda(delta) = A*exp(-k*delta):

    delta^b(s,q,t) = ((1 + 2*q) / 2) * gamma * sigma^2 * (T-t)
                     + (1/gamma) * ln(1 + gamma/k)

    Parameters
    ----------
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.
    k : float
        Intensity decay rate.

    Returns
    -------
    float
        Optimal bid quote distance.
    """
    tau = T - t
    inventory_term = ((1 + 2 * q) / 2) * gamma * sigma**2 * tau
    log_term = (1 / gamma) * np.log1p(gamma / k)
    return inventory_term + log_term


def spread_full(t: float, gamma: float, sigma: float, T: float,
                k: float) -> float:
    """
    Compute the full approximate total spread (ask + bid quote distances).

    spread_full = delta^a + delta^b
                = gamma * sigma^2 * (T-t) + (2/gamma) * ln(1 + gamma/k)

    Note: The inventory-dependent terms cancel in the sum.

    Parameters
    ----------
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.
    k : float
        Intensity decay rate.

    Returns
    -------
    float
        Total approximate spread.
    """
    tau = T - t
    return gamma * sigma**2 * tau + (2 / gamma) * np.log1p(gamma / k)


def spread_table(gamma: float, k: float) -> float:
    """
    Compute the table-matching spread variant used in the paper's reported tables.

    spread_table = (2/gamma) * ln(1 + gamma/k)

    This is the t=T limit of the full spread (pure log term, no time component).
    Expected values: ~1.33 for gamma=0.01, ~1.29 for gamma=0.1, ~1.15 for gamma=0.5
    when k=1.5.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    k : float
        Intensity decay rate.

    Returns
    -------
    float
        Table-matching spread value.
    """
    assert gamma > 0, "gamma must be positive"
    assert k > 0, "k must be positive"
    return (2 / gamma) * np.log1p(gamma / k)


# ---------------------------------------------------------------------------
# Theta asymptotic expansion functions
# ---------------------------------------------------------------------------

def theta1(s: float) -> float:
    """
    First-order term in the asymptotic expansion of theta.

    theta^1(s,t) = s  (constant in t, satisfies theta_t^1 + (1/2)*sigma^2*theta_ss^1 = 0
    with terminal condition theta^1(s,T) = s).

    Parameters
    ----------
    s : float
        Current mid-price.

    Returns
    -------
    float
        Value of theta^1.
    """
    return s


def theta2(t: float, gamma: float, sigma: float, T: float) -> float:
    """
    Second-order term in the asymptotic expansion of theta.

    theta^2(s,t) = (1/2) * sigma^2 * gamma * (T - t)

    Satisfies: theta_t^2 + (1/2)*sigma^2*theta_ss^2 - (1/2)*sigma^2*gamma*(theta_s^1)^2 = 0
    with terminal condition theta^2(s,T) = 0.
    Since theta^1 = s, (theta_s^1)^2 = 1, giving theta^2 = (1/2)*sigma^2*gamma*(T-t).

    Parameters
    ----------
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.

    Returns
    -------
    float
        Value of theta^2.
    """
    tau = T - t
    return 0.5 * sigma**2 * gamma * tau


def theta_approx(s: float, q: float, t: float,
                 gamma: float, sigma: float, T: float) -> float:
    """
    Approximate theta from the asymptotic expansion up to second order.

    theta(s,q,t) ≈ theta^0 + q*theta^1 + (1/2)*q^2*theta^2
                 = theta^0 + q*s + (1/2)*q^2*(1/2)*sigma^2*gamma*(T-t)

    Note: theta^0 is a constant that cancels in price differences.
    For reservation price computation, only differences matter.

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.

    Returns
    -------
    float
        Approximate theta value (up to additive constant theta^0).
    """
    th1 = theta1(s)
    th2 = theta2(t, gamma, sigma, T)
    return q * th1 + 0.5 * q**2 * th2


def reservation_ask_from_theta(s: float, q: float, t: float,
                                gamma: float, sigma: float, T: float) -> float:
    """
    Compute reservation ask price from theta finite differences.

    r^a(s,q,t) = theta(s,q,t) - theta(s,q-1,t)

    This verifies the identity linking reservation prices to theta differences.

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.

    Returns
    -------
    float
        Reservation ask price from theta expansion.
    """
    return theta_approx(s, q, t, gamma, sigma, T) - theta_approx(s, q - 1, t, gamma, sigma, T)


def reservation_bid_from_theta(s: float, q: float, t: float,
                                gamma: float, sigma: float, T: float) -> float:
    """
    Compute reservation bid price from theta finite differences.

    r^b(s,q,t) = theta(s,q+1,t) - theta(s,q,t)

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.

    Returns
    -------
    float
        Reservation bid price from theta expansion.
    """
    return theta_approx(s, q + 1, t, gamma, sigma, T) - theta_approx(s, q, t, gamma, sigma, T)


# ---------------------------------------------------------------------------
# Posted prices (actual quotes)
# ---------------------------------------------------------------------------

def posted_ask_price(s: float, q: float, t: float,
                     gamma: float, sigma: float, T: float,
                     k: float) -> float:
    """
    Compute the posted ask price: p^a = s + delta^a.

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.
    k : float
        Intensity decay rate.

    Returns
    -------
    float
        Posted ask price.
    """
    return s + optimal_delta_ask_approx(q, t, gamma, sigma, T, k)


def posted_bid_price(s: float, q: float, t: float,
                     gamma: float, sigma: float, T: float,
                     k: float) -> float:
    """
    Compute the posted bid price: p^b = s - delta^b.

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    sigma : float
        Volatility.
    T : float
        Horizon.
    k : float
        Intensity decay rate.

    Returns
    -------
    float
        Posted bid price.
    """
    return s - optimal_delta_bid_approx(q, t, gamma, sigma, T, k)


# ---------------------------------------------------------------------------
# Numerical grid evaluation utilities
# ---------------------------------------------------------------------------

def evaluate_on_grid(func, q_grid: np.ndarray, t_grid: np.ndarray,
                     **kwargs) -> np.ndarray:
    """
    Evaluate a function over a 2D grid of (q, t) values.

    Parameters
    ----------
    func : callable
        Function with signature f(q, t, **kwargs).
    q_grid : np.ndarray
        1D array of inventory values.
    t_grid : np.ndarray
        1D array of time values.
    **kwargs
        Additional keyword arguments passed to func.

    Returns
    -------
    np.ndarray
        2D array of shape (len(q_grid), len(t_grid)).
    """
    result = np.zeros((len(q_grid), len(t_grid)))
    for i, q in enumerate(q_grid):
        for j, t in enumerate(t_grid):
            result[i, j] = func(q=q, t=t, **kwargs)
    return result
