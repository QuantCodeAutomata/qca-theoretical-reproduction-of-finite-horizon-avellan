"""
Experiment 1: Finite-Horizon Avellaneda-Stoikov Theoretical Reproduction
=========================================================================
Reproduces the paper's finite-horizon theoretical results including:
  - Frozen-inventory value function verification (closed-form vs Monte Carlo)
  - Reservation price formulas and comparative statics
  - HJB ansatz symbolic verification
  - Optimal quote distances under exponential intensities
  - Asymptotic expansion validation
  - Table-matching spread formula numerical evaluation

Outputs are saved to results/ directory.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sympy as sp

from src.theoretical_model import (
    build_symbolic_system,
    symbolic_frozen_value,
    verify_reservation_prices_symbolic,
    verify_hjb_ansatz_symbolic,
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
    evaluate_on_grid,
)

# ---------------------------------------------------------------------------
# Model parameters (from paper)
# ---------------------------------------------------------------------------
T = 1.0
SIGMA = 2.0
S0 = 100.0
GAMMAS = [0.01, 0.1, 0.5]
A = 140.0
K = 1.5
Q_GRID = np.arange(-10, 11, dtype=float)
T_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1: Symbolic verification
# ---------------------------------------------------------------------------

def run_symbolic_verification() -> dict:
    """
    Run symbolic verification of the reservation price formulas and HJB ansatz.

    Returns
    -------
    dict
        Dictionary with symbolic results and verification status.
    """
    print("\n" + "="*70)
    print("STEP 1: Symbolic Verification")
    print("="*70)

    syms = build_symbolic_system()
    x, s, q, t, T_sym, gamma, sigma = (syms[k] for k in
                                        ["x", "s", "q", "t", "T", "gamma", "sigma"])

    # Verify frozen value function
    v_sym = symbolic_frozen_value(syms)
    print(f"\nFrozen value function v(x,s,q,t):")
    print(f"  v = {v_sym}")

    # Verify reservation prices
    res_prices = verify_reservation_prices_symbolic(syms)
    r_ask_sym = res_prices["r_ask"]
    r_bid_sym = res_prices["r_bid"]
    r_mid_sym = res_prices["r_mid"]

    print(f"\nReservation ask price r^a:")
    print(f"  r^a = {r_ask_sym}")
    print(f"\nReservation bid price r^b:")
    print(f"  r^b = {r_bid_sym}")
    print(f"\nAverage reservation price r:")
    print(f"  r = {r_mid_sym}")

    # Expected formulas from paper
    tau = T_sym - t
    r_ask_expected = s + ((1 - 2*q) / 2) * gamma * sigma**2 * tau
    r_bid_expected = s + ((-1 - 2*q) / 2) * gamma * sigma**2 * tau
    r_mid_expected = s - q * gamma * sigma**2 * tau

    ask_match = sp.simplify(r_ask_sym - r_ask_expected) == 0
    bid_match = sp.simplify(r_bid_sym - r_bid_expected) == 0
    mid_match = sp.simplify(r_mid_sym - r_mid_expected) == 0

    print(f"\nVerification against paper formulas:")
    print(f"  r^a matches paper: {ask_match}")
    print(f"  r^b matches paper: {bid_match}")
    print(f"  r   matches paper: {mid_match}")

    # HJB ansatz diffusion term
    diffusion = verify_hjb_ansatz_symbolic(syms)
    print(f"\nHJB ansatz diffusion term in theta PDE:")
    print(f"  (1/2)*sigma^2 * [-gamma*theta_ss + gamma^2*(theta_s)^2]")
    print(f"  = {diffusion}")

    return {
        "v_sym": v_sym,
        "r_ask_sym": r_ask_sym,
        "r_bid_sym": r_bid_sym,
        "r_mid_sym": r_mid_sym,
        "ask_match": ask_match,
        "bid_match": bid_match,
        "mid_match": mid_match,
    }


# ---------------------------------------------------------------------------
# Step 2: Monte Carlo verification of frozen value function
# ---------------------------------------------------------------------------

def run_mc_verification() -> pd.DataFrame:
    """
    Verify the frozen-inventory value function against Monte Carlo integration.

    Returns
    -------
    pd.DataFrame
        Comparison table of closed-form vs MC values.
    """
    print("\n" + "="*70)
    print("STEP 2: Monte Carlo Verification of Frozen Value Function")
    print("="*70)

    test_cases = [
        {"x": 0.0, "s": S0, "q": 0, "t": 0.0, "gamma": 0.1},
        {"x": 0.0, "s": S0, "q": 2, "t": 0.0, "gamma": 0.1},
        {"x": 0.0, "s": S0, "q": -2, "t": 0.0, "gamma": 0.1},
        {"x": 0.0, "s": S0, "q": 5, "t": 0.5, "gamma": 0.01},
        {"x": 0.0, "s": S0, "q": -5, "t": 0.5, "gamma": 0.5},
    ]

    records = []
    for case in test_cases:
        x, s, q, t, gamma = (case[k] for k in ["x", "s", "q", "t", "gamma"])
        v_cf = frozen_value(x, s, q, t, gamma, SIGMA, T)
        v_mc = frozen_value_mc(x, s, q, t, gamma, SIGMA, T, n_paths=200_000)
        rel_err = abs(v_cf - v_mc) / (abs(v_cf) + 1e-15)
        records.append({
            "x": x, "s": s, "q": q, "t": t, "gamma": gamma,
            "v_closed_form": v_cf,
            "v_monte_carlo": v_mc,
            "relative_error": rel_err,
        })
        print(f"  q={q:+3d}, t={t:.2f}, gamma={gamma:.2f}: "
              f"CF={v_cf:.6e}, MC={v_mc:.6e}, rel_err={rel_err:.4e}")

    df = pd.DataFrame(records)
    return df


# ---------------------------------------------------------------------------
# Step 3: Reservation price comparative statics
# ---------------------------------------------------------------------------

def run_reservation_price_analysis() -> dict[float, pd.DataFrame]:
    """
    Compute reservation prices over the (q, t) grid for each gamma value.
    Verify comparative statics:
      - r decreases with q
      - for q>0, r < s
      - as t -> T, r -> s
      - as gamma -> 0, r -> s

    Returns
    -------
    dict
        Dictionary mapping gamma -> DataFrame of reservation prices.
    """
    print("\n" + "="*70)
    print("STEP 3: Reservation Price Comparative Statics")
    print("="*70)

    results = {}
    for gamma in GAMMAS:
        records = []
        for t in T_GRID:
            for q in Q_GRID:
                r_a = reservation_ask(S0, q, t, gamma, SIGMA, T)
                r_b = reservation_bid(S0, q, t, gamma, SIGMA, T)
                r_m = reservation_mid(S0, q, t, gamma, SIGMA, T)
                records.append({
                    "gamma": gamma, "t": t, "q": q,
                    "r_ask": r_a, "r_bid": r_b, "r_mid": r_m,
                    "r_mid_minus_s": r_m - S0,
                })
        df = pd.DataFrame(records)
        results[gamma] = df

        # Verify comparative statics at t=0
        df_t0 = df[df["t"] == 0.0].sort_values("q")
        r_mid_t0 = df_t0["r_mid"].values
        q_vals = df_t0["q"].values

        # r decreases with q
        is_decreasing = all(r_mid_t0[i] >= r_mid_t0[i+1]
                            for i in range(len(r_mid_t0)-1))
        # for q>0, r < s
        pos_q_below_s = all(df_t0[df_t0["q"] > 0]["r_mid"] < S0)
        # for q<0, r > s
        neg_q_above_s = all(df_t0[df_t0["q"] < 0]["r_mid"] > S0)

        print(f"\n  gamma={gamma}:")
        print(f"    r decreasing in q: {is_decreasing}")
        print(f"    r < s for q>0: {pos_q_below_s}")
        print(f"    r > s for q<0: {neg_q_above_s}")
        print(f"    r(q=0, t=T) = {reservation_mid(S0, 0, T, gamma, SIGMA, T):.4f} (should = {S0})")
        print(f"    r(q=5, t=T) = {reservation_mid(S0, 5, T, gamma, SIGMA, T):.4f} (should = {S0})")

    return results


# ---------------------------------------------------------------------------
# Step 4: Spread table verification
# ---------------------------------------------------------------------------

def run_spread_table_verification() -> pd.DataFrame:
    """
    Verify the table-matching spread formula (2/gamma)*ln(1+gamma/k).
    Expected: ~1.33 for gamma=0.01, ~1.29 for gamma=0.1, ~1.15 for gamma=0.5.

    Returns
    -------
    pd.DataFrame
        Table of spread values for each gamma.
    """
    print("\n" + "="*70)
    print("STEP 4: Spread Table Verification")
    print("="*70)

    records = []
    expected = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}
    for gamma in GAMMAS:
        st = spread_table(gamma, K)
        exp_val = expected.get(gamma, None)
        records.append({
            "gamma": gamma,
            "spread_table": st,
            "expected_approx": exp_val,
            "abs_diff": abs(st - exp_val) if exp_val else None,
        })
        print(f"  gamma={gamma:.2f}: spread_table={st:.4f}, "
              f"expected≈{exp_val}, diff={abs(st - exp_val):.4f}")

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Step 5: Optimal quote distances
# ---------------------------------------------------------------------------

def run_optimal_quotes_analysis() -> dict[float, pd.DataFrame]:
    """
    Compute optimal ask and bid quote distances over the (q, t) grid.
    Verify that spread_full >= spread_table for t < T.

    Returns
    -------
    dict
        Dictionary mapping gamma -> DataFrame of quote distances.
    """
    print("\n" + "="*70)
    print("STEP 5: Optimal Quote Distances")
    print("="*70)

    results = {}
    for gamma in GAMMAS:
        records = []
        for t in T_GRID:
            for q in Q_GRID:
                d_a = optimal_delta_ask_approx(q, t, gamma, SIGMA, T, K)
                d_b = optimal_delta_bid_approx(q, t, gamma, SIGMA, T, K)
                sf = spread_full(t, gamma, SIGMA, T, K)
                st = spread_table(gamma, K)
                p_a = posted_ask_price(S0, q, t, gamma, SIGMA, T, K)
                p_b = posted_bid_price(S0, q, t, gamma, SIGMA, T, K)
                records.append({
                    "gamma": gamma, "t": t, "q": q,
                    "delta_ask": d_a, "delta_bid": d_b,
                    "total_spread": d_a + d_b,
                    "spread_full": sf,
                    "spread_table": st,
                    "posted_ask": p_a, "posted_bid": p_b,
                })
        df = pd.DataFrame(records)
        results[gamma] = df

        # Verify spread_full >= spread_table for t < T
        df_not_T = df[df["t"] < T]
        sf_ge_st = all(df_not_T["spread_full"] >= df_not_T["spread_table"])
        print(f"\n  gamma={gamma}: spread_full >= spread_table for t<T: {sf_ge_st}")
        print(f"    spread_table = {spread_table(gamma, K):.4f}")
        print(f"    spread_full(t=0) = {spread_full(0, gamma, SIGMA, T, K):.4f}")

    return results


# ---------------------------------------------------------------------------
# Step 6: Theta asymptotic expansion verification
# ---------------------------------------------------------------------------

def run_theta_expansion_verification() -> pd.DataFrame:
    """
    Verify that reservation prices from theta finite differences match
    the direct formulas.

    Returns
    -------
    pd.DataFrame
        Comparison table.
    """
    print("\n" + "="*70)
    print("STEP 6: Theta Asymptotic Expansion Verification")
    print("="*70)

    gamma = 0.1
    records = []
    for t in [0.0, 0.5]:
        for q in [-5, -2, 0, 2, 5]:
            r_a_direct = reservation_ask(S0, q, t, gamma, SIGMA, T)
            r_b_direct = reservation_bid(S0, q, t, gamma, SIGMA, T)
            r_a_theta = reservation_ask_from_theta(S0, q, t, gamma, SIGMA, T)
            r_b_theta = reservation_bid_from_theta(S0, q, t, gamma, SIGMA, T)
            records.append({
                "t": t, "q": q,
                "r_ask_direct": r_a_direct,
                "r_ask_theta": r_a_theta,
                "r_bid_direct": r_b_direct,
                "r_bid_theta": r_b_theta,
                "ask_match": np.isclose(r_a_direct, r_a_theta, rtol=1e-10),
                "bid_match": np.isclose(r_b_direct, r_b_theta, rtol=1e-10),
            })

    df = pd.DataFrame(records)
    all_match = df["ask_match"].all() and df["bid_match"].all()
    print(f"\n  All theta-derived prices match direct formulas: {all_match}")
    print(df[["t", "q", "r_ask_direct", "r_ask_theta", "ask_match"]].to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# Step 7: Small-gamma limiting behavior
# ---------------------------------------------------------------------------

def run_small_gamma_limit() -> pd.DataFrame:
    """
    Verify that as gamma -> 0, the inventory effect on reservation prices
    becomes negligible (r -> s).

    Returns
    -------
    pd.DataFrame
        Table of reservation price deviations for small gamma values.
    """
    print("\n" + "="*70)
    print("STEP 7: Small-Gamma Limiting Behavior")
    print("="*70)

    small_gammas = [0.5, 0.1, 0.01, 0.001, 0.0001]
    q_test = 5.0
    t_test = 0.0

    records = []
    for gamma in small_gammas:
        r_m = reservation_mid(S0, q_test, t_test, gamma, SIGMA, T)
        deviation = abs(r_m - S0)
        records.append({
            "gamma": gamma,
            "r_mid": r_m,
            "deviation_from_s": deviation,
        })
        print(f"  gamma={gamma:.4f}: r_mid={r_m:.6f}, |r-s|={deviation:.6f}")

    df = pd.DataFrame(records)
    # Verify monotone decrease of deviation as gamma decreases
    devs = df["deviation_from_s"].values
    is_decreasing = all(devs[i] >= devs[i+1] for i in range(len(devs)-1))
    print(f"\n  Deviation decreases as gamma -> 0: {is_decreasing}")
    return df


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_reservation_prices(results: dict[float, pd.DataFrame]) -> None:
    """
    Plot reservation prices as functions of inventory q for each gamma,
    at multiple time points.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Reservation Prices vs Inventory (Finite-Horizon AS Model)",
                 fontsize=13, fontweight="bold")

    for ax, gamma in zip(axes, GAMMAS):
        df = results[gamma]
        for t_val in T_GRID:
            df_t = df[df["t"] == t_val].sort_values("q")
            ax.plot(df_t["q"], df_t["r_mid"], label=f"t={t_val:.2f}",
                    linewidth=1.5)

        ax.axhline(y=S0, color="black", linestyle="--", linewidth=1,
                   label="Mid-price s")
        ax.set_xlabel("Inventory q", fontsize=11)
        ax.set_ylabel("Average Reservation Price r", fontsize=11)
        ax.set_title(f"γ = {gamma}", fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "reservation_prices_vs_q.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Saved: reservation_prices_vs_q.png")


def plot_quote_distances(quote_results: dict[float, pd.DataFrame]) -> None:
    """
    Plot optimal ask and bid quote distances vs inventory q at t=0.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Optimal Quote Distances vs Inventory (t=0, Finite-Horizon)",
                 fontsize=13, fontweight="bold")

    for ax, gamma in zip(axes, GAMMAS):
        df = quote_results[gamma]
        df_t0 = df[df["t"] == 0.0].sort_values("q")
        ax.plot(df_t0["q"], df_t0["delta_ask"], label="δ^a (ask)", color="red",
                linewidth=2)
        ax.plot(df_t0["q"], df_t0["delta_bid"], label="δ^b (bid)", color="blue",
                linewidth=2)
        ax.axhline(y=spread_table(gamma, K), color="green", linestyle="--",
                   linewidth=1.5, label=f"spread_table={spread_table(gamma, K):.3f}")
        ax.set_xlabel("Inventory q", fontsize=11)
        ax.set_ylabel("Quote Distance δ", fontsize=11)
        ax.set_title(f"γ = {gamma}", fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "quote_distances_vs_q.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: quote_distances_vs_q.png")


def plot_spread_vs_time() -> None:
    """
    Plot the full spread as a function of time for each gamma.
    """
    t_fine = np.linspace(0, T, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title("Total Spread vs Time (Finite-Horizon AS Model)",
                 fontsize=13, fontweight="bold")

    colors = ["blue", "orange", "red"]
    for gamma, color in zip(GAMMAS, colors):
        sf_vals = [spread_full(t, gamma, SIGMA, T, K) for t in t_fine]
        st_val = spread_table(gamma, K)
        ax.plot(t_fine, sf_vals, color=color, linewidth=2,
                label=f"γ={gamma} spread_full")
        ax.axhline(y=st_val, color=color, linestyle="--", linewidth=1,
                   label=f"γ={gamma} spread_table={st_val:.3f}")

    ax.set_xlabel("Time t", fontsize=11)
    ax.set_ylabel("Total Spread", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "spread_vs_time.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: spread_vs_time.png")


def plot_posted_prices(quote_results: dict[float, pd.DataFrame]) -> None:
    """
    Plot posted ask and bid prices vs inventory q at t=0.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Posted Ask/Bid Prices vs Inventory (t=0, Finite-Horizon)",
                 fontsize=13, fontweight="bold")

    for ax, gamma in zip(axes, GAMMAS):
        df = quote_results[gamma]
        df_t0 = df[df["t"] == 0.0].sort_values("q")
        ax.plot(df_t0["q"], df_t0["posted_ask"], label="p^a (ask)", color="red",
                linewidth=2)
        ax.plot(df_t0["q"], df_t0["posted_bid"], label="p^b (bid)", color="blue",
                linewidth=2)
        ax.axhline(y=S0, color="black", linestyle="--", linewidth=1,
                   label="Mid-price s")
        ax.set_xlabel("Inventory q", fontsize=11)
        ax.set_ylabel("Posted Price", fontsize=11)
        ax.set_title(f"γ = {gamma}", fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "posted_prices_vs_q.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: posted_prices_vs_q.png")


def plot_small_gamma_convergence(df_gamma: pd.DataFrame) -> None:
    """
    Plot the convergence of reservation price to mid-price as gamma -> 0.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_title("Inventory Effect vs Risk Aversion γ (q=5, t=0)",
                 fontsize=13, fontweight="bold")
    ax.semilogx(df_gamma["gamma"], df_gamma["deviation_from_s"],
                marker="o", linewidth=2, color="purple")
    ax.set_xlabel("Risk Aversion γ (log scale)", fontsize=11)
    ax.set_ylabel("|r_mid - s|", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "small_gamma_convergence.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: small_gamma_convergence.png")


# ---------------------------------------------------------------------------
# Save results to CSV
# ---------------------------------------------------------------------------

def save_results(mc_df: pd.DataFrame,
                 res_results: dict[float, pd.DataFrame],
                 spread_df: pd.DataFrame,
                 quote_results: dict[float, pd.DataFrame],
                 theta_df: pd.DataFrame,
                 gamma_df: pd.DataFrame) -> None:
    """Save all numerical results to CSV files."""
    mc_df.to_csv(os.path.join(RESULTS_DIR, "mc_verification.csv"), index=False)
    for gamma, df in res_results.items():
        df.to_csv(os.path.join(RESULTS_DIR,
                               f"reservation_prices_gamma_{gamma}.csv"), index=False)
    spread_df.to_csv(os.path.join(RESULTS_DIR, "spread_table.csv"), index=False)
    for gamma, df in quote_results.items():
        df.to_csv(os.path.join(RESULTS_DIR,
                               f"quote_distances_gamma_{gamma}.csv"), index=False)
    theta_df.to_csv(os.path.join(RESULTS_DIR, "theta_expansion.csv"), index=False)
    gamma_df.to_csv(os.path.join(RESULTS_DIR, "small_gamma_limit.csv"), index=False)
    print("\n  All CSV results saved to results/")


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def main() -> dict:
    """
    Run the complete finite-horizon theoretical reproduction experiment.

    Returns
    -------
    dict
        Dictionary of all experiment results.
    """
    print("\n" + "="*70)
    print("EXPERIMENT 1: Finite-Horizon Avellaneda-Stoikov Reproduction")
    print("="*70)
    print(f"Parameters: T={T}, sigma={SIGMA}, s={S0}, A={A}, k={K}")
    print(f"Gammas: {GAMMAS}")
    print(f"Inventory grid: {int(Q_GRID[0])} to {int(Q_GRID[-1])}")
    print(f"Time grid: {T_GRID}")

    # Run all steps
    sym_results = run_symbolic_verification()
    mc_df = run_mc_verification()
    res_results = run_reservation_price_analysis()
    spread_df = run_spread_table_verification()
    quote_results = run_optimal_quotes_analysis()
    theta_df = run_theta_expansion_verification()
    gamma_df = run_small_gamma_limit()

    # Generate plots
    print("\n" + "="*70)
    print("Generating Plots")
    print("="*70)
    plot_reservation_prices(res_results)
    plot_quote_distances(quote_results)
    plot_spread_vs_time()
    plot_posted_prices(quote_results)
    plot_small_gamma_convergence(gamma_df)

    # Save CSV results
    save_results(mc_df, res_results, spread_df, quote_results, theta_df, gamma_df)

    return {
        "symbolic": sym_results,
        "mc_verification": mc_df,
        "reservation_prices": res_results,
        "spread_table": spread_df,
        "quote_distances": quote_results,
        "theta_expansion": theta_df,
        "small_gamma": gamma_df,
    }


if __name__ == "__main__":
    results = main()
    print("\n" + "="*70)
    print("Experiment 1 completed successfully.")
    print("="*70)
