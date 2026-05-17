"""
Experiment 3: Infinite-Horizon Auxiliary Market-Making Reproduction
===================================================================
Reproduces the paper's auxiliary infinite-horizon market-making result with
discounted exponential utility, including:
  - Admissibility condition verification
  - Stationary reservation bid and ask price formulas
  - Sensitivity analysis over inventory, gamma, sigma, and omega
  - Small-gamma limiting behavior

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
# Model parameters
# ---------------------------------------------------------------------------
SIGMA = 2.0
S0 = 100.0
GAMMAS = [0.01, 0.1, 0.5]
QMAX = 10
Q_GRID = np.arange(-QMAX, QMAX + 1, dtype=float)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1: Admissibility verification
# ---------------------------------------------------------------------------

def run_admissibility_check() -> pd.DataFrame:
    """
    Verify the admissibility condition omega > (1/2)*gamma^2*sigma^2*q^2
    for all gamma values and the suggested omega construction.

    Returns
    -------
    pd.DataFrame
        Table of admissibility results.
    """
    print("\n" + "="*70)
    print("STEP 1: Admissibility Condition Verification")
    print("="*70)

    records = []
    for gamma in GAMMAS:
        omega = omega_bound(gamma, SIGMA, QMAX)
        result = check_admissibility(gamma, SIGMA, omega, Q_GRID)
        records.append({
            "gamma": gamma,
            "omega": omega,
            "admissible": result["admissible"],
            "min_margin": result["min_margin"],
            "n_violations": len(result["violations"]),
        })
        print(f"\n  gamma={gamma}:")
        print(f"    omega = {omega:.6f}")
        print(f"    Admissible: {result['admissible']}")
        print(f"    Min margin (omega - threshold): {result['min_margin']:.6f}")
        if len(result["violations"]) > 0:
            print(f"    Violations at q: {result['violations']}")

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Step 2: Stationary reservation prices
# ---------------------------------------------------------------------------

def run_stationary_prices() -> dict[float, pd.DataFrame]:
    """
    Compute stationary reservation prices over the inventory grid for each gamma.
    Verify internal validity:
      - r_bar decreases with q
      - for q>0, r_bar < s
      - for q<0, r_bar > s

    Returns
    -------
    dict
        Dictionary mapping gamma -> DataFrame of stationary prices.
    """
    print("\n" + "="*70)
    print("STEP 2: Stationary Reservation Prices")
    print("="*70)

    results = {}
    for gamma in GAMMAS:
        omega = omega_bound(gamma, SIGMA, QMAX)
        df = evaluate_stationary_prices(S0, Q_GRID, gamma, SIGMA, omega)
        results[gamma] = df

        # Internal validity checks
        df_valid = df.dropna()
        df_sorted = df_valid.sort_values("q")
        r_mid_vals = df_sorted["r_mid"].values
        q_vals = df_sorted["q"].values

        is_decreasing = all(r_mid_vals[i] >= r_mid_vals[i+1]
                            for i in range(len(r_mid_vals)-1))
        pos_below_s = all(df_valid[df_valid["q"] > 0]["r_mid"] < S0)
        neg_above_s = all(df_valid[df_valid["q"] < 0]["r_mid"] > S0)

        print(f"\n  gamma={gamma} (omega={omega:.4f}):")
        print(f"    r_bar decreasing in q: {is_decreasing}")
        print(f"    r_bar < s for q>0: {pos_below_s}")
        print(f"    r_bar > s for q<0: {neg_above_s}")

        # Print sample values
        sample_qs = [-5, -2, 0, 2, 5]
        print(f"    {'q':>4} | {'r_ask':>10} | {'r_bid':>10} | {'r_mid':>10}")
        print(f"    {'-'*44}")
        for _, row in df_valid[df_valid["q"].isin(sample_qs)].iterrows():
            print(f"    {int(row['q']):>4} | {row['r_ask']:>10.4f} | "
                  f"{row['r_bid']:>10.4f} | {row['r_mid']:>10.4f}")

    return results


# ---------------------------------------------------------------------------
# Step 3: Sensitivity to qmax
# ---------------------------------------------------------------------------

def run_qmax_sensitivity() -> dict[int, dict[float, pd.DataFrame]]:
    """
    Study sensitivity of stationary prices to the choice of qmax.
    For qmax in {5, 10, 20}, evaluate stationary prices.

    Returns
    -------
    dict
        Nested dictionary: qmax -> gamma -> DataFrame.
    """
    print("\n" + "="*70)
    print("STEP 3: Sensitivity to qmax")
    print("="*70)

    qmax_values = [5, 10, 20]
    all_results = {}

    for gamma in GAMMAS:
        print(f"\n  gamma={gamma}:")
        sens = sensitivity_to_qmax(S0, gamma, SIGMA, qmax_values)
        for qmax, df in sens.items():
            if gamma not in all_results:
                all_results[gamma] = {}
            all_results[gamma][qmax] = df

            # Show r_mid at q=0 for comparison
            r_mid_q0 = df[df["q"] == 0]["r_mid"].values
            omega = omega_bound(gamma, SIGMA, qmax)
            print(f"    qmax={qmax:2d}: omega={omega:.4f}, "
                  f"r_mid(q=0)={r_mid_q0[0]:.6f}" if len(r_mid_q0) > 0 else
                  f"    qmax={qmax:2d}: omega={omega:.4f}, r_mid(q=0)=N/A")

    return all_results


# ---------------------------------------------------------------------------
# Step 4: Small-gamma limiting behavior
# ---------------------------------------------------------------------------

def run_small_gamma_limit() -> pd.DataFrame:
    """
    Verify that as gamma -> 0, the inventory effect on stationary prices
    becomes negligible.

    Returns
    -------
    pd.DataFrame
        Table of stationary price deviations for small gamma values.
    """
    print("\n" + "="*70)
    print("STEP 4: Small-Gamma Limiting Behavior (Infinite-Horizon)")
    print("="*70)

    small_gammas = [0.5, 0.1, 0.01, 0.001]
    q_test = 5.0

    records = []
    for gamma in small_gammas:
        omega = omega_bound(gamma, SIGMA, QMAX)
        try:
            r_m = stationary_reservation_mid(S0, q_test, gamma, SIGMA, omega)
            deviation = abs(r_m - S0)
        except ValueError:
            r_m = np.nan
            deviation = np.nan
        records.append({
            "gamma": gamma,
            "omega": omega,
            "r_mid": r_m,
            "deviation_from_s": deviation,
        })
        print(f"  gamma={gamma:.4f}: omega={omega:.4f}, "
              f"r_mid={r_m:.6f}, |r-s|={deviation:.6f}")

    df = pd.DataFrame(records)
    df_valid = df.dropna()
    if len(df_valid) > 1:
        devs = df_valid["deviation_from_s"].values
        is_decreasing = all(devs[i] >= devs[i+1] for i in range(len(devs)-1))
        print(f"\n  Deviation decreases as gamma -> 0: {is_decreasing}")
    return df


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_stationary_prices(results: dict[float, pd.DataFrame]) -> None:
    """
    Plot stationary reservation ask, bid, and mid prices vs inventory q.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Stationary Reservation Prices vs Inventory (Infinite-Horizon)",
                 fontsize=13, fontweight="bold")

    for ax, gamma in zip(axes, GAMMAS):
        df = results[gamma].dropna().sort_values("q")
        ax.plot(df["q"], df["r_ask"], label="r̄^a (ask)", color="red",
                linewidth=2, marker="o", markersize=3)
        ax.plot(df["q"], df["r_bid"], label="r̄^b (bid)", color="blue",
                linewidth=2, marker="o", markersize=3)
        ax.plot(df["q"], df["r_mid"], label="r̄ (mid)", color="green",
                linewidth=2, linestyle="--", marker="s", markersize=3)
        ax.axhline(y=S0, color="black", linestyle=":", linewidth=1.5,
                   label="Mid-price s")
        ax.set_xlabel("Inventory q", fontsize=11)
        ax.set_ylabel("Stationary Reservation Price", fontsize=11)
        ax.set_title(f"γ = {gamma}", fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "stationary_prices_vs_q.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Saved: stationary_prices_vs_q.png")


def plot_stationary_spreads(results: dict[float, pd.DataFrame]) -> None:
    """
    Plot ask and bid spreads (distance from mid-price) vs inventory q.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Stationary Ask/Bid Spreads vs Inventory (Infinite-Horizon)",
                 fontsize=13, fontweight="bold")

    for ax, gamma in zip(axes, GAMMAS):
        df = results[gamma].dropna().sort_values("q")
        ax.plot(df["q"], df["ask_spread"], label="r̄^a - s (ask spread)",
                color="red", linewidth=2)
        ax.plot(df["q"], df["bid_spread"], label="s - r̄^b (bid spread)",
                color="blue", linewidth=2)
        ax.axhline(y=0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Inventory q", fontsize=11)
        ax.set_ylabel("Spread from Mid-Price", fontsize=11)
        ax.set_title(f"γ = {gamma}", fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "stationary_spreads_vs_q.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: stationary_spreads_vs_q.png")


def plot_gamma_comparison(results: dict[float, pd.DataFrame]) -> None:
    """
    Plot stationary mid reservation price vs inventory for all gamma values.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title("Stationary Average Reservation Price vs Inventory\n"
                 "(Infinite-Horizon, Multiple γ)", fontsize=12, fontweight="bold")

    colors = ["blue", "orange", "red"]
    for gamma, color in zip(GAMMAS, colors):
        df = results[gamma].dropna().sort_values("q")
        ax.plot(df["q"], df["r_mid"], label=f"γ={gamma}", color=color,
                linewidth=2, marker="o", markersize=3)

    ax.axhline(y=S0, color="black", linestyle="--", linewidth=1.5,
               label="Mid-price s")
    ax.set_xlabel("Inventory q", fontsize=11)
    ax.set_ylabel("r̄ (Stationary Average Reservation Price)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "stationary_mid_gamma_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: stationary_mid_gamma_comparison.png")


def plot_qmax_sensitivity(all_results: dict[float, dict[int, pd.DataFrame]]) -> None:
    """
    Plot stationary mid price vs inventory for different qmax values.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Sensitivity to qmax (Infinite-Horizon Stationary Prices)",
                 fontsize=13, fontweight="bold")

    qmax_values = [5, 10, 20]
    colors = ["blue", "orange", "red"]

    for ax, gamma in zip(axes, GAMMAS):
        for qmax, color in zip(qmax_values, colors):
            df = all_results[gamma][qmax].dropna().sort_values("q")
            ax.plot(df["q"], df["r_mid"], label=f"qmax={qmax}",
                    color=color, linewidth=2, marker="o", markersize=3)
        ax.axhline(y=S0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Inventory q", fontsize=11)
        ax.set_ylabel("r̄ (Stationary Mid Price)", fontsize=11)
        ax.set_title(f"γ = {gamma}", fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "qmax_sensitivity.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: qmax_sensitivity.png")


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results(admissibility_df: pd.DataFrame,
                 stationary_results: dict[float, pd.DataFrame],
                 gamma_df: pd.DataFrame) -> None:
    """Save all numerical results to CSV files."""
    admissibility_df.to_csv(
        os.path.join(RESULTS_DIR, "admissibility_check.csv"), index=False)
    for gamma, df in stationary_results.items():
        df.to_csv(
            os.path.join(RESULTS_DIR,
                         f"stationary_prices_gamma_{gamma}.csv"), index=False)
    gamma_df.to_csv(
        os.path.join(RESULTS_DIR, "infinite_horizon_small_gamma.csv"), index=False)
    print("\n  All CSV results saved to results/")


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def main() -> dict:
    """
    Run the complete infinite-horizon auxiliary reproduction experiment.

    Returns
    -------
    dict
        Dictionary of all experiment results.
    """
    print("\n" + "="*70)
    print("EXPERIMENT 3: Infinite-Horizon Auxiliary Reproduction")
    print("="*70)
    print(f"Parameters: sigma={SIGMA}, s={S0}, qmax={QMAX}")
    print(f"Gammas: {GAMMAS}")
    print(f"Inventory grid: {int(Q_GRID[0])} to {int(Q_GRID[-1])}")

    # Run all steps
    admissibility_df = run_admissibility_check()
    stationary_results = run_stationary_prices()
    qmax_results = run_qmax_sensitivity()
    gamma_df = run_small_gamma_limit()

    # Generate plots
    print("\n" + "="*70)
    print("Generating Plots")
    print("="*70)
    plot_stationary_prices(stationary_results)
    plot_stationary_spreads(stationary_results)
    plot_gamma_comparison(stationary_results)
    plot_qmax_sensitivity(qmax_results)

    # Save results
    save_results(admissibility_df, stationary_results, gamma_df)

    return {
        "admissibility": admissibility_df,
        "stationary_prices": stationary_results,
        "qmax_sensitivity": qmax_results,
        "small_gamma": gamma_df,
    }


if __name__ == "__main__":
    results = main()
    print("\n" + "="*70)
    print("Experiment 3 completed successfully.")
    print("="*70)
