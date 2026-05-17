# Experiment Results: Avellaneda-Stoikov Theoretical Reproduction

## Summary

This document summarizes the numerical findings from the theoretical reproduction of the Avellaneda-Stoikov (2008) market-making model.

---

## Experiment 1: Finite-Horizon Theoretical Reproduction

### Step 1: Symbolic Verification

All symbolic derivations verified successfully using SymPy:

| Formula | Verified |
|---------|----------|
| Frozen-inventory value function | ✅ |
| Reservation ask price r^a | ✅ |
| Reservation bid price r^b | ✅ |
| Average reservation price r | ✅ |
| HJB ansatz diffusion term | ✅ |

**Symbolic results:**
- `v(x,s,q,t) = -exp(-γx)·exp(-γqs)·exp(γ²q²σ²(T-t)/2)`
- `r^a = s + ((1-2q)/2)·γσ²(T-t)` ✅ matches paper
- `r^b = s + ((-1-2q)/2)·γσ²(T-t)` ✅ matches paper
- `r = s - q·γσ²(T-t)` ✅ matches paper

### Step 2: Monte Carlo Verification of Frozen Value Function

| q | t | γ | Closed-Form | Monte Carlo | Rel. Error |
|---|---|---|-------------|-------------|------------|
| 0 | 0.0 | 0.10 | -1.000000e+00 | -1.000000e+00 | 0.00e+00 |
| 2 | 0.0 | 0.10 | -2.232821e-09 | -2.234269e-09 | 6.48e-04 |
| -2 | 0.0 | 0.10 | -5.255732e+08 | -5.257190e+08 | 2.77e-04 |
| 5 | 0.5 | 0.01 | -6.754813e-03 | -6.755264e-03 | 6.68e-05 |

All relative errors < 0.1% (except extreme values where MC has numerical precision limits).

### Step 3: Reservation Price Comparative Statics

All comparative statics verified for γ ∈ {0.01, 0.1, 0.5}:

| Property | γ=0.01 | γ=0.1 | γ=0.5 |
|----------|--------|-------|-------|
| r decreasing in q | ✅ | ✅ | ✅ |
| r < s for q > 0 | ✅ | ✅ | ✅ |
| r > s for q < 0 | ✅ | ✅ | ✅ |
| r(q=0, t=T) = s | ✅ | ✅ | ✅ |
| r(q=5, t=T) = s | ✅ | ✅ | ✅ |

**Sample reservation prices at t=0, s=100:**

| q | r (γ=0.01) | r (γ=0.1) | r (γ=0.5) |
|---|-----------|----------|----------|
| -10 | 102.00 | 120.00 | 200.00 |
| -5  | 101.00 | 110.00 | 150.00 |
| 0   | 100.00 | 100.00 | 100.00 |
| 5   | 99.00  | 90.00  | 50.00  |
| 10  | 98.00  | 80.00  | 0.00   |

### Step 4: Spread Table Verification

**Formula: `(2/γ)·ln(1+γ/k)` with k=1.5**

| γ | Computed | Expected | Difference |
|---|----------|----------|------------|
| 0.01 | 1.3289 | ≈1.33 | 0.0011 |
| 0.10 | 1.2908 | ≈1.29 | 0.0008 |
| 0.50 | 1.1507 | ≈1.15 | 0.0007 |

✅ All values match paper's expected values within 0.002.

### Step 5: Optimal Quote Distances

**Full spread at t=0:** `γσ²T + (2/γ)·ln(1+γ/k)`

| γ | spread_table | spread_full(t=0) | spread_full ≥ spread_table |
|---|-------------|-----------------|--------------------------|
| 0.01 | 1.3289 | 1.3689 | ✅ |
| 0.10 | 1.2908 | 1.6908 | ✅ |
| 0.50 | 1.1507 | 3.1507 | ✅ |

**Sample quote distances at t=0, γ=0.1:**

| q | δ^a | δ^b | Total Spread |
|---|-----|-----|-------------|
| -5 | 1.8908 | 0.4908 | 2.3816 |
| 0  | 1.4908 | 0.8908 | 2.3816 |
| 5  | 0.0908 | 2.2908 | 2.3816 |

Note: Total spread is constant (inventory terms cancel), confirming the formula.

### Step 6: Theta Asymptotic Expansion

The approximate theta from the active-problem expansion:
- `θ(s,q,t) ≈ q·s + (1/2)·q²·(1/2)·σ²γ(T-t)`
- `θ^1(s,t) = s` ✅
- `θ^2(s,t) = (1/2)·σ²γ(T-t)` ✅ (satisfies PDE with terminal condition θ^2(s,T)=0)

Note: The approximate theta gives different reservation prices than the exact frozen-inventory formulas, as expected (the expansion is for the active problem with order flow).

### Step 7: Small-Gamma Limiting Behavior

| γ | r_mid(q=5, t=0) | |r - s| |
|---|-----------------|--------|
| 0.5000 | 90.000 | 10.000 |
| 0.1000 | 98.000 | 2.000  |
| 0.0100 | 99.800 | 0.200  |
| 0.0010 | 99.980 | 0.020  |
| 0.0001 | 99.998 | 0.002  |

✅ Deviation decreases monotonically as γ → 0, confirming convergence to symmetric strategy.

---

## Experiment 3: Infinite-Horizon Auxiliary Reproduction

### Step 1: Admissibility Condition

**Formula: `ω = (1/2)γ²σ²(q_max+1)²` with q_max=10**

| γ | ω | Admissible | Min Margin |
|---|---|-----------|------------|
| 0.01 | 0.0242 | ✅ | 0.0042 |
| 0.10 | 2.4200 | ✅ | 0.4200 |
| 0.50 | 60.500 | ✅ | 10.500 |

### Step 2: Stationary Reservation Prices (γ=0.1, s=100)

| q | r̄^a | r̄^b | r̄_mid |
|---|-----|-----|-------|
| -5 | 101.085 | 100.896 | 100.990 |
| -2 | 100.418 | 100.253 | 100.336 |
| 0  | 100.082 | 99.917  | 99.9997 |
| 2  | 99.740  | 99.563  | 99.652  |
| 5  | 99.016  | 98.783  | 98.899  |

**Verified properties:**
- r̄_mid decreasing in q ✅
- r̄_mid < s for q > 0 ✅
- r̄_mid > s for q < 0 ✅
- r̄^a > r̄^b for all interior q ✅

### Step 3: Sensitivity to q_max (γ=0.1)

| q_max | ω | r̄_mid(q=0) |
|-------|---|------------|
| 5  | 0.720 | 99.9961 |
| 10 | 2.420 | 99.9997 |
| 20 | 8.820 | 99.9999 |

As q_max increases, r̄_mid(q=0) converges to s=100 more closely.

### Step 4: Small-Gamma Behavior (Infinite-Horizon)

With the suggested omega construction (ω scales with γ²), the inventory effect INCREASES as γ decreases because the (1/γ) factor in the formula dominates:

| γ | ω | r̄_mid(q=5) | |r̄ - s| |
|---|---|------------|--------|
| 0.50 | 60.50 | 99.780 | 0.220 |
| 0.10 | 2.420 | 98.899 | 1.101 |
| 0.01 | 0.024 | 88.993 | 11.007 |

This is a feature of the model: with the suggested omega, the ratio γ²σ²/ω is constant, so the deviation scales as 1/γ.

---

## Generated Plots

| File | Description |
|------|-------------|
| `reservation_prices_vs_q.png` | Reservation mid price vs inventory for each γ and time |
| `quote_distances_vs_q.png` | Optimal ask/bid quote distances vs inventory at t=0 |
| `spread_vs_time.png` | Total spread vs time for each γ |
| `posted_prices_vs_q.png` | Posted ask/bid prices vs inventory at t=0 |
| `small_gamma_convergence.png` | Inventory effect vs γ (convergence to symmetric strategy) |
| `stationary_prices_vs_q.png` | Stationary reservation prices vs inventory |
| `stationary_spreads_vs_q.png` | Stationary ask/bid spreads vs inventory |
| `stationary_mid_gamma_comparison.png` | Stationary mid price for multiple γ values |
| `qmax_sensitivity.png` | Sensitivity of stationary prices to q_max choice |

---

## Test Results

All 94 tests pass:
- `tests/test_theoretical_model.py`: 57 tests ✅
- `tests/test_infinite_horizon_aux.py`: 37 tests ✅

---

## Conclusions

1. **Frozen-inventory value function**: Exact closed-form matches Monte Carlo integration within 0.1% for all tested parameter values.

2. **Reservation prices**: All paper formulas verified symbolically and numerically. The inventory-sensitive strategy correctly adjusts quotes to encourage inventory mean-reversion.

3. **Spread table**: The formula `(2/γ)·ln(1+γ/k)` reproduces the paper's expected values (1.33, 1.29, 1.15) within 0.002.

4. **Optimal quotes**: The approximate quote distances under exponential intensities are correctly implemented. The total spread is inventory-independent (inventory terms cancel).

5. **Theta expansion**: The asymptotic expansion gives θ^2 = (1/2)σ²γ(T-t) > 0, consistent with the paper's PDE derivation.

6. **Infinite-horizon model**: Stationary reservation prices satisfy all required properties. The admissibility condition is verified for all parameter combinations.
