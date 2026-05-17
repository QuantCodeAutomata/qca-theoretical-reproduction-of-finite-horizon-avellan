# Theoretical Reproduction of Finite-Horizon Avellaneda-Stoikov Market-Making Model

This repository reproduces the theoretical results from the Avellaneda-Stoikov (2008) market-making paper, focusing on:

- **Experiment 1 (exp_1)**: Finite-horizon theoretical results including frozen-inventory value function, HJB reduction, reservation prices, and approximate optimal quotes under exponential execution intensities.
- **Experiment 3 (exp_3)**: Infinite-horizon auxiliary results with discounted exponential utility, stationary reservation prices, and admissibility conditions.

## Repository Structure

```
repo/
├── data/               # No empirical data required (theoretical experiments)
├── src/
│   ├── theoretical_model.py      # Finite-horizon AS model (exp_1)
│   └── infinite_horizon_aux.py   # Infinite-horizon auxiliary model (exp_3)
├── exp/
│   ├── reproduce_theory.py           # Experiment 1 runner
│   └── reproduce_infinite_horizon.py # Experiment 3 runner
├── tests/
│   ├── test_theoretical_model.py     # Tests for exp_1
│   └── test_infinite_horizon_aux.py  # Tests for exp_3
├── results/
│   ├── RESULTS.md                    # Summary of findings
│   └── *.png, *.csv                  # Plots and numerical tables
└── README.md
```

## Model Description

### Finite-Horizon Model (exp_1)

The Avellaneda-Stoikov model considers a market maker with:
- Mid-price dynamics: `dS_t = σ dW_t` (driftless Brownian motion)
- Exponential utility: `U(W) = -exp(-γW)`
- Horizon `T`, risk aversion `γ`, volatility `σ`

**Key formulas:**

Frozen-inventory value function:
```
v(x,s,q,t) = -exp(-γx) · exp(-γqs) · exp(γ²q²σ²(T-t)/2)
```

Reservation prices:
```
r^a(s,q,t) = s + ((1-2q)/2) · γσ²(T-t)
r^b(s,q,t) = s + ((-1-2q)/2) · γσ²(T-t)
r(s,q,t)   = s - q · γσ²(T-t)
```

Optimal quote distances (exponential intensity λ(δ) = A·exp(-kδ)):
```
δ^a = ((1-2q)/2) · γσ²(T-t) + (1/γ)·ln(1+γ/k)
δ^b = ((1+2q)/2) · γσ²(T-t) + (1/γ)·ln(1+γ/k)
```

Table-matching spread: `(2/γ)·ln(1+γ/k)`

### Infinite-Horizon Model (exp_3)

Stationary reservation prices under discounted exponential utility:
```
r̄^a(s,q) = s + (1/γ)·ln(1 + (1-2q)γ²σ² / (2ω - γ²q²σ²))
r̄^b(s,q) = s + (1/γ)·ln(1 + (-1-2q)γ²σ² / (2ω - γ²q²σ²))
```

Admissibility condition: `ω > (1/2)γ²σ²q²`

Suggested omega: `ω = (1/2)γ²σ²(q_max+1)²`

## Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| T | 1.0 | Horizon |
| σ | 2.0 | Mid-price volatility |
| s | 100.0 | Reference mid-price |
| γ | {0.01, 0.1, 0.5} | Risk aversion |
| A | 140.0 | Intensity baseline |
| k | 1.5 | Intensity decay rate |
| q | {-10,...,10} | Inventory grid |

## Installation

```bash
pip install numpy pandas scipy sympy matplotlib
```

## Usage

### Run Experiments

```bash
# Experiment 1: Finite-horizon theoretical reproduction
python exp/reproduce_theory.py

# Experiment 3: Infinite-horizon auxiliary reproduction
python exp/reproduce_infinite_horizon.py
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## Key Results

### Spread Table Verification (k=1.5)

| γ | (2/γ)·ln(1+γ/k) | Expected |
|---|-----------------|----------|
| 0.01 | 1.3289 | ≈1.33 |
| 0.1  | 1.2908 | ≈1.29 |
| 0.5  | 1.1507 | ≈1.15 |

### Comparative Statics

- Reservation mid price `r` decreases linearly with inventory `q`
- For `q > 0`: `r < s` (market maker wants to sell)
- For `q < 0`: `r > s` (market maker wants to buy)
- As `t → T`: `r → s` (convergence to mid-price at maturity)
- As `γ → 0`: inventory effect vanishes

See `results/RESULTS.md` for detailed numerical findings.

## Implementation Notes

All formulas are implemented from scratch as custom implementations (no specialist market-microstructure library covers this specific model). SymPy is used for symbolic verification of the algebraic identities.

- `src/theoretical_model.py`: Pure functions for all finite-horizon formulas
- `src/infinite_horizon_aux.py`: Pure functions for stationary reservation prices
- Symbolic verification via `sympy.solve()` and `sympy.simplify()`
- Monte Carlo verification of the frozen-inventory value function
