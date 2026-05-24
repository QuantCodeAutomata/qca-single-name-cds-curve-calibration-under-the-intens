# Intensity Gamma Model: Single-Name CDS Curve Calibration and Tranche Pricing

## Overview

This repository implements the **Intensity Gamma** (IG) model for portfolio credit derivatives,
following the methodology described in the paper on multigamma business-time processes for
CDO tranche pricing. The model uses a common business-time process driven by gamma subordinators
to generate correlated default times across a credit portfolio.

## Model Description

The common business-time process is:

```
I_t = a*t + sum_{ell=1}^{n} G_t^{(ell)}
```

where each `G_t^{(ell)}` is a gamma process with parameters `(gamma_ell, lambda_ell)`.

For each name `i`, the default intensity per unit business time is piecewise-constant:
`c_i(t) = c_{i,k}` on interval `(t_{k-1}, t_k]`.

The interval survival probability is:

```
q_{i,k} = exp(-a * c_{i,k} * Delta_k) * prod_ell (1 + c_{i,k}/lambda_ell)^(-gamma_ell * Delta_k)
```

**Note on Equation (4.2) typo**: The paper prints `exp(-a * Delta_k)` without the `c_{i,k}` factor,
which is inconsistent with the stated process definition. This implementation uses the corrected
form `exp(-a * c_{i,k} * Delta_k)`.

## Repository Structure

```
repo/
├── data/                   # Data loading and storage
│   ├── load_data.py        # Massive API data loader
│   └── synthetic_data.py   # Synthetic CDS data generator
├── src/                    # Core implementation
│   ├── intensity_gamma.py  # Core IG model formulas
│   ├── calibration.py      # Single-name calibration routines
│   ├── simulation.py       # Monte Carlo simulation engine
│   ├── tranche_pricing.py  # Tranche premium/protection pricing
│   └── base_correlation.py # Gaussian copula base correlation
├── exp/                    # Experiment scripts
│   ├── exp1_single_name.py # Exp 1: Single-name calibration
│   ├── exp2_tranche_smile.py # Exp 2: 5Y tranche smile
│   ├── exp3_maturity_sweep.py # Exp 3: Maturity sweep
│   ├── exp4_robustness.py  # Exp 4: Robustness across regimes
│   └── exp5_bespoke.py     # Exp 5: Non-standard tranches
├── tests/                  # pytest tests
│   ├── test_intensity_gamma.py
│   ├── test_calibration.py
│   ├── test_simulation.py
│   ├── test_tranche_pricing.py
│   └── test_base_correlation.py
├── results/                # Outputs
│   └── RESULTS.md          # Summary of findings
├── AGENTS.md               # Repository knowledge base
└── README.md
```

## Experiments

| Exp | Title | Key Finding |
|-----|-------|-------------|
| 1 | Single-Name CDS Calibration | Exact node matching via scalar root solve |
| 2 | 5Y Tranche Smile | Two-gamma outperforms one-gamma |
| 3 | Maturity Sweep | Implied correlation declines with maturity |
| 4 | Robustness | Two-gamma robust across IG regimes |
| 5 | Bespoke Baskets | Consistent pricing under fixed dependence |

## Setup

```bash
pip install -r requirements.txt
```

## Environment Variables

```bash
export MASSIVE_TOKEN=your_api_key_here
```

## Running Experiments

```bash
# Run all experiments
python exp/exp1_single_name.py
python exp/exp2_tranche_smile.py
python exp/exp3_maturity_sweep.py
python exp/exp4_robustness.py
python exp/exp5_bespoke.py

# Run tests
pytest tests/ -v
```

## Key Implementation Notes

1. **Equation (4.2) Typo**: The paper's printed drift term `exp(-a*Delta_k)` omits `c_{i,k}`.
   The corrected form `exp(-a*c_{i,k}*Delta_k)` is implemented and both forms are compared.

2. **Gamma Variance Typo**: The paper states variance `gamma/lambda` but the correct formula
   for a Gamma(gamma*t, lambda) process is variance `gamma*t/lambda^2`.

3. **Root Solving**: Newton-Raphson with analytic derivative, fallback to Brent's method.

4. **Monte Carlo**: Gamma increments simulated via numpy, default times via exponential thresholds.
