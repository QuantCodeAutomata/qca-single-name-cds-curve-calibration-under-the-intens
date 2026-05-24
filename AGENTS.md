# Repository Knowledge Base: Intensity Gamma CDS Model

## Project Overview
Implementation of the Intensity Gamma (IG) model for portfolio credit derivatives.
The model uses multigamma business-time processes to generate correlated default times.

## Key Mathematical Formulas

### Interval Survival Probability (CORRECTED from paper Eq. 4.2)
```
q_{i,k} = exp(-a * c_{i,k} * Delta_k) * prod_ell (1 + c_{i,k}/lambda_ell)^(-gamma_ell * Delta_k)
```

### Log-Survival (for root solving)
```
log q_{i,k} = -a * c * Delta_k - sum_ell gamma_ell * Delta_k * log(1 + c/lambda_ell)
```

### Derivative of log-survival w.r.t. c
```
d/dc [log q] = -a * Delta_k - sum_ell gamma_ell * Delta_k / (lambda_ell + c)
```

## Known Paper Typos
1. **Eq. (4.2) drift term**: Paper prints `exp(-a*Delta_k)` but should be `exp(-a*c_{i,k}*Delta_k)`
2. **Gamma variance**: Paper states `gamma/lambda` but correct formula is `gamma/lambda^2`

## Module Structure
- `src/intensity_gamma.py`: Core model formulas (survival, log-survival, derivatives)
- `src/calibration.py`: Newton-Raphson + Brent root solver for c_{i,k}
- `src/simulation.py`: Monte Carlo gamma process and default time simulation
- `src/tranche_pricing.py`: Tranche premium/protection leg pricing
- `src/base_correlation.py`: Gaussian copula base correlation inversion
- `data/synthetic_data.py`: Synthetic CDS data generation for testing

## Parameter Conventions
- `a`: drift coefficient, fixed to 1 to remove scale redundancy
- `gamma_ell`: shape parameter of gamma component ell
- `lambda_ell`: rate parameter of gamma component ell
- `c_{i,k}`: piecewise-constant intensity per unit business time for name i, interval k
- `Delta_k = t_k - t_{k-1}`: interval length in years

## Data Schema
- Survival curves: dict mapping name -> array of (maturity, survival_prob) pairs
- Calibrated intensities: dict mapping name -> array of c_{i,k} values
- Tranche specs: list of (attachment, detachment) tuples

## Testing Notes
- Use seed=42 for all Monte Carlo tests
- Analytic calibration error should be < 1e-8
- MC survival error should be within 3 sigma of sampling error
- Default n_paths=50000 for production, 5000 for tests

## Experiment Results Location
All results saved to `results/` directory with plots as PNG and metrics in RESULTS.md
