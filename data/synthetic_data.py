"""
Synthetic CDS data generator for the Intensity Gamma model experiments.

Generates realistic synthetic CDS survival curves and tranche market data
for testing and demonstration purposes when real market data is unavailable.

The synthetic data is calibrated to be consistent with typical investment-grade
CDX/iTraxx index parameters circa 2004-2006.

# Custom — Context7 found no library equivalent
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Standard CDX/iTraxx tranche structures
CDX_IG_TRANCHES = [
    (0.00, 0.03),   # Equity: 0-3%
    (0.03, 0.07),   # Junior mezzanine: 3-7%
    (0.07, 0.10),   # Mezzanine: 7-10%
    (0.10, 0.15),   # Senior mezzanine: 10-15%
    (0.15, 0.30),   # Senior: 15-30%
]

ITRAXX_TRANCHES = [
    (0.00, 0.03),   # Equity: 0-3%
    (0.03, 0.06),   # Junior mezzanine: 3-6%
    (0.06, 0.09),   # Mezzanine: 6-9%
    (0.09, 0.12),   # Senior mezzanine: 9-12%
    (0.12, 0.22),   # Senior: 12-22%
]

# Standard CDS maturity nodes in years
STANDARD_NODES = np.array([0.0, 1.0, 3.0, 5.0, 7.0, 10.0])


def generate_flat_hazard_survival(
    hazard_rate: float,
    nodes: np.ndarray,
) -> np.ndarray:
    """
    Generate survival curve from flat hazard rate.

    S(t) = exp(-h * t)

    Parameters
    ----------
    hazard_rate : float
        Constant hazard rate (annualized).
    nodes : np.ndarray
        Time nodes. Shape (K+1,).

    Returns
    -------
    np.ndarray
        Survival probabilities at nodes. Shape (K+1,).
    """
    return np.exp(-hazard_rate * nodes)


def generate_upward_sloping_survival(
    base_hazard: float,
    slope: float,
    nodes: np.ndarray,
) -> np.ndarray:
    """
    Generate survival curve with upward-sloping hazard rate.

    h(t) = base_hazard + slope * t
    S(t) = exp(-base_hazard * t - slope * t^2 / 2)

    Parameters
    ----------
    base_hazard : float
        Initial hazard rate.
    slope : float
        Slope of hazard rate term structure.
    nodes : np.ndarray
        Time nodes. Shape (K+1,).

    Returns
    -------
    np.ndarray
        Survival probabilities at nodes. Shape (K+1,).
    """
    log_s = -base_hazard * nodes - 0.5 * slope * nodes ** 2
    return np.exp(log_s)


def generate_ig_portfolio_survival_curves(
    n_names: int = 125,
    nodes: Optional[np.ndarray] = None,
    seed: int = 42,
    regime: str = "pre_may2005_ig",
) -> Dict[str, np.ndarray]:
    """
    Generate synthetic survival curves for an investment-grade portfolio.

    Parameters
    ----------
    n_names : int
        Number of names in portfolio.
    nodes : np.ndarray, optional
        Time nodes. Defaults to [0, 1, 3, 5, 7, 10].
    seed : int
        Random seed.
    regime : str
        Market regime: 'pre_may2005_ig', 'post_may2005_ig', 'post_may2005_hy'.

    Returns
    -------
    dict
        Mapping from name to survival probabilities at nodes.
    """
    if nodes is None:
        nodes = STANDARD_NODES

    rng = np.random.default_rng(seed)

    # Regime-specific parameters
    regime_params = {
        "pre_may2005_ig": {
            "mean_hazard": 0.008,
            "std_hazard": 0.004,
            "mean_slope": 0.001,
            "std_slope": 0.0005,
        },
        "post_may2005_ig": {
            "mean_hazard": 0.012,
            "std_hazard": 0.006,
            "mean_slope": 0.0015,
            "std_slope": 0.0008,
        },
        "post_may2005_hy": {
            "mean_hazard": 0.04,
            "std_hazard": 0.02,
            "mean_slope": 0.003,
            "std_slope": 0.002,
        },
    }

    params = regime_params.get(regime, regime_params["pre_may2005_ig"])

    survival_curves = {}
    for i in range(n_names):
        name = f"Name_{i+1:03d}"
        # Draw hazard rate parameters
        h = max(rng.normal(params["mean_hazard"], params["std_hazard"]), 0.001)
        s = max(rng.normal(params["mean_slope"], params["std_slope"]), 0.0)

        survivals = generate_upward_sloping_survival(h, s, nodes)
        # Ensure strictly decreasing and positive
        survivals = np.maximum(survivals, 1e-6)
        survivals[0] = 1.0
        survival_curves[name] = survivals

    return survival_curves


def generate_discount_factors(
    nodes: np.ndarray,
    flat_rate: float = 0.05,
) -> np.ndarray:
    """
    Generate discount factors from a flat interest rate curve.

    P(t) = exp(-r * t)

    Parameters
    ----------
    nodes : np.ndarray
        Time nodes. Shape (K+1,).
    flat_rate : float
        Flat risk-free rate.

    Returns
    -------
    np.ndarray
        Discount factors at nodes. Shape (K+1,).
    """
    return np.exp(-flat_rate * nodes)


def generate_synthetic_tranche_prices(
    portfolio_survival_curves: Dict[str, np.ndarray],
    nodes: np.ndarray,
    discount_factors: np.ndarray,
    tranches: List[Tuple[float, float]],
    params_ig: "MultigammaParams",  # type: ignore
    recovery: float = 0.40,
    n_paths: int = 50000,
    seed: int = 42,
) -> List[dict]:
    """
    Generate synthetic tranche prices using the IG model.

    This is used to create 'market' data for testing the calibration pipeline.

    Parameters
    ----------
    portfolio_survival_curves : dict
        Survival curves for all names.
    nodes : np.ndarray
        Time nodes.
    discount_factors : np.ndarray
        Discount factors.
    tranches : list of (attachment, detachment) tuples
        Tranche specifications.
    params_ig : MultigammaParams
        True IG model parameters (used to generate synthetic market).
    recovery : float
        Recovery rate.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    list of dict
        Synthetic tranche market prices.
    """
    from src.calibration import calibrate_portfolio
    from src.simulation import simulate_gamma_increments, simulate_portfolio_loss
    from src.tranche_pricing import TrancheSpec, price_all_tranches

    # Calibrate single-name intensities
    calib_results = calibrate_portfolio(
        portfolio_survival_curves, nodes, params_ig
    )

    names = list(calib_results.keys())
    n_names = len(names)
    K = len(nodes) - 1

    c_matrix = np.array([calib_results[n].c_vec for n in names])
    recovery_rates = np.full(n_names, recovery)
    weights = np.full(n_names, 1.0 / n_names)

    rng = np.random.default_rng(seed)
    delta_I = simulate_gamma_increments(n_paths, nodes, params_ig, rng)
    _, portfolio_loss = simulate_portfolio_loss(
        delta_I, c_matrix, nodes, recovery_rates, weights, rng
    )

    tranche_specs = [
        TrancheSpec(a, d, f"{a*100:.0f}-{d*100:.0f}%")
        for a, d in tranches
    ]

    return price_all_tranches(portfolio_loss, nodes, discount_factors, tranche_specs)


def get_cdx_ig_snapshot(
    n_names: int = 125,
    maturity: float = 5.0,
    nodes: Optional[np.ndarray] = None,
    seed: int = 42,
    regime: str = "pre_may2005_ig",
) -> dict:
    """
    Get a complete synthetic CDX IG snapshot for experiments.

    Parameters
    ----------
    n_names : int
        Number of names.
    maturity : float
        Target maturity in years.
    nodes : np.ndarray, optional
        Time nodes.
    seed : int
        Random seed.
    regime : str
        Market regime.

    Returns
    -------
    dict
        Complete snapshot with survival curves, discount factors, and metadata.
    """
    if nodes is None:
        # Use nodes up to maturity
        if maturity <= 5.0:
            nodes = np.array([0.0, 1.0, 3.0, 5.0])
        else:
            nodes = np.array([0.0, 1.0, 3.0, 5.0, 7.0, 10.0])

    survival_curves = generate_ig_portfolio_survival_curves(
        n_names=n_names, nodes=nodes, seed=seed, regime=regime
    )
    discount_factors = generate_discount_factors(nodes, flat_rate=0.05)
    recovery_rates = np.full(n_names, 0.40)
    weights = np.full(n_names, 1.0 / n_names)

    # Average default probability at maturity
    maturity_idx = np.searchsorted(nodes, maturity)
    if maturity_idx >= len(nodes):
        maturity_idx = len(nodes) - 1

    avg_survival = np.mean([
        s[maturity_idx] for s in survival_curves.values()
    ])
    avg_default_prob = 1.0 - avg_survival

    return {
        "survival_curves": survival_curves,
        "nodes": nodes,
        "discount_factors": discount_factors,
        "recovery_rates": recovery_rates,
        "weights": weights,
        "n_names": n_names,
        "maturity": maturity,
        "regime": regime,
        "avg_default_prob": avg_default_prob,
        "avg_recovery": 0.40,
        "tranches": CDX_IG_TRANCHES,
        "date": "2004-03-01" if regime == "pre_may2005_ig" else "2005-09-01",
        "index": "CDX.NA.IG",
    }


def get_itraxx_snapshot(
    n_names: int = 125,
    nodes: Optional[np.ndarray] = None,
    seed: int = 123,
    regime: str = "pre_may2005_ig",
) -> dict:
    """
    Get a complete synthetic iTraxx Europe snapshot.

    Parameters
    ----------
    n_names : int
        Number of names.
    nodes : np.ndarray, optional
        Time nodes.
    seed : int
        Random seed.
    regime : str
        Market regime.

    Returns
    -------
    dict
        Complete snapshot.
    """
    if nodes is None:
        nodes = np.array([0.0, 1.0, 3.0, 5.0])

    survival_curves = generate_ig_portfolio_survival_curves(
        n_names=n_names, nodes=nodes, seed=seed, regime=regime
    )
    discount_factors = generate_discount_factors(nodes, flat_rate=0.04)
    recovery_rates = np.full(n_names, 0.40)
    weights = np.full(n_names, 1.0 / n_names)

    return {
        "survival_curves": survival_curves,
        "nodes": nodes,
        "discount_factors": discount_factors,
        "recovery_rates": recovery_rates,
        "weights": weights,
        "n_names": n_names,
        "maturity": 5.0,
        "regime": regime,
        "avg_recovery": 0.40,
        "tranches": ITRAXX_TRANCHES,
        "date": "2004-06-01" if regime == "pre_may2005_ig" else "2005-10-01",
        "index": "iTraxx.Europe",
    }
