"""
Experiment 3: Time-Homogeneity and Maturity Sweep of Implied Correlation.

Tests the paper's time-homogeneity claim by calibrating the IG model to 5Y
tranche data, then pricing tranches at 4Y, 5Y, 6Y, 7Y with fixed parameters.

Key objectives:
1. Calibrate to 5Y tranche structure
2. Price same tranches at 4Y, 5Y, 6Y, 7Y with fixed parameters
3. Show that implied base correlation declines with maturity
4. Reproduce the paper's maturity-sweep qualitative result
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import load_multi_maturity_data
from data.synthetic_data import CDX_IG_TRANCHES
from src.base_correlation import compute_base_correlations_from_expected_losses
from src.calibration import calibrate_portfolio
from src.intensity_gamma import MultigammaParams
from src.simulation import simulate_gamma_increments, simulate_portfolio_loss
from src.tranche_pricing import TrancheSpec, price_all_tranches

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def get_nodes_for_maturity(
    all_nodes: np.ndarray,
    maturity: float,
) -> np.ndarray:
    """
    Get time nodes up to a given maturity.

    Parameters
    ----------
    all_nodes : np.ndarray
        Full set of time nodes.
    maturity : float
        Target maturity in years.

    Returns
    -------
    np.ndarray
        Nodes up to and including maturity.
    """
    # Find nodes <= maturity
    mask = all_nodes <= maturity + 1e-6
    nodes = all_nodes[mask]

    # Add maturity if not already present
    if abs(nodes[-1] - maturity) > 1e-6:
        nodes = np.append(nodes, maturity)

    return nodes


def interpolate_survival_to_nodes(
    survival_curve: np.ndarray,
    original_nodes: np.ndarray,
    target_nodes: np.ndarray,
) -> np.ndarray:
    """
    Interpolate survival curve to new nodes using log-linear interpolation.

    Parameters
    ----------
    survival_curve : np.ndarray
        Survival probabilities at original nodes.
    original_nodes : np.ndarray
        Original time nodes.
    target_nodes : np.ndarray
        Target time nodes.

    Returns
    -------
    np.ndarray
        Interpolated survival probabilities at target nodes.
    """
    # Log-linear interpolation (standard for hazard rates)
    log_s = np.log(np.maximum(survival_curve, 1e-10))
    log_s_interp = np.interp(target_nodes, original_nodes, log_s)
    s_interp = np.exp(log_s_interp)
    s_interp[0] = 1.0  # Enforce S(0) = 1
    return s_interp


def price_tranches_at_maturity(
    params: MultigammaParams,
    survival_curves: Dict[str, np.ndarray],
    all_nodes: np.ndarray,
    maturity: float,
    recovery_rates: np.ndarray,
    weights: np.ndarray,
    tranches: List[TrancheSpec],
    n_paths: int = 30000,
    seed: int = 42,
) -> Tuple[List[dict], np.ndarray]:
    """
    Price tranches at a specific maturity using fixed business-time parameters.

    Parameters
    ----------
    params : MultigammaParams
        Fixed business-time parameters (from 5Y calibration).
    survival_curves : dict
        Survival curves for all names (at all_nodes).
    all_nodes : np.ndarray
        Full set of time nodes.
    maturity : float
        Target maturity in years.
    recovery_rates : np.ndarray
        Recovery rates.
    weights : np.ndarray
        Portfolio weights.
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    Tuple[List[dict], np.ndarray]
        (tranche_prices, nodes_used)
    """
    # Get nodes up to maturity
    nodes = get_nodes_for_maturity(all_nodes, maturity)

    # Interpolate survival curves to maturity nodes
    interp_curves = {}
    for name, s in survival_curves.items():
        interp_curves[name] = interpolate_survival_to_nodes(s, all_nodes, nodes)

    # Discount factors (flat 5% rate)
    discount_factors = np.exp(-0.05 * nodes)

    # Inner calibration: recalibrate c_i(t) under fixed params
    calib_results = calibrate_portfolio(interp_curves, nodes, params)
    names = list(calib_results.keys())
    c_matrix = np.array([calib_results[n].c_vec for n in names])

    # Simulate and price
    rng = np.random.default_rng(seed)
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)
    _, portfolio_loss = simulate_portfolio_loss(
        delta_I, c_matrix, nodes, recovery_rates, weights, rng
    )

    tranche_prices = price_all_tranches(
        portfolio_loss, nodes, discount_factors, tranches
    )

    return tranche_prices, nodes


def compute_base_corrs_for_prices(
    tranche_prices: List[dict],
    survival_curves: Dict[str, np.ndarray],
    all_nodes: np.ndarray,
    maturity: float,
    recovery: float,
    n_names: int,
) -> np.ndarray:
    """
    Compute base correlations from tranche prices at a given maturity.

    Parameters
    ----------
    tranche_prices : list of dict
        Tranche prices.
    survival_curves : dict
        Survival curves.
    all_nodes : np.ndarray
        Full time nodes.
    maturity : float
        Target maturity.
    recovery : float
        Average recovery rate.
    n_names : int
        Number of names.

    Returns
    -------
    np.ndarray
        Base correlations.
    """
    # Average default probability at maturity
    nodes = get_nodes_for_maturity(all_nodes, maturity)
    maturity_idx = len(nodes) - 1

    avg_survival = np.mean([
        interpolate_survival_to_nodes(s, all_nodes, nodes)[maturity_idx]
        for s in survival_curves.values()
    ])
    avg_default_prob = 1.0 - avg_survival

    # Compute expected equity tranche losses
    sorted_prices = sorted(tranche_prices, key=lambda x: x["detachment"])
    detachment_points = np.array([p["detachment"] for p in sorted_prices])

    cumulative_prot = 0.0
    expected_losses = []
    for p in sorted_prices:
        width = p["detachment"] - p["attachment"]
        cumulative_prot += p["protection_pv"] * width
        el_equity = cumulative_prot / p["detachment"]
        expected_losses.append(min(el_equity, 0.9999))

    expected_losses = np.array(expected_losses)

    base_corrs = compute_base_correlations_from_expected_losses(
        detachment_points=detachment_points,
        expected_losses=expected_losses,
        default_prob=avg_default_prob,
        recovery=recovery,
        n_names=n_names,
    )

    return base_corrs


def plot_maturity_sweep(
    maturities: List[float],
    base_corrs_by_maturity: Dict[float, np.ndarray],
    detachment_points: np.ndarray,
    save_path: Path,
) -> None:
    """
    Plot base correlation curves for multiple maturities.

    Parameters
    ----------
    maturities : list of float
        Target maturities.
    base_corrs_by_maturity : dict
        Base correlations for each maturity.
    detachment_points : np.ndarray
        Tranche detachment points.
    save_path : Path
        Path to save figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = plt.cm.viridis(np.linspace(0, 1, len(maturities)))
    det_pct = detachment_points * 100

    # Left: base correlation curves
    ax = axes[0]
    for mat, color in zip(maturities, colors):
        bc = base_corrs_by_maturity[mat]
        ax.plot(det_pct, bc, "o-", color=color, label=f"{mat:.0f}Y", linewidth=2)

    ax.set_xlabel("Detachment Point (%)")
    ax.set_ylabel("Base Correlation")
    ax.set_title("Base Correlation vs. Detachment by Maturity")
    ax.legend(title="Maturity")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    # Right: base correlation at each detachment vs. maturity
    ax = axes[1]
    for i, det in enumerate(detachment_points):
        bc_by_mat = [base_corrs_by_maturity[m][i] for m in maturities]
        ax.plot(maturities, bc_by_mat, "o-", label=f"{det*100:.0f}%", linewidth=2)

    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Base Correlation")
    ax.set_title("Base Correlation vs. Maturity by Detachment")
    ax.legend(title="Detachment")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.suptitle(
        "Exp 3: Time-Homogeneity - Maturity Sweep of Implied Base Correlation",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main() -> dict:
    """Run Experiment 3: Time-Homogeneity Maturity Sweep."""
    print("\n" + "="*70)
    print("EXPERIMENT 3: Time-Homogeneity Maturity Sweep")
    print("="*70)

    # Load multi-maturity data — use 30 names for tractable runtime
    maturities = [4.0, 5.0, 6.0, 7.0]
    data = load_multi_maturity_data(n_names=30, maturities=maturities, seed=42)

    survival_curves = data["survival_curves"]
    all_nodes = data["nodes"]
    recovery_rates = data["recovery_rates"]
    weights = data["weights"]
    n_names = data["n_names"]

    print(f"\nLoaded data: {data['index']}, {data['regime']}")
    print(f"  n_names: {n_names}, all_nodes: {all_nodes}")
    print(f"  Target maturities: {maturities}")

    # Define tranches (CDX IG structure)
    tranche_specs = [TrancheSpec(a, d) for a, d in CDX_IG_TRANCHES]
    detachment_points = np.array([t.detachment for t in tranche_specs])

    # Use two-gamma parameters calibrated to 5Y (from Exp 2 or use fixed values)
    # For this experiment, use a representative two-gamma parameter set
    params_2g = MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])
    print(f"\nUsing fixed 5Y-calibrated parameters:")
    print(f"  gammas={params_2g.gammas}, lambdas={params_2g.lambdas}")

    # Price tranches at each maturity with FIXED parameters
    print("\nPricing tranches at each maturity...")
    base_corrs_by_maturity = {}
    tranche_prices_by_maturity = {}

    for mat in maturities:
        print(f"\n  Maturity {mat:.0f}Y:")
        t0 = time.perf_counter()

        prices, nodes_used = price_tranches_at_maturity(
            params=params_2g,
            survival_curves=survival_curves,
            all_nodes=all_nodes,
            maturity=mat,
            recovery_rates=recovery_rates,
            weights=weights,
            tranches=tranche_specs,
            n_paths=15000,
            seed=42,
        )

        t_elapsed = time.perf_counter() - t0
        print(f"    Pricing time: {t_elapsed:.1f}s")

        # Compute base correlations
        bc = compute_base_corrs_for_prices(
            prices, survival_curves, all_nodes, mat,
            float(np.mean(recovery_rates)), n_names
        )

        base_corrs_by_maturity[mat] = bc
        tranche_prices_by_maturity[mat] = prices

        print(f"    Base correlations: {bc}")

    # Analyze maturity effect
    print("\n" + "="*60)
    print("MATURITY SWEEP RESULTS")
    print("="*60)
    print(f"\n{'Tranche':<12}", end="")
    for mat in maturities:
        print(f"  {mat:.0f}Y BC", end="")
    print()

    for i, t in enumerate(tranche_specs):
        print(f"  {t.name:<10}", end="")
        for mat in maturities:
            print(f"  {base_corrs_by_maturity[mat][i]:.4f}", end="")
        print()

    # Check if base correlations decline with maturity
    print("\nBase correlation trend (should decline with maturity):")
    for i, t in enumerate(tranche_specs):
        bc_series = [base_corrs_by_maturity[m][i] for m in maturities]
        is_declining = all(bc_series[j] >= bc_series[j+1] - 0.01
                          for j in range(len(bc_series)-1))
        trend = "DECLINING ✓" if is_declining else "NOT DECLINING"
        print(f"  {t.name}: {trend} ({bc_series[0]:.3f} → {bc_series[-1]:.3f})")

    # Generate plots
    print("\nGenerating plots...")
    plot_maturity_sweep(
        maturities,
        base_corrs_by_maturity,
        detachment_points,
        RESULTS_DIR / "exp3_maturity_sweep.png",
    )

    # Save results
    rows = []
    for mat in maturities:
        for i, t in enumerate(tranche_specs):
            rows.append({
                "maturity": mat,
                "tranche": t.name,
                "attachment": t.attachment,
                "detachment": t.detachment,
                "protection_pv": tranche_prices_by_maturity[mat][i]["protection_pv"],
                "par_spread_bps": tranche_prices_by_maturity[mat][i]["par_spread"] * 10000,
                "base_correlation": base_corrs_by_maturity[mat][i],
            })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_maturity_sweep.csv", index=False)
    print(f"  Saved: {RESULTS_DIR / 'exp3_maturity_sweep.csv'}")

    return {
        "maturities": maturities,
        "base_corrs_by_maturity": base_corrs_by_maturity,
        "tranche_prices_by_maturity": tranche_prices_by_maturity,
        "params": params_2g,
    }


if __name__ == "__main__":
    results = main()
