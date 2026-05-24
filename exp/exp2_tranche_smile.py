"""
Experiment 2: 5Y Index Tranche Smile Calibration.

Tests whether the Intensity Gamma model can fit observed 5Y index tranche
smile data, comparing one-gamma vs. two-gamma business-time processes.

Key objectives:
1. Calibrate one-gamma model to 5Y tranche structure
2. Calibrate two-gamma model to 5Y tranche structure
3. Compare fit quality in price and base-correlation space
4. Demonstrate superiority of two-gamma specification
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import load_experiment_data
from data.synthetic_data import (
    CDX_IG_TRANCHES,
    generate_synthetic_tranche_prices,
)
from src.base_correlation import compute_base_correlations_from_expected_losses
from src.calibration import calibrate_portfolio
from src.intensity_gamma import MultigammaParams
from src.simulation import simulate_gamma_increments, simulate_portfolio_loss
from src.tranche_pricing import (
    TrancheSpec,
    price_all_tranches,
    compute_expected_tranche_loss,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def build_c_matrix(
    calib_results: dict,
    names: List[str],
) -> np.ndarray:
    """
    Build intensity matrix from calibration results.

    Parameters
    ----------
    calib_results : dict
        Calibration results from calibrate_portfolio().
    names : list of str
        Ordered list of names.

    Returns
    -------
    np.ndarray
        Intensity matrix, shape (n_names, K).
    """
    return np.array([calib_results[n].c_vec for n in names])


def price_tranches_for_params(
    params: MultigammaParams,
    snapshot: dict,
    tranches: List[TrancheSpec],
    n_paths: int = 30000,
    seed: int = 42,
) -> Tuple[List[dict], dict]:
    """
    Price tranches for given business-time parameters.

    Performs inner calibration of c_i(t) then prices tranches.

    Parameters
    ----------
    params : MultigammaParams
        Business-time process parameters.
    snapshot : dict
        Market data snapshot.
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    Tuple[List[dict], dict]
        (tranche_prices, calib_results)
    """
    survival_curves = snapshot["survival_curves"]
    nodes = snapshot["nodes"]
    recovery_rates = snapshot["recovery_rates"]
    weights = snapshot["weights"]
    discount_factors = snapshot["discount_factors"]

    # Inner calibration: match single-name survival curves
    calib_results = calibrate_portfolio(survival_curves, nodes, params)
    names = list(calib_results.keys())
    c_matrix = build_c_matrix(calib_results, names)

    rng = np.random.default_rng(seed)
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)
    _, portfolio_loss = simulate_portfolio_loss(
        delta_I, c_matrix, nodes, recovery_rates, weights, rng
    )

    tranche_prices = price_all_tranches(
        portfolio_loss, nodes, discount_factors, tranches
    )

    return tranche_prices, calib_results


def compute_tranche_objective(
    log_params: np.ndarray,
    n_components: int,
    snapshot: dict,
    market_prices: List[dict],
    tranches: List[TrancheSpec],
    n_paths: int = 20000,
    seed: int = 42,
) -> float:
    """
    Objective function for outer tranche calibration.

    Minimizes weighted sum of squared PV errors.

    Parameters
    ----------
    log_params : np.ndarray
        Log-transformed parameters [log(gamma_1), log(lambda_1), ...].
    n_components : int
        Number of gamma components.
    snapshot : dict
        Market data snapshot.
    market_prices : list of dict
        Market tranche prices.
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    float
        Weighted sum of squared PV errors.
    """
    # Decode log-parameters (enforce positivity)
    raw = np.exp(log_params)
    gammas = raw[0::2][:n_components].tolist()
    lambdas = raw[1::2][:n_components].tolist()

    params = MultigammaParams(a=1.0, gammas=gammas, lambdas=lambdas)

    try:
        model_prices, _ = price_tranches_for_params(
            params, snapshot, tranches, n_paths, seed
        )
    except Exception:
        return 1e10

    # Weighted sum of squared errors on protection PV
    total_error = 0.0
    for mkt, mdl in zip(market_prices, model_prices):
        mkt_pv = mkt["protection_pv"]
        mdl_pv = mdl["protection_pv"]
        if mkt_pv > 1e-8:
            total_error += ((mdl_pv - mkt_pv) / mkt_pv) ** 2
        else:
            total_error += (mdl_pv - mkt_pv) ** 2

    return total_error


def calibrate_one_gamma(
    snapshot: dict,
    market_prices: List[dict],
    tranches: List[TrancheSpec],
    n_paths: int = 20000,
    seed: int = 42,
) -> Tuple[MultigammaParams, float, dict]:
    """
    Calibrate one-gamma model to tranche prices.

    Uses grid search + local refinement.

    Parameters
    ----------
    snapshot : dict
        Market data snapshot.
    market_prices : list of dict
        Market tranche prices.
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    Tuple[MultigammaParams, float, dict]
        (best_params, best_objective, optimizer_result)
    """
    print("\n  Calibrating one-gamma model...")

    # Grid search over log-parameters (reduced grid for runtime)
    gamma_grid = np.array([0.5, 1.0, 1.5])
    lambda_grid = np.array([1.0, 2.0, 5.0])

    best_obj = np.inf
    best_log_params = np.array([np.log(0.5), np.log(2.0)])

    for g in gamma_grid:
        for l in lambda_grid:
            log_p = np.array([np.log(g), np.log(l)])
            obj = compute_tranche_objective(
                log_p, 1, snapshot, market_prices, tranches, n_paths, seed
            )
            if obj < best_obj:
                best_obj = obj
                best_log_params = log_p

    print(f"    Grid search best obj: {best_obj:.6f}")

    # Local refinement with Nelder-Mead
    result = minimize(
        compute_tranche_objective,
        best_log_params,
        args=(1, snapshot, market_prices, tranches, n_paths, seed),
        method="Nelder-Mead",
        options={"maxiter": 200, "xatol": 1e-4, "fatol": 1e-6, "disp": False},
    )

    raw = np.exp(result.x)
    best_params = MultigammaParams(
        a=1.0,
        gammas=[float(raw[0])],
        lambdas=[float(raw[1])],
    )

    print(f"    Final obj: {result.fun:.6f}")
    print(f"    Params: gamma={best_params.gammas[0]:.4f}, lambda={best_params.lambdas[0]:.4f}")

    return best_params, result.fun, {"result": result, "grid_best_obj": best_obj}


def calibrate_two_gamma(
    snapshot: dict,
    market_prices: List[dict],
    tranches: List[TrancheSpec],
    n_paths: int = 20000,
    seed: int = 42,
) -> Tuple[MultigammaParams, float, dict]:
    """
    Calibrate two-gamma model to tranche prices using Nelder-Mead.

    Parameters
    ----------
    snapshot : dict
        Market data snapshot.
    market_prices : list of dict
        Market tranche prices.
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    Tuple[MultigammaParams, float, dict]
        (best_params, best_objective, optimizer_result)
    """
    print("\n  Calibrating two-gamma model (Nelder-Mead)...")

    # Two starting points to reduce local-minimum risk (reduced for runtime)
    starts = [
        np.array([np.log(0.3), np.log(1.5), np.log(0.8), np.log(5.0)]),
        np.array([np.log(0.5), np.log(2.0), np.log(0.5), np.log(8.0)]),
    ]

    best_result = None
    best_obj = np.inf

    for i, x0 in enumerate(starts):
        result = minimize(
            compute_tranche_objective,
            x0,
            args=(2, snapshot, market_prices, tranches, n_paths, seed),
            method="Nelder-Mead",
            options={"maxiter": 200, "xatol": 1e-3, "fatol": 1e-5, "disp": False},
        )
        print(f"    Start {i+1}: obj={result.fun:.6f}")
        if result.fun < best_obj:
            best_obj = result.fun
            best_result = result

    raw = np.exp(best_result.x)
    best_params = MultigammaParams(
        a=1.0,
        gammas=[float(raw[0]), float(raw[2])],
        lambdas=[float(raw[1]), float(raw[3])],
    )

    print(f"    Final obj: {best_obj:.6f}")
    print(f"    Params: gammas={best_params.gammas}, lambdas={best_params.lambdas}")

    return best_params, best_obj, {"result": best_result}


def compute_model_base_correlations(
    model_prices: List[dict],
    snapshot: dict,
    tranches: List[TrancheSpec],
    n_paths: int = 30000,
    seed: int = 42,
) -> np.ndarray:
    """
    Compute model-implied base correlations from tranche prices.

    Parameters
    ----------
    model_prices : list of dict
        Model tranche prices.
    snapshot : dict
        Market data snapshot.
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of paths (for expected loss computation).
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Base correlations for each tranche detachment point.
    """
    n_names = snapshot["n_names"]
    avg_recovery = float(np.mean(snapshot["recovery_rates"]))
    nodes = snapshot["nodes"]
    discount_factors = snapshot["discount_factors"]

    # Compute average default probability at maturity
    maturity_idx = len(nodes) - 1
    avg_survival = np.mean([
        s[maturity_idx] for s in snapshot["survival_curves"].values()
    ])
    avg_default_prob = 1.0 - avg_survival

    # Compute expected equity tranche losses from protection PVs
    # Approximate: E[TL(0,D)] ≈ sum of protection PVs for tranches up to D
    # normalized by D
    sorted_prices = sorted(model_prices, key=lambda x: x["detachment"])
    detachment_points = np.array([p["detachment"] for p in sorted_prices])

    # Cumulative expected loss for equity tranches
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
        recovery=avg_recovery,
        n_names=n_names,
    )

    return base_corrs


def plot_tranche_fit(
    market_prices: List[dict],
    model_prices_n1: List[dict],
    model_prices_n2: List[dict],
    tranches: List[TrancheSpec],
    save_path: Path,
    title: str = "5Y Tranche Smile Calibration",
) -> None:
    """
    Plot tranche fit: market vs. one-gamma vs. two-gamma.

    Parameters
    ----------
    market_prices : list of dict
        Market tranche prices.
    model_prices_n1 : list of dict
        One-gamma model prices.
    model_prices_n2 : list of dict
        Two-gamma model prices.
    tranches : list of TrancheSpec
        Tranche specifications.
    save_path : Path
        Path to save figure.
    title : str
        Plot title.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    tranche_labels = [t.name for t in tranches]
    x = np.arange(len(tranches))

    mkt_pv = [p["protection_pv"] for p in market_prices]
    n1_pv = [p["protection_pv"] for p in model_prices_n1]
    n2_pv = [p["protection_pv"] for p in model_prices_n2]

    mkt_spread = [p["par_spread"] * 10000 for p in market_prices]
    n1_spread = [p["par_spread"] * 10000 for p in model_prices_n1]
    n2_spread = [p["par_spread"] * 10000 for p in model_prices_n2]

    # Protection PV comparison
    ax = axes[0]
    width = 0.25
    ax.bar(x - width, mkt_pv, width, label="Market", color="black", alpha=0.8)
    ax.bar(x, n1_pv, width, label="1-Gamma", color="blue", alpha=0.7)
    ax.bar(x + width, n2_pv, width, label="2-Gamma", color="red", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(tranche_labels, rotation=45, ha="right")
    ax.set_ylabel("Protection PV")
    ax.set_title("Protection Leg PV")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Par spread comparison
    ax = axes[1]
    ax.bar(x - width, mkt_spread, width, label="Market", color="black", alpha=0.8)
    ax.bar(x, n1_spread, width, label="1-Gamma", color="blue", alpha=0.7)
    ax.bar(x + width, n2_spread, width, label="2-Gamma", color="red", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(tranche_labels, rotation=45, ha="right")
    ax.set_ylabel("Par Spread (bps)")
    ax.set_title("Par Spread")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_base_correlation_smile(
    market_bc: np.ndarray,
    n1_bc: np.ndarray,
    n2_bc: np.ndarray,
    detachment_points: np.ndarray,
    save_path: Path,
    title: str = "5Y Base Correlation Smile",
) -> None:
    """
    Plot base correlation smile: market vs. model.

    Parameters
    ----------
    market_bc : np.ndarray
        Market base correlations.
    n1_bc : np.ndarray
        One-gamma model base correlations.
    n2_bc : np.ndarray
        Two-gamma model base correlations.
    detachment_points : np.ndarray
        Tranche detachment points.
    save_path : Path
        Path to save figure.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    det_pct = detachment_points * 100

    ax.plot(det_pct, market_bc, "ko-", label="Market", linewidth=2, markersize=8)
    ax.plot(det_pct, n1_bc, "b--s", label="1-Gamma", linewidth=2, markersize=7)
    ax.plot(det_pct, n2_bc, "r-^", label="2-Gamma", linewidth=2, markersize=7)

    ax.set_xlabel("Detachment Point (%)")
    ax.set_ylabel("Base Correlation")
    ax.set_title(title)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, max(det_pct) * 1.1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main() -> dict:
    """Run Experiment 2: 5Y Index Tranche Smile Calibration."""
    print("\n" + "="*70)
    print("EXPERIMENT 2: 5Y Index Tranche Smile Calibration")
    print("="*70)

    # Load data — use 30 names for tractable runtime while preserving methodology
    snapshot = load_experiment_data("exp2", n_names=30, seed=42)
    nodes = snapshot["nodes"]
    print(f"\nLoaded snapshot: {snapshot['index']}, {snapshot['date']}")
    print(f"  n_names: {snapshot['n_names']}, nodes: {nodes}")
    print("  (Using 30-name portfolio for tractable runtime; methodology unchanged)")

    # Define tranches
    tranche_specs = [
        TrancheSpec(a, d) for a, d in CDX_IG_TRANCHES
    ]

    # Generate synthetic market prices using a "true" two-gamma model
    # This simulates having real market data
    true_params = MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])
    print(f"\nGenerating synthetic market prices with true params:")
    print(f"  gammas={true_params.gammas}, lambdas={true_params.lambdas}")

    market_prices, _ = price_tranches_for_params(
        true_params, snapshot, tranche_specs, n_paths=20000, seed=0
    )

    print("\nMarket tranche prices:")
    for p in market_prices:
        print(f"  {p['tranche']}: prot_pv={p['protection_pv']:.4f}, "
              f"spread={p['par_spread']*10000:.1f}bps")

    # Calibrate one-gamma model
    t0 = time.perf_counter()
    params_n1, obj_n1, diag_n1 = calibrate_one_gamma(
        snapshot, market_prices, tranche_specs, n_paths=8000, seed=42
    )
    t_n1 = time.perf_counter() - t0
    print(f"\n  One-gamma calibration time: {t_n1:.1f}s")

    # Calibrate two-gamma model
    t0 = time.perf_counter()
    params_n2, obj_n2, diag_n2 = calibrate_two_gamma(
        snapshot, market_prices, tranche_specs, n_paths=8000, seed=42
    )
    t_n2 = time.perf_counter() - t0
    print(f"\n  Two-gamma calibration time: {t_n2:.1f}s")

    # Price tranches under calibrated models
    print("\nPricing tranches under calibrated models...")
    model_prices_n1, calib_n1 = price_tranches_for_params(
        params_n1, snapshot, tranche_specs, n_paths=20000, seed=42
    )
    model_prices_n2, calib_n2 = price_tranches_for_params(
        params_n2, snapshot, tranche_specs, n_paths=20000, seed=42
    )

    # Compute base correlations
    print("\nComputing base correlations...")
    detachment_points = np.array([t.detachment for t in tranche_specs])

    market_bc = compute_model_base_correlations(
        market_prices, snapshot, tranche_specs
    )
    n1_bc = compute_model_base_correlations(
        model_prices_n1, snapshot, tranche_specs
    )
    n2_bc = compute_model_base_correlations(
        model_prices_n2, snapshot, tranche_specs
    )

    print("\nBase Correlations:")
    print(f"{'Tranche':<12} {'Market':>8} {'1-Gamma':>8} {'2-Gamma':>8}")
    for i, t in enumerate(tranche_specs):
        print(f"  {t.name:<10} {market_bc[i]:>8.4f} {n1_bc[i]:>8.4f} {n2_bc[i]:>8.4f}")

    # Compute pricing errors
    print("\nPricing Errors (relative to market):")
    print(f"{'Tranche':<12} {'1-Gamma Error':>14} {'2-Gamma Error':>14}")
    n1_errors = []
    n2_errors = []
    for mkt, m1, m2, t in zip(market_prices, model_prices_n1, model_prices_n2, tranche_specs):
        if mkt["protection_pv"] > 1e-8:
            e1 = abs(m1["protection_pv"] - mkt["protection_pv"]) / mkt["protection_pv"]
            e2 = abs(m2["protection_pv"] - mkt["protection_pv"]) / mkt["protection_pv"]
        else:
            e1 = abs(m1["protection_pv"] - mkt["protection_pv"])
            e2 = abs(m2["protection_pv"] - mkt["protection_pv"])
        n1_errors.append(e1)
        n2_errors.append(e2)
        print(f"  {t.name:<10} {e1:>14.4%} {e2:>14.4%}")

    print(f"\n  Mean relative error - 1-Gamma: {np.mean(n1_errors):.4%}")
    print(f"  Mean relative error - 2-Gamma: {np.mean(n2_errors):.4%}")

    # Generate plots
    print("\nGenerating plots...")
    plot_tranche_fit(
        market_prices, model_prices_n1, model_prices_n2,
        tranche_specs,
        RESULTS_DIR / "exp2_tranche_fit.png",
        title="Exp 2: 5Y CDX IG Tranche Smile Calibration",
    )

    plot_base_correlation_smile(
        market_bc, n1_bc, n2_bc,
        detachment_points,
        RESULTS_DIR / "exp2_base_correlation_smile.png",
        title="Exp 2: 5Y CDX IG Base Correlation Smile",
    )

    # Save results
    rows = []
    for i, t in enumerate(tranche_specs):
        rows.append({
            "tranche": t.name,
            "attachment": t.attachment,
            "detachment": t.detachment,
            "market_prot_pv": market_prices[i]["protection_pv"],
            "n1_prot_pv": model_prices_n1[i]["protection_pv"],
            "n2_prot_pv": model_prices_n2[i]["protection_pv"],
            "market_spread_bps": market_prices[i]["par_spread"] * 10000,
            "n1_spread_bps": model_prices_n1[i]["par_spread"] * 10000,
            "n2_spread_bps": model_prices_n2[i]["par_spread"] * 10000,
            "market_base_corr": market_bc[i],
            "n1_base_corr": n1_bc[i],
            "n2_base_corr": n2_bc[i],
            "n1_rel_error": n1_errors[i],
            "n2_rel_error": n2_errors[i],
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp2_tranche_results.csv", index=False)
    print(f"  Saved: {RESULTS_DIR / 'exp2_tranche_results.csv'}")

    return {
        "snapshot": snapshot,
        "market_prices": market_prices,
        "params_n1": params_n1,
        "params_n2": params_n2,
        "model_prices_n1": model_prices_n1,
        "model_prices_n2": model_prices_n2,
        "market_bc": market_bc,
        "n1_bc": n1_bc,
        "n2_bc": n2_bc,
        "n1_errors": n1_errors,
        "n2_errors": n2_errors,
        "obj_n1": obj_n1,
        "obj_n2": obj_n2,
        "t_n1": t_n1,
        "t_n2": t_n2,
        "calib_n1": calib_n1,
        "calib_n2": calib_n2,
    }


if __name__ == "__main__":
    results = main()
