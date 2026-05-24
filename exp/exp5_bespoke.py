"""
Experiment 5: Pricing Non-Standard Tranches, Bespoke Baskets, and Exotic Products.

Demonstrates that once the IG model is calibrated to an index, it can price:
1. Non-standard tranches on the same basket
2. Bespoke baskets with recalibrated single-name intensities
3. Exotic products (CDO-squared style) via pathwise Monte Carlo

Key objectives:
1. Price non-standard tranche grid on calibrated index basket
2. Verify internal consistency (monotonicity)
3. Price bespoke basket with fixed dependence parameters
4. Demonstrate CDO-squared style pricing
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

from data.load_data import load_experiment_data
from data.synthetic_data import (
    CDX_IG_TRANCHES,
    generate_ig_portfolio_survival_curves,
    generate_discount_factors,
)
from src.calibration import calibrate_portfolio
from src.intensity_gamma import MultigammaParams
from src.simulation import simulate_gamma_increments, simulate_portfolio_loss
from src.tranche_pricing import (
    TrancheSpec,
    price_all_tranches,
    tranche_loss_fraction,
    validate_tranche_monotonicity,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def price_non_standard_tranches(
    params: MultigammaParams,
    snapshot: dict,
    attachment_grid: np.ndarray,
    n_paths: int = 30000,
    seed: int = 42,
) -> Tuple[List[dict], np.ndarray]:
    """
    Price a dense grid of non-standard tranches on the index basket.

    Parameters
    ----------
    params : MultigammaParams
        Calibrated business-time parameters.
    snapshot : dict
        Market data snapshot.
    attachment_grid : np.ndarray
        Grid of attachment/detachment points.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    Tuple[List[dict], np.ndarray]
        (tranche_prices, portfolio_loss_paths)
    """
    survival_curves = snapshot["survival_curves"]
    nodes = snapshot["nodes"]
    recovery_rates = snapshot["recovery_rates"]
    weights = snapshot["weights"]
    discount_factors = snapshot["discount_factors"]

    # Inner calibration
    calib_results = calibrate_portfolio(survival_curves, nodes, params)
    names = list(calib_results.keys())
    c_matrix = np.array([calib_results[n].c_vec for n in names])

    # Simulate
    rng = np.random.default_rng(seed)
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)
    _, portfolio_loss = simulate_portfolio_loss(
        delta_I, c_matrix, nodes, recovery_rates, weights, rng
    )

    # Build non-standard tranche specs
    tranches = []
    for i in range(len(attachment_grid) - 1):
        a = attachment_grid[i]
        d = attachment_grid[i + 1]
        tranches.append(TrancheSpec(a, d))

    tranche_prices = price_all_tranches(
        portfolio_loss, nodes, discount_factors, tranches
    )

    return tranche_prices, portfolio_loss


def price_bespoke_basket(
    params: MultigammaParams,
    bespoke_snapshot: dict,
    tranches: List[TrancheSpec],
    n_paths: int = 30000,
    seed: int = 42,
) -> List[dict]:
    """
    Price bespoke basket tranches using fixed business-time parameters.

    Only recalibrates single-name intensities for bespoke names.

    Parameters
    ----------
    params : MultigammaParams
        Fixed business-time parameters from index calibration.
    bespoke_snapshot : dict
        Bespoke basket data snapshot.
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    List[dict]
        Bespoke tranche prices.
    """
    survival_curves = bespoke_snapshot["survival_curves"]
    nodes = bespoke_snapshot["nodes"]
    recovery_rates = bespoke_snapshot["recovery_rates"]
    weights = bespoke_snapshot["weights"]
    discount_factors = bespoke_snapshot["discount_factors"]

    # Recalibrate bespoke single-name intensities under FIXED params
    calib_results = calibrate_portfolio(survival_curves, nodes, params)
    names = list(calib_results.keys())
    c_matrix = np.array([calib_results[n].c_vec for n in names])

    rng = np.random.default_rng(seed)
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)
    _, portfolio_loss = simulate_portfolio_loss(
        delta_I, c_matrix, nodes, recovery_rates, weights, rng
    )

    return price_all_tranches(portfolio_loss, nodes, discount_factors, tranches)


def price_cdo_squared(
    params: MultigammaParams,
    inner_snapshots: List[dict],
    inner_tranches: List[Tuple[float, float]],
    outer_attachment: float,
    outer_detachment: float,
    n_paths: int = 30000,
    seed: int = 42,
) -> dict:
    """
    Price a CDO-squared style product.

    The outer tranche references losses from multiple inner CDO tranches.

    Parameters
    ----------
    params : MultigammaParams
        Business-time parameters (shared across all inner CDOs).
    inner_snapshots : list of dict
        Data snapshots for each inner CDO basket.
    inner_tranches : list of (attachment, detachment)
        Inner tranche specs for each inner CDO.
    outer_attachment : float
        Outer tranche attachment.
    outer_detachment : float
        Outer tranche detachment.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    dict
        CDO-squared pricing results.
    """
    rng = np.random.default_rng(seed)
    n_inner = len(inner_snapshots)

    # Use common nodes from first snapshot
    nodes = inner_snapshots[0]["nodes"]
    discount_factors = inner_snapshots[0]["discount_factors"]

    # Simulate COMMON business-time increments (shared across all inner CDOs)
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)

    # Compute inner tranche losses for each inner CDO
    inner_tranche_losses = []

    for snap, (att, det) in zip(inner_snapshots, inner_tranches):
        survival_curves = snap["survival_curves"]
        recovery_rates = snap["recovery_rates"]
        weights = snap["weights"]

        # Calibrate inner CDO names
        calib_results = calibrate_portfolio(survival_curves, nodes, params)
        names = list(calib_results.keys())
        c_matrix = np.array([calib_results[n].c_vec for n in names])

        # Simulate portfolio loss using SAME delta_I (common business time)
        _, portfolio_loss = simulate_portfolio_loss(
            delta_I, c_matrix, nodes, recovery_rates, weights, rng
        )

        # Compute inner tranche loss fraction at maturity
        tl = tranche_loss_fraction(portfolio_loss, att, det)
        inner_tranche_losses.append(tl)  # shape (n_paths, K+1)

    # Aggregate inner tranche losses into outer CDO loss
    # Outer loss = average of inner tranche losses (equal-weight CDO-squared)
    inner_losses_stack = np.stack(inner_tranche_losses, axis=0)  # (n_inner, n_paths, K+1)
    outer_portfolio_loss = np.mean(inner_losses_stack, axis=0)  # (n_paths, K+1)

    # Price outer tranche
    outer_tranche = TrancheSpec(outer_attachment, outer_detachment)
    outer_prices = price_all_tranches(
        outer_portfolio_loss, nodes, discount_factors, [outer_tranche]
    )

    return {
        "outer_tranche": outer_tranche.name,
        "outer_attachment": outer_attachment,
        "outer_detachment": outer_detachment,
        "protection_pv": outer_prices[0]["protection_pv"],
        "premium_pv_per_unit": outer_prices[0]["premium_pv_per_unit"],
        "par_spread": outer_prices[0]["par_spread"],
        "mc_std_error": outer_prices[0]["mc_std_error"],
        "n_inner_cdos": n_inner,
    }


def plot_non_standard_tranche_surface(
    tranche_prices: List[dict],
    attachment_grid: np.ndarray,
    save_path: Path,
) -> None:
    """
    Plot non-standard tranche price surface.

    Parameters
    ----------
    tranche_prices : list of dict
        Tranche prices.
    attachment_grid : np.ndarray
        Attachment/detachment grid.
    save_path : Path
        Path to save figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    attachments = np.array([p["attachment"] for p in tranche_prices]) * 100
    detachments = np.array([p["detachment"] for p in tranche_prices]) * 100
    prot_pvs = np.array([p["protection_pv"] for p in tranche_prices])
    spreads = np.array([p["par_spread"] * 10000 for p in tranche_prices])

    # Protection PV by tranche
    ax = axes[0]
    bars = ax.bar(
        range(len(tranche_prices)),
        prot_pvs,
        color=plt.cm.viridis(np.linspace(0, 1, len(tranche_prices))),
    )
    labels = [f"{a:.0f}-{d:.0f}%" for a, d in zip(attachments, detachments)]
    ax.set_xticks(range(len(tranche_prices)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Protection PV")
    ax.set_title("Non-Standard Tranche Protection PVs")
    ax.grid(True, alpha=0.3, axis="y")

    # Par spread by tranche
    ax = axes[1]
    ax.bar(
        range(len(tranche_prices)),
        spreads,
        color=plt.cm.plasma(np.linspace(0, 1, len(tranche_prices))),
    )
    ax.set_xticks(range(len(tranche_prices)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Par Spread (bps)")
    ax.set_title("Non-Standard Tranche Par Spreads")
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle(
        "Exp 5: Non-Standard Tranche Price Surface",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_bespoke_vs_index(
    index_prices: List[dict],
    bespoke_prices: List[dict],
    tranches: List[TrancheSpec],
    save_path: Path,
) -> None:
    """
    Plot bespoke vs. index tranche prices.

    Parameters
    ----------
    index_prices : list of dict
        Index tranche prices.
    bespoke_prices : list of dict
        Bespoke tranche prices.
    tranches : list of TrancheSpec
        Tranche specifications.
    save_path : Path
        Path to save figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(tranches))
    labels = [t.name for t in tranches]
    width = 0.35

    # Protection PV
    ax = axes[0]
    idx_pv = [p["protection_pv"] for p in index_prices]
    besp_pv = [p["protection_pv"] for p in bespoke_prices]
    ax.bar(x - width/2, idx_pv, width, label="Index", color="blue", alpha=0.7)
    ax.bar(x + width/2, besp_pv, width, label="Bespoke", color="orange", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Protection PV")
    ax.set_title("Index vs. Bespoke: Protection PV")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Par spread
    ax = axes[1]
    idx_sp = [p["par_spread"] * 10000 for p in index_prices]
    besp_sp = [p["par_spread"] * 10000 for p in bespoke_prices]
    ax.bar(x - width/2, idx_sp, width, label="Index", color="blue", alpha=0.7)
    ax.bar(x + width/2, besp_sp, width, label="Bespoke", color="orange", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Par Spread (bps)")
    ax.set_title("Index vs. Bespoke: Par Spread")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle(
        "Exp 5: Index vs. Bespoke Basket Tranche Pricing",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main() -> dict:
    """Run Experiment 5: Non-Standard Tranches and Bespoke Baskets."""
    print("\n" + "="*70)
    print("EXPERIMENT 5: Non-Standard Tranches, Bespoke Baskets, Exotic Products")
    print("="*70)

    # Load index data — use 30 names for tractable runtime
    snapshot = load_experiment_data("exp5", n_names=30, seed=42)
    nodes = snapshot["nodes"]
    print(f"\nLoaded snapshot: {snapshot['index']}, {snapshot['date']}")
    print("  (Using 30-name portfolio for tractable runtime; methodology unchanged)")

    # Use calibrated two-gamma parameters
    params = MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])
    print(f"\nUsing calibrated params: gammas={params.gammas}, lambdas={params.lambdas}")

    # =========================================================================
    # Part 1: Non-standard tranche grid on index basket
    # =========================================================================
    print("\n" + "-"*50)
    print("Part 1: Non-Standard Tranche Grid")
    print("-"*50)

    # Dense attachment grid
    attachment_grid = np.array([0.00, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10,
                                  0.12, 0.15, 0.20, 0.25, 0.30])

    t0 = time.perf_counter()
    non_std_prices, portfolio_loss = price_non_standard_tranches(
        params, snapshot, attachment_grid, n_paths=15000, seed=42
    )
    t_elapsed = time.perf_counter() - t0
    print(f"  Pricing time: {t_elapsed:.1f}s")

    print("\nNon-standard tranche prices:")
    for p in non_std_prices:
        print(f"  {p['tranche']}: prot_pv={p['protection_pv']:.4f}, "
              f"spread={p['par_spread']*10000:.1f}bps")

    # Validate monotonicity
    mono_check = validate_tranche_monotonicity(
        portfolio_loss, nodes, snapshot["discount_factors"], attachment_grid
    )
    print(f"\nMonotonicity check: {mono_check['is_monotone']}")
    print(f"  Max violation: {mono_check['max_violation']:.2e}")

    # =========================================================================
    # Part 2: Bespoke basket pricing
    # =========================================================================
    print("\n" + "-"*50)
    print("Part 2: Bespoke Basket Pricing")
    print("-"*50)

    # Create bespoke basket (20 names, slightly different credit quality)
    bespoke_survival_curves = generate_ig_portfolio_survival_curves(
        n_names=20, nodes=nodes, seed=999, regime="pre_may2005_ig"
    )
    bespoke_snapshot = {
        "survival_curves": bespoke_survival_curves,
        "nodes": nodes,
        "discount_factors": generate_discount_factors(nodes, flat_rate=0.05),
        "recovery_rates": np.full(20, 0.40),
        "weights": np.full(20, 1.0 / 20),
        "n_names": 20,
    }

    # Standard CDX tranches for bespoke
    bespoke_tranches = [TrancheSpec(a, d) for a, d in CDX_IG_TRANCHES]

    t0 = time.perf_counter()
    bespoke_prices = price_bespoke_basket(
        params, bespoke_snapshot, bespoke_tranches, n_paths=15000, seed=42
    )
    t_bespoke = time.perf_counter() - t0
    print(f"  Bespoke pricing time: {t_bespoke:.1f}s")

    # Price same tranches on index for comparison
    index_tranches = [TrancheSpec(a, d) for a, d in CDX_IG_TRANCHES]
    index_calib = calibrate_portfolio(
        snapshot["survival_curves"], nodes, params
    )
    names = list(index_calib.keys())
    c_matrix = np.array([index_calib[n].c_vec for n in names])
    rng = np.random.default_rng(42)
    delta_I = simulate_gamma_increments(15000, nodes, params, rng)
    _, idx_loss = simulate_portfolio_loss(
        delta_I, c_matrix, nodes, snapshot["recovery_rates"], snapshot["weights"], rng
    )
    index_prices = price_all_tranches(
        idx_loss, nodes, snapshot["discount_factors"], index_tranches
    )

    print("\nIndex vs. Bespoke tranche prices:")
    print(f"{'Tranche':<12} {'Index PV':>10} {'Bespoke PV':>12} {'Ratio':>8}")
    for ip, bp, t in zip(index_prices, bespoke_prices, index_tranches):
        ratio = bp["protection_pv"] / ip["protection_pv"] if ip["protection_pv"] > 1e-8 else np.nan
        print(f"  {t.name:<10} {ip['protection_pv']:>10.4f} {bp['protection_pv']:>12.4f} {ratio:>8.3f}")

    # =========================================================================
    # Part 3: CDO-squared pricing
    # =========================================================================
    print("\n" + "-"*50)
    print("Part 3: CDO-Squared Style Pricing")
    print("-"*50)

    # Create 3 inner CDO baskets (20 names each for speed)
    inner_snapshots = []
    for i, seed_i in enumerate([42, 123, 456]):
        inner_curves = generate_ig_portfolio_survival_curves(
            n_names=20, nodes=nodes, seed=seed_i, regime="pre_may2005_ig"
        )
        inner_snapshots.append({
            "survival_curves": inner_curves,
            "nodes": nodes,
            "discount_factors": generate_discount_factors(nodes, flat_rate=0.05),
            "recovery_rates": np.full(20, 0.40),
            "weights": np.full(20, 1.0 / 20),
        })

    # Inner tranches: equity 0-3% of each inner CDO
    inner_tranches = [(0.00, 0.03)] * 3

    t0 = time.perf_counter()
    cdo2_result = price_cdo_squared(
        params=params,
        inner_snapshots=inner_snapshots,
        inner_tranches=inner_tranches,
        outer_attachment=0.00,
        outer_detachment=0.10,
        n_paths=10000,
        seed=42,
    )
    t_cdo2 = time.perf_counter() - t0
    print(f"  CDO-squared pricing time: {t_cdo2:.1f}s")
    print(f"\nCDO-squared result:")
    print(f"  Outer tranche: {cdo2_result['outer_tranche']}")
    print(f"  Protection PV: {cdo2_result['protection_pv']:.4f}")
    print(f"  Par spread: {cdo2_result['par_spread']*10000:.1f} bps")
    print(f"  MC std error: {cdo2_result['mc_std_error']:.4f}")

    # Generate plots
    print("\nGenerating plots...")
    plot_non_standard_tranche_surface(
        non_std_prices,
        attachment_grid,
        RESULTS_DIR / "exp5_non_standard_tranches.png",
    )

    plot_bespoke_vs_index(
        index_prices,
        bespoke_prices,
        index_tranches,
        RESULTS_DIR / "exp5_bespoke_vs_index.png",
    )

    # Save results
    rows_ns = []
    for p in non_std_prices:
        rows_ns.append({
            "tranche": p["tranche"],
            "attachment": p["attachment"],
            "detachment": p["detachment"],
            "protection_pv": p["protection_pv"],
            "par_spread_bps": p["par_spread"] * 10000,
            "mc_std_error": p["mc_std_error"],
        })
    pd.DataFrame(rows_ns).to_csv(
        RESULTS_DIR / "exp5_non_standard_tranches.csv", index=False
    )

    rows_besp = []
    for ip, bp, t in zip(index_prices, bespoke_prices, index_tranches):
        rows_besp.append({
            "tranche": t.name,
            "index_prot_pv": ip["protection_pv"],
            "bespoke_prot_pv": bp["protection_pv"],
            "index_spread_bps": ip["par_spread"] * 10000,
            "bespoke_spread_bps": bp["par_spread"] * 10000,
        })
    pd.DataFrame(rows_besp).to_csv(
        RESULTS_DIR / "exp5_bespoke_results.csv", index=False
    )

    print(f"  Saved results to {RESULTS_DIR}")

    return {
        "non_std_prices": non_std_prices,
        "mono_check": mono_check,
        "index_prices": index_prices,
        "bespoke_prices": bespoke_prices,
        "cdo2_result": cdo2_result,
    }


if __name__ == "__main__":
    results = main()
