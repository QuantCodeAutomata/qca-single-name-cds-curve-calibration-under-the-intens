"""
Experiment 4: Robustness Across Market Regimes and Index Types.

Evaluates the IG model across different market environments:
- Pre-May-2005 investment-grade index
- Post-May-2005 investment-grade index
- Post-May-2005 high-yield index

Key objectives:
1. Test two-gamma model across multiple regimes
2. Compare one-gamma vs. two-gamma performance ordering
3. Examine model limitations in HY cases
4. Produce comparative table across all cases
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import load_experiment_data
from data.synthetic_data import CDX_IG_TRANCHES
from src.base_correlation import compute_base_correlations_from_expected_losses
from src.calibration import calibrate_portfolio
from src.intensity_gamma import MultigammaParams
from src.simulation import simulate_gamma_increments, simulate_portfolio_loss
from src.tranche_pricing import TrancheSpec, price_all_tranches

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def price_tranches_for_params(
    params: MultigammaParams,
    snapshot: dict,
    tranches: List[TrancheSpec],
    n_paths: int = 20000,
    seed: int = 42,
) -> Tuple[List[dict], dict]:
    """
    Price tranches for given parameters (inner calibration + MC pricing).

    Parameters
    ----------
    params : MultigammaParams
        Business-time parameters.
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

    calib_results = calibrate_portfolio(survival_curves, nodes, params)
    names = list(calib_results.keys())
    c_matrix = np.array([calib_results[n].c_vec for n in names])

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
    n_paths: int = 15000,
    seed: int = 42,
) -> float:
    """Objective function for outer tranche calibration."""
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

    total_error = 0.0
    for mkt, mdl in zip(market_prices, model_prices):
        mkt_pv = mkt["protection_pv"]
        mdl_pv = mdl["protection_pv"]
        if mkt_pv > 1e-8:
            total_error += ((mdl_pv - mkt_pv) / mkt_pv) ** 2
        else:
            total_error += (mdl_pv - mkt_pv) ** 2

    return total_error


def calibrate_model(
    n_components: int,
    snapshot: dict,
    market_prices: List[dict],
    tranches: List[TrancheSpec],
    n_paths: int = 15000,
    seed: int = 42,
) -> Tuple[MultigammaParams, float]:
    """
    Calibrate n-gamma model to tranche prices.

    Parameters
    ----------
    n_components : int
        Number of gamma components (1 or 2).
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
    Tuple[MultigammaParams, float]
        (best_params, best_objective)
    """
    # Starting points (reduced for runtime)
    if n_components == 1:
        starts = [
            np.array([np.log(0.5), np.log(2.0)]),
            np.array([np.log(1.0), np.log(3.0)]),
        ]
    else:
        starts = [
            np.array([np.log(0.3), np.log(1.5), np.log(0.8), np.log(5.0)]),
            np.array([np.log(0.5), np.log(2.0), np.log(0.5), np.log(8.0)]),
        ]

    best_result = None
    best_obj = np.inf

    for x0 in starts:
        result = minimize(
            compute_tranche_objective,
            x0,
            args=(n_components, snapshot, market_prices, tranches, n_paths, seed),
            method="Nelder-Mead",
            options={"maxiter": 150, "xatol": 1e-3, "fatol": 1e-5, "disp": False},
        )
        if result.fun < best_obj:
            best_obj = result.fun
            best_result = result

    raw = np.exp(best_result.x)
    if n_components == 1:
        params = MultigammaParams(a=1.0, gammas=[float(raw[0])], lambdas=[float(raw[1])])
    else:
        params = MultigammaParams(
            a=1.0,
            gammas=[float(raw[0]), float(raw[2])],
            lambdas=[float(raw[1]), float(raw[3])],
        )

    return params, best_obj


def run_regime_calibration(
    regime: str,
    snapshot: dict,
    n_paths_market: int = 30000,
    n_paths_calib: int = 15000,
    seed: int = 42,
) -> dict:
    """
    Run full calibration for a single market regime.

    Parameters
    ----------
    regime : str
        Market regime label.
    snapshot : dict
        Market data snapshot.
    n_paths_market : int
        Paths for generating synthetic market prices.
    n_paths_calib : int
        Paths for calibration objective.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Calibration results for this regime.
    """
    print(f"\n{'='*60}")
    print(f"Regime: {regime}")
    print(f"  Index: {snapshot.get('index', 'CDX')}, Date: {snapshot.get('date', 'N/A')}")
    print(f"  n_names: {snapshot['n_names']}")
    print(f"{'='*60}")

    tranche_specs = [TrancheSpec(a, d) for a, d in CDX_IG_TRANCHES]

    # Generate synthetic market prices using a "true" model
    # Use different true params per regime to simulate different market conditions
    if regime == "pre_may2005_ig":
        true_params = MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])
    elif regime == "post_may2005_ig":
        true_params = MultigammaParams(a=1.0, gammas=[0.4, 1.0], lambdas=[2.0, 6.0])
    else:  # HY
        true_params = MultigammaParams(a=1.0, gammas=[0.6, 1.5], lambdas=[1.0, 4.0])

    print(f"\nGenerating market prices with true params:")
    print(f"  gammas={true_params.gammas}, lambdas={true_params.lambdas}")

    market_prices, _ = price_tranches_for_params(
        true_params, snapshot, tranche_specs, n_paths=n_paths_market, seed=0
    )

    print("\nMarket prices:")
    for p in market_prices:
        print(f"  {p['tranche']}: prot_pv={p['protection_pv']:.4f}")

    # Calibrate one-gamma model
    print("\nCalibrating 1-gamma model...")
    t0 = time.perf_counter()
    params_n1, obj_n1 = calibrate_model(
        1, snapshot, market_prices, tranche_specs, n_paths_calib, seed
    )
    t_n1 = time.perf_counter() - t0
    print(f"  Params: gamma={params_n1.gammas[0]:.4f}, lambda={params_n1.lambdas[0]:.4f}")
    print(f"  Obj: {obj_n1:.6f}, Time: {t_n1:.1f}s")

    # Calibrate two-gamma model
    print("\nCalibrating 2-gamma model...")
    t0 = time.perf_counter()
    params_n2, obj_n2 = calibrate_model(
        2, snapshot, market_prices, tranche_specs, n_paths_calib, seed
    )
    t_n2 = time.perf_counter() - t0
    print(f"  Params: gammas={params_n2.gammas}, lambdas={params_n2.lambdas}")
    print(f"  Obj: {obj_n2:.6f}, Time: {t_n2:.1f}s")

    # Price under calibrated models
    model_prices_n1, _ = price_tranches_for_params(
        params_n1, snapshot, tranche_specs, n_paths=15000, seed=42
    )
    model_prices_n2, _ = price_tranches_for_params(
        params_n2, snapshot, tranche_specs, n_paths=15000, seed=42
    )

    # Compute errors
    n1_errors = []
    n2_errors = []
    for mkt, m1, m2 in zip(market_prices, model_prices_n1, model_prices_n2):
        if mkt["protection_pv"] > 1e-8:
            e1 = abs(m1["protection_pv"] - mkt["protection_pv"]) / mkt["protection_pv"]
            e2 = abs(m2["protection_pv"] - mkt["protection_pv"]) / mkt["protection_pv"]
        else:
            e1 = abs(m1["protection_pv"] - mkt["protection_pv"])
            e2 = abs(m2["protection_pv"] - mkt["protection_pv"])
        n1_errors.append(e1)
        n2_errors.append(e2)

    print(f"\nFit quality:")
    print(f"  1-Gamma mean rel error: {np.mean(n1_errors):.4%}")
    print(f"  2-Gamma mean rel error: {np.mean(n2_errors):.4%}")
    print(f"  2-Gamma better: {np.mean(n2_errors) < np.mean(n1_errors)}")

    # Compute base correlations
    nodes = snapshot["nodes"]
    n_names = snapshot["n_names"]
    avg_recovery = float(np.mean(snapshot["recovery_rates"]))

    def get_bc(prices):
        sorted_p = sorted(prices, key=lambda x: x["detachment"])
        det_pts = np.array([p["detachment"] for p in sorted_p])
        cumulative_prot = 0.0
        expected_losses = []
        for p in sorted_p:
            width = p["detachment"] - p["attachment"]
            cumulative_prot += p["protection_pv"] * width
            el_equity = cumulative_prot / p["detachment"]
            expected_losses.append(min(el_equity, 0.9999))
        maturity_idx = len(nodes) - 1
        avg_survival = np.mean([
            s[maturity_idx] for s in snapshot["survival_curves"].values()
        ])
        avg_dp = 1.0 - avg_survival
        return compute_base_correlations_from_expected_losses(
            det_pts, np.array(expected_losses), avg_dp, avg_recovery, n_names
        )

    market_bc = get_bc(market_prices)
    n1_bc = get_bc(model_prices_n1)
    n2_bc = get_bc(model_prices_n2)

    return {
        "regime": regime,
        "snapshot": snapshot,
        "true_params": true_params,
        "params_n1": params_n1,
        "params_n2": params_n2,
        "market_prices": market_prices,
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
    }


def plot_regime_comparison(
    regime_results: List[dict],
    tranche_specs: List[TrancheSpec],
    save_path: Path,
) -> None:
    """
    Plot base correlation comparison across regimes.

    Parameters
    ----------
    regime_results : list of dict
        Results for each regime.
    tranche_specs : list of TrancheSpec
        Tranche specifications.
    save_path : Path
        Path to save figure.
    """
    n_regimes = len(regime_results)
    fig, axes = plt.subplots(1, n_regimes, figsize=(6 * n_regimes, 6))
    if n_regimes == 1:
        axes = [axes]

    det_pct = np.array([t.detachment for t in tranche_specs]) * 100

    for ax, res in zip(axes, regime_results):
        ax.plot(det_pct, res["market_bc"], "ko-", label="Market", linewidth=2, markersize=8)
        ax.plot(det_pct, res["n1_bc"], "b--s", label="1-Gamma", linewidth=2, markersize=7)
        ax.plot(det_pct, res["n2_bc"], "r-^", label="2-Gamma", linewidth=2, markersize=7)

        regime_label = res["regime"].replace("_", " ").title()
        ax.set_title(f"{regime_label}", fontsize=11)
        ax.set_xlabel("Detachment (%)")
        ax.set_ylabel("Base Correlation")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

    plt.suptitle(
        "Exp 4: Base Correlation Across Market Regimes",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main() -> dict:
    """Run Experiment 4: Robustness Across Market Regimes."""
    print("\n" + "="*70)
    print("EXPERIMENT 4: Robustness Across Market Regimes")
    print("="*70)

    # Load data for all regimes — use 30 names for tractable runtime
    all_snapshots = load_experiment_data("exp4", n_names=30)

    tranche_specs = [TrancheSpec(a, d) for a, d in CDX_IG_TRANCHES]
    regime_results = []

    for regime, snapshot in all_snapshots.items():
        res = run_regime_calibration(
            regime=regime,
            snapshot=snapshot,
            n_paths_market=15000,
            n_paths_calib=8000,
            seed=42,
        )
        regime_results.append(res)

    # Summary table
    print("\n" + "="*70)
    print("EXPERIMENT 4 SUMMARY TABLE")
    print("="*70)
    print(f"\n{'Regime':<25} {'1G Mean Err':>12} {'2G Mean Err':>12} "
          f"{'2G Better':>10} {'1G Obj':>10} {'2G Obj':>10}")

    for res in regime_results:
        regime = res["regime"].replace("_", " ")
        e1 = np.mean(res["n1_errors"])
        e2 = np.mean(res["n2_errors"])
        better = "YES" if e2 < e1 else "NO"
        print(f"  {regime:<23} {e1:>12.4%} {e2:>12.4%} {better:>10} "
              f"{res['obj_n1']:>10.6f} {res['obj_n2']:>10.6f}")

    # Generate plots
    print("\nGenerating plots...")
    plot_regime_comparison(
        regime_results,
        tranche_specs,
        RESULTS_DIR / "exp4_regime_comparison.png",
    )

    # Save results
    rows = []
    for res in regime_results:
        for i, t in enumerate(tranche_specs):
            rows.append({
                "regime": res["regime"],
                "tranche": t.name,
                "attachment": t.attachment,
                "detachment": t.detachment,
                "market_prot_pv": res["market_prices"][i]["protection_pv"],
                "n1_prot_pv": res["model_prices_n1"][i]["protection_pv"],
                "n2_prot_pv": res["model_prices_n2"][i]["protection_pv"],
                "n1_rel_error": res["n1_errors"][i],
                "n2_rel_error": res["n2_errors"][i],
                "market_bc": res["market_bc"][i],
                "n1_bc": res["n1_bc"][i],
                "n2_bc": res["n2_bc"][i],
                "n1_gamma": res["params_n1"].gammas[0],
                "n1_lambda": res["params_n1"].lambdas[0],
                "n2_gamma1": res["params_n2"].gammas[0],
                "n2_lambda1": res["params_n2"].lambdas[0],
                "n2_gamma2": res["params_n2"].gammas[1],
                "n2_lambda2": res["params_n2"].lambdas[1],
            })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp4_robustness_results.csv", index=False)
    print(f"  Saved: {RESULTS_DIR / 'exp4_robustness_results.csv'}")

    return {"regime_results": regime_results}


if __name__ == "__main__":
    results = main()
