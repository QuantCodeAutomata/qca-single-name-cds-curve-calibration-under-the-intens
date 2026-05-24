"""
Experiment 1: Single-Name CDS Curve Calibration Under the Intensity Gamma Model.

Validates that the IG framework can match each single-name CDS-implied survival
curve at calibration nodes for all names in a portfolio.

Key objectives:
1. Confirm exact/near-exact calibration at nodes for all names
2. Verify Newton-Raphson stability and speed
3. Document and compare the Eq. (4.2) typo vs. corrected form
4. Validate analytic survival against Monte Carlo estimates
5. Test under n=1 and n=2 gamma components
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_data import load_experiment_data
from src.calibration import (
    CalibrationResult,
    calibrate_portfolio,
    calibration_summary,
    compare_typo_vs_corrected,
)
from src.intensity_gamma import MultigammaParams
from src.simulation import run_mc_validation

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_exp1_calibration(
    params: MultigammaParams,
    snapshot: dict,
    label: str,
    n_paths_mc: int = 30000,
    seed: int = 42,
) -> dict:
    """
    Run single-name calibration experiment for a given parameter set.

    Parameters
    ----------
    params : MultigammaParams
        Business-time process parameters.
    snapshot : dict
        Market data snapshot.
    label : str
        Label for this run (e.g., 'n=1' or 'n=2').
    n_paths_mc : int
        Number of Monte Carlo paths for validation.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Experiment results.
    """
    print(f"\n{'='*60}")
    print(f"Exp 1: Single-Name Calibration [{label}]")
    print(f"  a={params.a}, gammas={params.gammas}, lambdas={params.lambdas}")
    print(f"  n_names={snapshot['n_names']}, nodes={snapshot['nodes']}")
    print(f"{'='*60}")

    survival_curves = snapshot["survival_curves"]
    nodes = snapshot["nodes"]

    # Step 1: Calibrate all names
    t0 = time.perf_counter()
    calib_results = calibrate_portfolio(survival_curves, nodes, params)
    t_calib = time.perf_counter() - t0

    summary = calibration_summary(calib_results)
    print(f"\nCalibration Summary [{label}]:")
    print(f"  n_names: {summary['n_names']}")
    print(f"  max_node_error: {summary['max_node_error']:.2e}")
    print(f"  mean_node_error: {summary['mean_node_error']:.2e}")
    print(f"  total_time: {summary['total_elapsed_seconds']:.3f}s")
    print(f"  mean_time_per_name: {summary['mean_elapsed_per_name']*1000:.2f}ms")
    print(f"  all_converged: {summary['all_converged']}")

    # Step 2: Monte Carlo validation
    print(f"\nRunning MC validation with {n_paths_mc} paths...")
    t0 = time.perf_counter()
    mc_validation = run_mc_validation(
        survival_curves=survival_curves,
        nodes=nodes,
        params=params,
        calibration_results=calib_results,
        n_paths=n_paths_mc,
        seed=seed,
    )
    t_mc = time.perf_counter() - t0
    print(f"  MC simulation time: {t_mc:.2f}s")

    # Compute MC error statistics
    mc_errors = []
    for name, val in mc_validation.items():
        mc_errors.append(val["mc_error"][1:])  # Skip t=0

    mc_errors = np.concatenate(mc_errors)
    mc_se_all = np.concatenate([
        v["mc_std_error"][1:] for v in mc_validation.values()
    ])

    print(f"\nMC Validation Summary [{label}]:")
    print(f"  max MC error: {np.max(mc_errors):.4f}")
    print(f"  mean MC error: {np.mean(mc_errors):.4f}")
    print(f"  mean MC std error: {np.mean(mc_se_all):.4f}")
    print(f"  errors within 3-sigma: {np.mean(mc_errors < 3*mc_se_all):.1%}")

    # Step 3: Compare typo vs. corrected Eq. (4.2)
    print(f"\nEq. (4.2) Typo Comparison [{label}]:")
    # Use first name, first interval as example
    first_name = list(survival_curves.keys())[0]
    first_survivals = survival_curves[first_name]
    delta_0 = nodes[1] - nodes[0]
    log_q_0 = np.log(first_survivals[1] / first_survivals[0])

    typo_comparison = compare_typo_vs_corrected(log_q_0, delta_0, params)
    print(f"  log_q_market: {log_q_0:.6f}")
    print(f"  c_corrected: {typo_comparison['c_corrected']:.6f}")
    print(f"  c_typo: {typo_comparison['c_typo']:.6f}")
    print(f"  residual_corrected: {typo_comparison['residual_corrected']:.2e}")
    print(f"  residual_typo: {typo_comparison['residual_typo']:.2e}")
    print(f"  c_ratio (typo/corrected): {typo_comparison['c_ratio']:.4f}")

    return {
        "label": label,
        "params": params,
        "calib_results": calib_results,
        "summary": summary,
        "mc_validation": mc_validation,
        "mc_errors": mc_errors,
        "mc_se_all": mc_se_all,
        "typo_comparison": typo_comparison,
        "t_calib": t_calib,
        "t_mc": t_mc,
    }


def plot_calibration_results(
    results_list: list,
    snapshot: dict,
    save_path: Path,
) -> None:
    """
    Plot calibration results: analytic vs. market survival curves.

    Parameters
    ----------
    results_list : list
        List of experiment result dicts.
    snapshot : dict
        Market data snapshot.
    save_path : Path
        Path to save the figure.
    """
    nodes = snapshot["nodes"]
    names = list(snapshot["survival_curves"].keys())[:5]  # Show first 5 names

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, name in enumerate(names):
        ax = axes[idx]
        market_s = snapshot["survival_curves"][name]
        ax.plot(nodes, market_s, "ko-", label="Market", markersize=8, linewidth=2)

        for res in results_list:
            calib = res["calib_results"][name]
            ax.plot(
                nodes,
                calib.analytic_survivals,
                "--",
                label=f"IG [{res['label']}]",
                linewidth=1.5,
            )

        ax.set_title(f"{name}", fontsize=10)
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel("Survival Probability")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

    # Last panel: calibration error distribution
    ax = axes[5]
    for res in results_list:
        errors = np.concatenate([
            r.node_errors[1:] for r in res["calib_results"].values()
        ])
        ax.hist(
            np.log10(errors + 1e-16),
            bins=50,
            alpha=0.6,
            label=f"IG [{res['label']}]",
        )
    ax.set_xlabel("log10(|Analytic - Market|)")
    ax.set_ylabel("Count")
    ax.set_title("Calibration Error Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        "Exp 1: Single-Name CDS Calibration - Analytic vs. Market Survival Curves",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_mc_validation(
    results: dict,
    snapshot: dict,
    save_path: Path,
) -> None:
    """
    Plot Monte Carlo validation: analytic vs. MC survival curves.

    Parameters
    ----------
    results : dict
        Experiment results.
    snapshot : dict
        Market data snapshot.
    save_path : Path
        Path to save the figure.
    """
    nodes = snapshot["nodes"]
    mc_val = results["mc_validation"]
    names = list(mc_val.keys())[:6]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, name in enumerate(names):
        ax = axes[idx]
        val = mc_val[name]

        ax.plot(nodes, val["analytic"], "b-o", label="Analytic", linewidth=2)
        ax.errorbar(
            nodes,
            val["mc_estimate"],
            yerr=2 * val["mc_std_error"],
            fmt="r--s",
            label="MC ± 2σ",
            linewidth=1.5,
            capsize=4,
        )

        ax.set_title(f"{name}", fontsize=10)
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel("Survival Probability")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

    plt.suptitle(
        f"Exp 1: MC Validation [{results['label']}] - Analytic vs. Monte Carlo",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_typo_comparison(
    params_list: list,
    snapshot: dict,
    save_path: Path,
) -> None:
    """
    Plot comparison of corrected vs. typo Eq. (4.2) across different c values.

    Parameters
    ----------
    params_list : list
        List of MultigammaParams to compare.
    snapshot : dict
        Market data snapshot.
    save_path : Path
        Path to save the figure.
    """
    from src.intensity_gamma import log_interval_survival, log_interval_survival_typo

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    c_range = np.linspace(0.001, 2.0, 200)
    delta = 1.0  # 1-year interval

    for params in params_list:
        label = f"n={params.n_components}"
        log_q_corrected = [log_interval_survival(c, delta, params) for c in c_range]
        log_q_typo = [log_interval_survival_typo(c, delta, params) for c in c_range]

        axes[0].plot(c_range, log_q_corrected, label=f"Corrected [{label}]")
        axes[0].plot(c_range, log_q_typo, "--", label=f"Typo [{label}]")

        diff = np.array(log_q_corrected) - np.array(log_q_typo)
        axes[1].plot(c_range, diff, label=f"Difference [{label}]")

    axes[0].set_xlabel("Intensity c")
    axes[0].set_ylabel("log q (interval survival)")
    axes[0].set_title("Corrected vs. Typo Eq. (4.2): log Survival")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Intensity c")
    axes[1].set_ylabel("log q (corrected) - log q (typo)")
    axes[1].set_title("Difference: Corrected - Typo")
    axes[1].axhline(0, color="k", linestyle="--", alpha=0.5)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(
        "Exp 1: Equation (4.2) Typo Analysis",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def save_results_table(
    results_list: list,
    save_path: Path,
) -> pd.DataFrame:
    """
    Save calibration results to CSV.

    Parameters
    ----------
    results_list : list
        List of experiment result dicts.
    save_path : Path
        Path to save CSV.

    Returns
    -------
    pd.DataFrame
        Results table.
    """
    rows = []
    for res in results_list:
        for name, calib in res["calib_results"].items():
            for k, (c_k, err_k) in enumerate(
                zip(calib.c_vec, calib.node_errors[1:])
            ):
                rows.append({
                    "model": res["label"],
                    "name": name,
                    "interval": k + 1,
                    "c_ik": c_k,
                    "node_error": err_k,
                    "solver_method": calib.solver_methods[k],
                    "solver_iterations": calib.solver_iterations[k],
                })

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"  Saved: {save_path}")
    return df


def main() -> None:
    """Run Experiment 1: Single-Name CDS Curve Calibration."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Single-Name CDS Curve Calibration")
    print("="*70)

    # Load data
    snapshot = load_experiment_data("exp1", n_names=125, seed=42)
    print(f"\nLoaded snapshot: {snapshot['index']}, {snapshot['date']}")
    print(f"  n_names: {snapshot['n_names']}")
    print(f"  nodes: {snapshot['nodes']}")
    print(f"  regime: {snapshot['regime']}")

    # Define parameter sets to test
    # n=1: one gamma component
    params_n1 = MultigammaParams(a=1.0, gammas=[0.5], lambdas=[2.0])
    # n=2: two gamma components
    params_n2 = MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])
    # Additional parameter sets for robustness
    params_n1_alt = MultigammaParams(a=1.0, gammas=[1.0], lambdas=[3.0])
    params_n2_alt = MultigammaParams(a=1.0, gammas=[0.5, 0.5], lambdas=[2.0, 8.0])

    param_sets = [
        (params_n1, "n=1 (γ=0.5, λ=2.0)"),
        (params_n2, "n=2 (γ=[0.3,0.8], λ=[1.5,5.0])"),
        (params_n1_alt, "n=1 alt (γ=1.0, λ=3.0)"),
        (params_n2_alt, "n=2 alt (γ=[0.5,0.5], λ=[2.0,8.0])"),
    ]

    results_list = []
    for params, label in param_sets:
        res = run_exp1_calibration(
            params=params,
            snapshot=snapshot,
            label=label,
            n_paths_mc=20000,
            seed=42,
        )
        results_list.append(res)

    # Generate plots
    print("\nGenerating plots...")
    plot_calibration_results(
        results_list[:2],  # Show n=1 and n=2
        snapshot,
        RESULTS_DIR / "exp1_calibration_curves.png",
    )

    plot_mc_validation(
        results_list[0],  # n=1 MC validation
        snapshot,
        RESULTS_DIR / "exp1_mc_validation_n1.png",
    )

    plot_mc_validation(
        results_list[1],  # n=2 MC validation
        snapshot,
        RESULTS_DIR / "exp1_mc_validation_n2.png",
    )

    plot_typo_comparison(
        [params_n1, params_n2],
        snapshot,
        RESULTS_DIR / "exp1_typo_comparison.png",
    )

    # Save results table
    df = save_results_table(
        results_list,
        RESULTS_DIR / "exp1_calibration_results.csv",
    )

    # Print final summary
    print("\n" + "="*60)
    print("EXPERIMENT 1 SUMMARY")
    print("="*60)
    for res in results_list:
        s = res["summary"]
        print(f"\n[{res['label']}]")
        print(f"  Max node error: {s['max_node_error']:.2e}")
        print(f"  Mean node error: {s['mean_node_error']:.2e}")
        print(f"  All converged: {s['all_converged']}")
        print(f"  Total calib time: {s['total_elapsed_seconds']:.3f}s")
        print(f"  Mean time/name: {s['mean_elapsed_per_name']*1000:.2f}ms")
        mc_err = res["mc_errors"]
        mc_se = res["mc_se_all"]
        print(f"  MC max error: {np.max(mc_err):.4f}")
        print(f"  MC within 3σ: {np.mean(mc_err < 3*mc_se):.1%}")

    return results_list


if __name__ == "__main__":
    results = main()
