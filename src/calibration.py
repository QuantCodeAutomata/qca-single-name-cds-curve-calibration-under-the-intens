"""
Single-name CDS curve calibration for the Intensity Gamma model.

For each interval k, solve the scalar equation:
    log q_{i,k} = -a * c * Delta_k - sum_ell gamma_ell * Delta_k * log(1 + c/lambda_ell)

for c_{i,k} >= 0, given the market interval survival q_{i,k}.

Uses Newton-Raphson with analytic derivative, falling back to Brent's method
if Newton fails or leaves the admissible region c >= 0.

# Using scipy.optimize.newton and scipy.optimize.brentq — Context7 confirmed
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, newton

from src.intensity_gamma import (
    MultigammaParams,
    analytic_survival_curve,
    d_log_survival_dc,
    log_interval_survival,
)


@dataclass
class CalibrationResult:
    """
    Result of single-name CDS calibration.

    Attributes
    ----------
    name : str
        Reference entity name.
    c_vec : np.ndarray
        Calibrated intensities c_{i,k} for each interval.
    analytic_survivals : np.ndarray
        Analytic survival probabilities at calibration nodes.
    market_survivals : np.ndarray
        Market survival probabilities at calibration nodes.
    node_errors : np.ndarray
        Absolute errors |S_analytic(t_k) - S_market(t_k)| at each node.
    solver_iterations : List[int]
        Number of solver iterations per interval.
    solver_methods : List[str]
        Solver method used per interval ('newton' or 'brent').
    elapsed_seconds : float
        Total calibration time in seconds.
    converged : bool
        Whether all intervals converged successfully.
    """
    name: str
    c_vec: np.ndarray
    analytic_survivals: np.ndarray
    market_survivals: np.ndarray
    node_errors: np.ndarray
    solver_iterations: List[int] = field(default_factory=list)
    solver_methods: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    converged: bool = True


def _objective_and_grad(
    c: float,
    log_q_market: float,
    delta: float,
    params: MultigammaParams,
) -> Tuple[float, float]:
    """
    Compute objective f(c) = log_q_model(c) - log_q_market and its derivative.

    Parameters
    ----------
    c : float
        Current intensity value.
    log_q_market : float
        Log of market interval survival.
    delta : float
        Interval length in years.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    Tuple[float, float]
        (f(c), f'(c))
    """
    f = log_interval_survival(c, delta, params) - log_q_market
    fp = d_log_survival_dc(c, delta, params)
    return f, fp


def calibrate_single_interval(
    log_q_market: float,
    delta: float,
    params: MultigammaParams,
    c_init: float = 0.1,
    tol: float = 1e-12,
    max_iter: int = 100,
    c_max: float = 1000.0,
) -> Tuple[float, int, str]:
    """
    Solve for c_{i,k} in a single interval using Newton-Raphson with Brent fallback.

    Solves: log_q_model(c) = log_q_market  for c >= 0.

    Parameters
    ----------
    log_q_market : float
        Log of market interval survival q_{i,k} = S(t_k)/S(t_{k-1}).
    delta : float
        Interval length Delta_k in years.
    params : MultigammaParams
        Business-time process parameters.
    c_init : float
        Initial guess for Newton-Raphson.
    tol : float
        Convergence tolerance.
    max_iter : int
        Maximum Newton iterations.
    c_max : float
        Upper bound for Brent fallback search.

    Returns
    -------
    Tuple[float, int, str]
        (c_solution, n_iterations, method_used)
    """
    # Handle trivial case: q = 1 (no default risk in interval)
    if log_q_market >= 0.0:
        return 0.0, 0, "trivial"

    # Ensure log_q_market is finite
    if not np.isfinite(log_q_market):
        raise ValueError(f"log_q_market is not finite: {log_q_market}")

    def f(c: float) -> float:
        return log_interval_survival(c, delta, params) - log_q_market

    def fprime(c: float) -> float:
        return d_log_survival_dc(c, delta, params)

    # Try Newton-Raphson first
    try:
        c_sol, result = newton(
            f,
            c_init,
            fprime=fprime,
            tol=tol,
            maxiter=max_iter,
            full_output=True,
        )
        if c_sol >= 0 and np.isfinite(c_sol) and abs(f(c_sol)) < tol * 100:
            return c_sol, result.iterations, "newton"
    except (RuntimeError, ValueError):
        pass

    # Fallback to Brent's method
    # Find bracket: f(0) > 0 (since log_q_market < 0 and f(0) = -log_q_market > 0)
    # f(c_max) should be < 0 for large enough c_max
    f_lo = f(0.0)
    f_hi = f(c_max)

    # Expand upper bound if needed
    c_upper = c_max
    while f_hi > 0 and c_upper < 1e8:
        c_upper *= 10
        f_hi = f(c_upper)

    if f_lo * f_hi > 0:
        # Cannot bracket; return best Newton attempt or small positive value
        warnings.warn(
            f"Cannot bracket root for log_q_market={log_q_market:.6f}, "
            f"delta={delta:.4f}. Using c=0."
        )
        return 0.0, 0, "failed"

    c_sol, result = brentq(f, 0.0, c_upper, xtol=tol, full_output=True)
    return c_sol, result.iterations, "brent"


def calibrate_single_name(
    name: str,
    market_survivals: np.ndarray,
    nodes: np.ndarray,
    params: MultigammaParams,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> CalibrationResult:
    """
    Calibrate piecewise-constant intensities c_{i,k} for a single reference entity.

    Solves interval by interval: for each k, find c_{i,k} such that the model
    interval survival matches the market interval survival.

    Parameters
    ----------
    name : str
        Reference entity name.
    market_survivals : np.ndarray
        Market survival probabilities at nodes [S(t_0), S(t_1), ..., S(t_K)].
        S(t_0) = 1.0 by convention. Shape (K+1,).
    nodes : np.ndarray
        Time nodes [t_0, t_1, ..., t_K] with t_0=0. Shape (K+1,).
    params : MultigammaParams
        Business-time process parameters.
    tol : float
        Root-solver convergence tolerance.
    max_iter : int
        Maximum Newton iterations.

    Returns
    -------
    CalibrationResult
        Calibration result including c_vec, errors, and diagnostics.
    """
    t_start = time.perf_counter()

    K = len(nodes) - 1
    assert len(market_survivals) == K + 1, (
        f"market_survivals must have length K+1={K+1}, got {len(market_survivals)}"
    )
    assert market_survivals[0] == 1.0, "S(t_0) must be 1.0"
    assert np.all(market_survivals > 0), "All survival probabilities must be positive"
    assert np.all(np.diff(market_survivals) <= 0), (
        "Survival probabilities must be non-increasing"
    )

    c_vec = np.zeros(K)
    solver_iterations = []
    solver_methods = []
    converged = True

    for k in range(K):
        delta_k = nodes[k + 1] - nodes[k]
        q_market = market_survivals[k + 1] / market_survivals[k]
        log_q_market = np.log(q_market)

        # Use previous c as initial guess (warm start)
        c_init = c_vec[k - 1] if k > 0 and c_vec[k - 1] > 0 else 0.1

        try:
            c_k, n_iter, method = calibrate_single_interval(
                log_q_market=log_q_market,
                delta=delta_k,
                params=params,
                c_init=c_init,
                tol=tol,
                max_iter=max_iter,
            )
        except Exception as e:
            warnings.warn(f"Calibration failed for {name}, interval {k}: {e}")
            c_k, n_iter, method = 0.0, 0, "failed"
            converged = False

        c_vec[k] = max(c_k, 0.0)  # Enforce c >= 0
        solver_iterations.append(n_iter)
        solver_methods.append(method)

    # Reconstruct analytic survival curve
    analytic_survivals = analytic_survival_curve(c_vec, nodes, params)

    # Compute node errors
    node_errors = np.abs(analytic_survivals - market_survivals)

    elapsed = time.perf_counter() - t_start

    return CalibrationResult(
        name=name,
        c_vec=c_vec,
        analytic_survivals=analytic_survivals,
        market_survivals=market_survivals,
        node_errors=node_errors,
        solver_iterations=solver_iterations,
        solver_methods=solver_methods,
        elapsed_seconds=elapsed,
        converged=converged,
    )


def calibrate_portfolio(
    survival_curves: Dict[str, np.ndarray],
    nodes: np.ndarray,
    params: MultigammaParams,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> Dict[str, CalibrationResult]:
    """
    Calibrate all names in a portfolio.

    Parameters
    ----------
    survival_curves : dict
        Mapping from name to market survival probabilities at nodes.
        Each array has shape (K+1,) with S(t_0)=1.0.
    nodes : np.ndarray
        Time nodes [t_0, t_1, ..., t_K]. Shape (K+1,).
    params : MultigammaParams
        Business-time process parameters.
    tol : float
        Root-solver convergence tolerance.
    max_iter : int
        Maximum Newton iterations.

    Returns
    -------
    dict
        Mapping from name to CalibrationResult.
    """
    results = {}
    for name, survivals in survival_curves.items():
        results[name] = calibrate_single_name(
            name=name,
            market_survivals=survivals,
            nodes=nodes,
            params=params,
            tol=tol,
            max_iter=max_iter,
        )
    return results


def calibration_summary(results: Dict[str, CalibrationResult]) -> dict:
    """
    Summarize calibration results across a portfolio.

    Parameters
    ----------
    results : dict
        Mapping from name to CalibrationResult.

    Returns
    -------
    dict
        Summary statistics including max error, mean error, timing.
    """
    all_errors = np.concatenate([r.node_errors for r in results.values()])
    all_times = [r.elapsed_seconds for r in results.values()]
    all_converged = [r.converged for r in results.values()]

    return {
        "n_names": len(results),
        "max_node_error": float(np.max(all_errors)),
        "mean_node_error": float(np.mean(all_errors)),
        "total_elapsed_seconds": float(np.sum(all_times)),
        "mean_elapsed_per_name": float(np.mean(all_times)),
        "all_converged": all(all_converged),
        "n_failed": sum(1 for c in all_converged if not c),
    }


def compare_typo_vs_corrected(
    log_q_market: float,
    delta: float,
    params: MultigammaParams,
) -> dict:
    """
    Compare calibration results using the corrected vs. typo version of Eq. (4.2).

    The typo version uses exp(-a*Delta) instead of exp(-a*c*Delta).

    Parameters
    ----------
    log_q_market : float
        Log of market interval survival.
    delta : float
        Interval length in years.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    dict
        Comparison of c values and residuals for both versions.
    """
    from src.intensity_gamma import log_interval_survival_typo

    # Corrected version
    c_corrected, _, method_corrected = calibrate_single_interval(
        log_q_market, delta, params
    )
    residual_corrected = log_interval_survival(c_corrected, delta, params) - log_q_market

    # Typo version: solve log_q_typo(c) = log_q_market
    def f_typo(c: float) -> float:
        return log_interval_survival_typo(c, delta, params) - log_q_market

    try:
        c_typo = brentq(f_typo, 0.0, 1000.0, xtol=1e-12)
        residual_typo = f_typo(c_typo)
    except ValueError:
        c_typo = np.nan
        residual_typo = np.nan

    return {
        "c_corrected": c_corrected,
        "c_typo": c_typo,
        "residual_corrected": residual_corrected,
        "residual_typo": residual_typo,
        "method_corrected": method_corrected,
        "c_ratio": c_typo / c_corrected if c_corrected > 0 else np.nan,
    }
