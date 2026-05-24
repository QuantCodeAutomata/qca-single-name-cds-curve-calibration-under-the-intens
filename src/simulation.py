"""
Monte Carlo simulation engine for the Intensity Gamma model.

Simulates:
1. Common business-time process I_t paths via gamma increments
2. Default times T_i via exponential thresholds V_i ~ Exp(1)
3. Portfolio loss processes for tranche pricing

The default time T_i is the first time the cumulative intensity
    H_i(t) = integral_0^t c_i(s) dI_s
exceeds V_i ~ Exp(1).

For piecewise-constant c_i(t), H_i(t) = sum_{k: t_k <= t} c_{i,k} * (I_{t_k} - I_{t_{k-1}})
plus the partial contribution from the current interval.

# Custom — Context7 found no library equivalent (paper Section 4, Monte Carlo validation)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.intensity_gamma import MultigammaParams


def simulate_gamma_increments(
    n_paths: int,
    nodes: np.ndarray,
    params: MultigammaParams,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate increments of the common business-time process I_t.

    For each interval (t_{k-1}, t_k], the increment is:
        Delta_I_k = a * Delta_k + sum_ell G_k^{(ell)}

    where G_k^{(ell)} ~ Gamma(gamma_ell * Delta_k, lambda_ell).

    Parameters
    ----------
    n_paths : int
        Number of Monte Carlo paths.
    nodes : np.ndarray
        Time nodes [t_0, t_1, ..., t_K]. Shape (K+1,).
    params : MultigammaParams
        Business-time process parameters.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Business-time increments, shape (n_paths, K).
        delta_I[path, k] = I_{t_{k+1}} - I_{t_k}.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    K = len(nodes) - 1
    deltas = np.diff(nodes)  # Delta_k = t_k - t_{k-1}, shape (K,)

    # Deterministic drift contribution: a * Delta_k
    drift = params.a * deltas  # shape (K,)

    # Gamma component contributions
    gamma_contrib = np.zeros((n_paths, K))
    for gamma_ell, lambda_ell in zip(params.gammas, params.lambdas):
        # G_k^{(ell)} ~ Gamma(gamma_ell * Delta_k, lambda_ell)
        # numpy parameterization: Gamma(shape, scale) where scale = 1/lambda
        for k in range(K):
            shape_k = gamma_ell * deltas[k]
            scale_k = 1.0 / lambda_ell
            gamma_contrib[:, k] += rng.gamma(shape_k, scale_k, size=n_paths)

    # Total increments: drift + gamma contributions
    delta_I = drift[np.newaxis, :] + gamma_contrib  # shape (n_paths, K)

    return delta_I


def simulate_business_time_paths(
    n_paths: int,
    nodes: np.ndarray,
    params: MultigammaParams,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate cumulative business-time process I_t at each node.

    Parameters
    ----------
    n_paths : int
        Number of Monte Carlo paths.
    nodes : np.ndarray
        Time nodes [t_0, t_1, ..., t_K]. Shape (K+1,).
    params : MultigammaParams
        Business-time process parameters.
    rng : np.random.Generator, optional
        Random number generator.

    Returns
    -------
    np.ndarray
        Cumulative business time at nodes, shape (n_paths, K+1).
        I_paths[:, 0] = 0 by convention.
    """
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)
    I_paths = np.zeros((n_paths, len(nodes)))
    I_paths[:, 1:] = np.cumsum(delta_I, axis=1)
    return I_paths


def compute_cumulative_intensities(
    delta_I: np.ndarray,
    c_vec: np.ndarray,
) -> np.ndarray:
    """
    Compute cumulative intensity H_i(t) = sum_{k<=t} c_{i,k} * Delta_I_k.

    Parameters
    ----------
    delta_I : np.ndarray
        Business-time increments, shape (n_paths, K).
    c_vec : np.ndarray
        Piecewise-constant intensities c_{i,k}, shape (K,).

    Returns
    -------
    np.ndarray
        Cumulative intensities at each node boundary, shape (n_paths, K+1).
        H[:, 0] = 0 by convention.
    """
    # H_i at end of interval k: H[:, k+1] = H[:, k] + c_{i,k} * delta_I[:, k]
    H = np.zeros((delta_I.shape[0], delta_I.shape[1] + 1))
    for k in range(delta_I.shape[1]):
        H[:, k + 1] = H[:, k] + c_vec[k] * delta_I[:, k]
    return H


def simulate_default_times(
    delta_I: np.ndarray,
    c_matrix: np.ndarray,
    nodes: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate default times for all names given business-time increments.

    Default time T_i = first t such that H_i(t) >= V_i, where V_i ~ Exp(1).

    Parameters
    ----------
    delta_I : np.ndarray
        Business-time increments, shape (n_paths, K).
    c_matrix : np.ndarray
        Calibrated intensities for all names, shape (n_names, K).
    nodes : np.ndarray
        Time nodes [t_0, t_1, ..., t_K]. Shape (K+1,).
    rng : np.random.Generator, optional
        Random number generator.

    Returns
    -------
    np.ndarray
        Default times, shape (n_paths, n_names).
        Inf means no default within the simulation horizon.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_paths, K = delta_I.shape
    n_names = c_matrix.shape[0]
    T_max = nodes[-1]

    # Draw exponential thresholds V_i ~ Exp(1), shape (n_paths, n_names)
    V = rng.exponential(1.0, size=(n_paths, n_names))

    # Default times initialized to infinity (no default)
    default_times = np.full((n_paths, n_names), np.inf)

    # Cumulative intensities H_i(t_k) for all names, shape (n_paths, n_names, K+1)
    # Process interval by interval to save memory
    H_current = np.zeros((n_paths, n_names))  # H at start of current interval

    for k in range(K):
        # Increment in H for each name in this interval
        # delta_H[:, i] = c_{i,k} * delta_I[:, k]
        delta_H = c_matrix[:, k][np.newaxis, :] * delta_I[:, k][:, np.newaxis]
        H_next = H_current + delta_H

        # Check which paths/names cross threshold in this interval
        # Default occurs if H_current < V <= H_next
        crossed = (H_current < V) & (V <= H_next)

        # For crossed paths, interpolate default time within interval
        # H(t) = H_current + c_{i,k} * (I_t - I_{t_k-1})
        # At default: H_current + c_{i,k} * dI_needed = V
        # dI_needed = (V - H_current) / c_{i,k}
        # Fraction of interval: dI_needed / delta_I[:, k]
        # Default time: t_{k-1} + fraction * Delta_k
        t_k_minus_1 = nodes[k]
        delta_k = nodes[k + 1] - nodes[k]

        # Avoid division by zero for c=0 intervals
        c_k = c_matrix[:, k]  # shape (n_names,)
        dI_k = delta_I[:, k]  # shape (n_paths,)

        for i in range(n_names):
            if c_k[i] <= 0:
                continue
            mask = crossed[:, i]
            if not np.any(mask):
                continue
            # Fraction of business-time increment needed
            dI_needed = (V[mask, i] - H_current[mask, i]) / c_k[i]
            # Fraction of calendar time (linear interpolation)
            frac = np.clip(dI_needed / np.maximum(dI_k[mask], 1e-15), 0.0, 1.0)
            default_times[mask, i] = t_k_minus_1 + frac * delta_k

        H_current = H_next

    return default_times


def estimate_survival_mc(
    default_times: np.ndarray,
    nodes: np.ndarray,
) -> np.ndarray:
    """
    Estimate marginal survival probabilities from simulated default times.

    S_i(t_k) = P(T_i > t_k) estimated as fraction of paths with T_i > t_k.

    Parameters
    ----------
    default_times : np.ndarray
        Default times, shape (n_paths, n_names).
    nodes : np.ndarray
        Time nodes at which to estimate survival. Shape (K+1,).

    Returns
    -------
    np.ndarray
        Estimated survival probabilities, shape (n_names, K+1).
    """
    n_paths, n_names = default_times.shape
    K = len(nodes) - 1

    survivals = np.zeros((n_names, K + 1))
    for k, t in enumerate(nodes):
        survivals[:, k] = np.mean(default_times > t, axis=0)

    return survivals


def simulate_portfolio_loss(
    delta_I: np.ndarray,
    c_matrix: np.ndarray,
    nodes: np.ndarray,
    recovery_rates: np.ndarray,
    weights: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate portfolio loss process for tranche pricing.

    Parameters
    ----------
    delta_I : np.ndarray
        Business-time increments, shape (n_paths, K).
    c_matrix : np.ndarray
        Calibrated intensities for all names, shape (n_names, K).
    nodes : np.ndarray
        Time nodes [t_0, t_1, ..., t_K]. Shape (K+1,).
    recovery_rates : np.ndarray
        Recovery rates for each name, shape (n_names,).
    weights : np.ndarray
        Portfolio weights (notional fractions) for each name, shape (n_names,).
    rng : np.random.Generator, optional
        Random number generator.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        - default_times: shape (n_paths, n_names)
        - portfolio_loss_at_nodes: shape (n_paths, K+1)
          Cumulative portfolio loss fraction at each node.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)

    n_paths = delta_I.shape[0]
    K = len(nodes) - 1
    loss_given_default = weights * (1.0 - recovery_rates)  # shape (n_names,)

    portfolio_loss = np.zeros((n_paths, K + 1))
    for k, t in enumerate(nodes):
        # Loss = sum over defaulted names of LGD * weight
        defaulted = default_times <= t  # shape (n_paths, n_names)
        portfolio_loss[:, k] = defaulted @ loss_given_default

    return default_times, portfolio_loss


def run_mc_validation(
    survival_curves: Dict[str, np.ndarray],
    nodes: np.ndarray,
    params: MultigammaParams,
    calibration_results: dict,
    n_paths: int = 50000,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Validate analytic survival curves against Monte Carlo estimates.

    Parameters
    ----------
    survival_curves : dict
        Market survival curves, mapping name -> array of shape (K+1,).
    nodes : np.ndarray
        Time nodes. Shape (K+1,).
    params : MultigammaParams
        Business-time process parameters.
    calibration_results : dict
        Calibration results from calibrate_portfolio().
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Mapping from name to dict with keys:
        'analytic', 'mc_estimate', 'mc_std_error', 'mc_error'.
    """
    rng = np.random.default_rng(seed)

    # Simulate business-time increments
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)

    # Build c_matrix from calibration results
    names = list(calibration_results.keys())
    K = len(nodes) - 1
    c_matrix = np.array([calibration_results[n].c_vec for n in names])

    # Simulate default times
    default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)

    # Estimate survival probabilities
    mc_survivals = estimate_survival_mc(default_times, nodes)

    # Compile results
    validation = {}
    for i, name in enumerate(names):
        analytic = calibration_results[name].analytic_survivals
        mc_est = mc_survivals[i]
        # Standard error: sqrt(p*(1-p)/n)
        mc_se = np.sqrt(mc_est * (1 - mc_est) / n_paths)
        mc_error = np.abs(mc_est - analytic)

        validation[name] = {
            "analytic": analytic,
            "mc_estimate": mc_est,
            "mc_std_error": mc_se,
            "mc_error": mc_error,
        }

    return validation
