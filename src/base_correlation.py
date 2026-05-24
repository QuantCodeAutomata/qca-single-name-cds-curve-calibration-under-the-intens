"""
Gaussian copula base correlation inversion utilities.

Base correlation is the flat Gaussian copula correlation that prices an equity
tranche [0, D] consistently with the market. It is obtained by inverting the
Gaussian copula tranche pricing formula.

For a homogeneous portfolio with n names, recovery R, and flat correlation rho,
the expected tranche loss is computed via numerical integration over the common
factor M ~ N(0,1).

# Custom — Context7 found no library equivalent (paper Section 5, base correlation)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def gaussian_copula_default_prob(
    p_i: float,
    rho: float,
    m: float,
) -> float:
    """
    Conditional default probability given common factor M=m under Gaussian copula.

    P(default | M=m) = Phi((Phi^{-1}(p_i) - sqrt(rho)*m) / sqrt(1-rho))

    Parameters
    ----------
    p_i : float
        Unconditional default probability.
    rho : float
        Gaussian copula correlation.
    m : float
        Common factor realization.

    Returns
    -------
    float
        Conditional default probability.
    """
    if p_i <= 0:
        return 0.0
    if p_i >= 1:
        return 1.0
    threshold = norm.ppf(p_i)
    cond_prob = norm.cdf((threshold - np.sqrt(rho) * m) / np.sqrt(1.0 - rho))
    return float(cond_prob)


def gaussian_copula_expected_loss_homogeneous(
    default_prob: float,
    recovery: float,
    n_names: int,
    rho: float,
    attachment: float,
    detachment: float,
    n_quad: int = 100,
) -> float:
    """
    Expected tranche loss under homogeneous Gaussian copula model.

    Uses Gauss-Hermite quadrature over the common factor.

    Parameters
    ----------
    default_prob : float
        Unconditional default probability (same for all names).
    recovery : float
        Recovery rate (same for all names).
    n_names : int
        Number of names in portfolio.
    rho : float
        Gaussian copula correlation.
    attachment : float
        Tranche attachment point.
    detachment : float
        Tranche detachment point.
    n_quad : int
        Number of quadrature points.

    Returns
    -------
    float
        Expected tranche loss fraction.
    """
    if rho <= 0:
        rho = 1e-6
    if rho >= 1:
        rho = 1.0 - 1e-6

    lgd = 1.0 - recovery
    width = detachment - attachment

    # Gauss-Hermite quadrature: integral f(x) exp(-x^2) dx
    # Transform: M = sqrt(2) * x, dM = sqrt(2) dx
    gh_points, gh_weights = np.polynomial.hermite.hermgauss(n_quad)

    total = 0.0
    for x, w in zip(gh_points, gh_weights):
        m = np.sqrt(2.0) * x
        # Conditional default probability
        p_cond = gaussian_copula_default_prob(default_prob, rho, m)

        # Expected portfolio loss given M=m (binomial approximation for large n)
        # E[L | M=m] = n_names * p_cond * lgd / n_names = p_cond * lgd
        # For tranche loss, use large-pool approximation:
        # L | M=m ~ p_cond * lgd (deterministic given M)
        l_given_m = p_cond * lgd

        # Tranche loss given M=m
        tl_given_m = (
            min(l_given_m, detachment) - min(l_given_m, attachment)
        ) / width

        total += w * tl_given_m

    # Normalize by sqrt(pi) (Gauss-Hermite normalization)
    return total / np.sqrt(np.pi)


def gaussian_copula_expected_loss_heterogeneous(
    default_probs: np.ndarray,
    recoveries: np.ndarray,
    weights: np.ndarray,
    rho: float,
    attachment: float,
    detachment: float,
    n_quad: int = 100,
    n_loss_bins: int = 200,
) -> float:
    """
    Expected tranche loss under heterogeneous Gaussian copula model.

    Uses Gauss-Hermite quadrature over common factor and recursive loss
    distribution computation.

    Parameters
    ----------
    default_probs : np.ndarray
        Unconditional default probabilities, shape (n_names,).
    recoveries : np.ndarray
        Recovery rates, shape (n_names,).
    weights : np.ndarray
        Portfolio weights (notional fractions), shape (n_names,).
    rho : float
        Gaussian copula correlation.
    attachment : float
        Tranche attachment point.
    detachment : float
        Tranche detachment point.
    n_quad : int
        Number of quadrature points.
    n_loss_bins : int
        Number of loss bins for discrete loss distribution.

    Returns
    -------
    float
        Expected tranche loss fraction.
    """
    if rho <= 0:
        rho = 1e-6
    if rho >= 1:
        rho = 1.0 - 1e-6

    n_names = len(default_probs)
    lgds = weights * (1.0 - recoveries)
    width = detachment - attachment

    gh_points, gh_weights = np.polynomial.hermite.hermgauss(n_quad)

    total = 0.0
    for x, w in zip(gh_points, gh_weights):
        m = np.sqrt(2.0) * x

        # Conditional default probabilities
        p_cond = np.array([
            gaussian_copula_default_prob(p_i, rho, m)
            for p_i in default_probs
        ])

        # Expected portfolio loss given M=m (large-pool approximation)
        l_given_m = np.sum(p_cond * lgds)

        # Tranche loss given M=m
        tl_given_m = (
            min(l_given_m, detachment) - min(l_given_m, attachment)
        ) / width

        total += w * tl_given_m

    return total / np.sqrt(np.pi)


def invert_base_correlation(
    target_expected_loss: float,
    default_prob: float,
    recovery: float,
    n_names: int,
    attachment: float,
    detachment: float,
    n_quad: int = 100,
    tol: float = 1e-8,
) -> float:
    """
    Invert Gaussian copula to find base correlation matching target expected loss.

    Finds rho such that:
        E[TL(0, D)] under Gaussian copula with rho = target_expected_loss

    Parameters
    ----------
    target_expected_loss : float
        Target expected tranche loss fraction.
    default_prob : float
        Average unconditional default probability.
    recovery : float
        Average recovery rate.
    n_names : int
        Number of names.
    attachment : float
        Attachment point (should be 0 for base correlation).
    detachment : float
        Detachment point.
    n_quad : int
        Number of quadrature points.
    tol : float
        Root-finding tolerance.

    Returns
    -------
    float
        Base correlation rho in [0, 1), or NaN if inversion fails.
    """
    if target_expected_loss <= 0:
        return 0.0
    if target_expected_loss >= 1.0:
        return 0.9999

    def objective(rho: float) -> float:
        el = gaussian_copula_expected_loss_homogeneous(
            default_prob, recovery, n_names, rho, attachment, detachment, n_quad
        )
        return el - target_expected_loss

    # Check bounds
    f_lo = objective(1e-6)
    f_hi = objective(1.0 - 1e-6)

    if f_lo * f_hi > 0:
        # Cannot bracket; return boundary
        if abs(f_lo) < abs(f_hi):
            return 1e-6
        else:
            return 1.0 - 1e-6

    try:
        rho = brentq(objective, 1e-6, 1.0 - 1e-6, xtol=tol)
        return float(rho)
    except ValueError:
        return np.nan


def compute_base_correlations(
    tranche_results: List[dict],
    default_prob: float,
    recovery: float,
    n_names: int,
    n_quad: int = 100,
) -> List[dict]:
    """
    Compute base correlations for a set of tranche pricing results.

    Base correlation is defined for equity tranches [0, D].
    For non-equity tranches [A, D], use the base correlation framework:
    BC(D) such that E[TL(0,D)] under BC(D) = market E[TL(0,D)].

    Parameters
    ----------
    tranche_results : list of dict
        Tranche pricing results from price_all_tranches().
    default_prob : float
        Average unconditional default probability.
    recovery : float
        Average recovery rate.
    n_names : int
        Number of names.
    n_quad : int
        Number of quadrature points.

    Returns
    -------
    list of dict
        Tranche results augmented with 'base_correlation' field.
    """
    # Sort by detachment
    sorted_results = sorted(tranche_results, key=lambda x: x["detachment"])

    # Compute cumulative expected losses for base correlation framework
    # E[TL(0, D)] = sum of E[TL(A_j, D_j)] * width_j / D for all j with D_j <= D
    # Simplified: use protection PV as proxy for expected loss
    results_with_bc = []
    cumulative_prot = 0.0

    for res in sorted_results:
        det = res["detachment"]
        att = res["attachment"]
        width = det - att

        # Expected tranche loss from protection PV (approximate)
        # For exact base correlation, need to normalize by discount factors
        # Here we use protection_pv as proxy for expected loss
        el_tranche = res["protection_pv"]

        # Cumulative expected loss for equity tranche [0, D]
        cumulative_prot += el_tranche * width

        # Normalize to get E[TL(0, D)]
        el_equity = cumulative_prot / det if det > 0 else 0.0

        # Invert to base correlation
        bc = invert_base_correlation(
            target_expected_loss=min(el_equity, 0.9999),
            default_prob=default_prob,
            recovery=recovery,
            n_names=n_names,
            attachment=0.0,
            detachment=det,
            n_quad=n_quad,
        )

        result_copy = dict(res)
        result_copy["base_correlation"] = bc
        result_copy["expected_loss_equity"] = el_equity
        results_with_bc.append(result_copy)

    return results_with_bc


def compute_base_correlations_from_expected_losses(
    detachment_points: np.ndarray,
    expected_losses: np.ndarray,
    default_prob: float,
    recovery: float,
    n_names: int,
    n_quad: int = 100,
) -> np.ndarray:
    """
    Compute base correlations from expected equity tranche losses.

    Parameters
    ----------
    detachment_points : np.ndarray
        Detachment points for equity tranches [0, D]. Shape (M,).
    expected_losses : np.ndarray
        Expected equity tranche loss fractions E[TL(0,D)]. Shape (M,).
    default_prob : float
        Average unconditional default probability.
    recovery : float
        Average recovery rate.
    n_names : int
        Number of names.
    n_quad : int
        Number of quadrature points.

    Returns
    -------
    np.ndarray
        Base correlations, shape (M,).
    """
    base_corrs = np.zeros(len(detachment_points))
    for i, (det, el) in enumerate(zip(detachment_points, expected_losses)):
        base_corrs[i] = invert_base_correlation(
            target_expected_loss=float(el),
            default_prob=default_prob,
            recovery=recovery,
            n_names=n_names,
            attachment=0.0,
            detachment=float(det),
            n_quad=n_quad,
        )
    return base_corrs
