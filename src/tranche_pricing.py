"""
Tranche pricing engine for the Intensity Gamma model.

Prices CDO tranches using Monte Carlo simulation of portfolio loss processes.
Implements standard premium and protection leg cash-flow logic.

Tranche payoff:
- Protection leg: pays (min(L(t), D) - min(L(t), A)) at default events
- Premium leg: pays spread * (D-A) * (1 - tranche_loss_fraction) * accrual

where A = attachment, D = detachment, L(t) = portfolio loss fraction.

# Custom — Context7 found no library equivalent (paper Section 5, tranche pricing)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.intensity_gamma import MultigammaParams
from src.simulation import (
    simulate_gamma_increments,
    simulate_portfolio_loss,
)


@dataclass
class TrancheSpec:
    """
    Specification of a CDO tranche.

    Attributes
    ----------
    attachment : float
        Attachment point as fraction of portfolio notional (e.g., 0.03 for 3%).
    detachment : float
        Detachment point as fraction of portfolio notional (e.g., 0.06 for 6%).
    name : str
        Tranche label (e.g., '3-6%').
    """
    attachment: float
    detachment: float
    name: str = ""

    def __post_init__(self) -> None:
        assert 0.0 <= self.attachment < self.detachment <= 1.0, (
            f"Invalid tranche: attachment={self.attachment}, detachment={self.detachment}"
        )
        if not self.name:
            self.name = f"{self.attachment*100:.0f}-{self.detachment*100:.0f}%"

    @property
    def width(self) -> float:
        """Tranche width = detachment - attachment."""
        return self.detachment - self.attachment


def tranche_loss_fraction(
    portfolio_loss: np.ndarray,
    attachment: float,
    detachment: float,
) -> np.ndarray:
    """
    Compute tranche loss fraction from portfolio loss.

    Tranche loss = (min(L, D) - min(L, A)) / (D - A)

    Parameters
    ----------
    portfolio_loss : np.ndarray
        Portfolio loss fraction, shape (n_paths, K+1).
    attachment : float
        Attachment point.
    detachment : float
        Detachment point.

    Returns
    -------
    np.ndarray
        Tranche loss fraction, shape (n_paths, K+1). Values in [0, 1].
    """
    width = detachment - attachment
    tranche_loss = (
        np.minimum(portfolio_loss, detachment) - np.minimum(portfolio_loss, attachment)
    ) / width
    return np.clip(tranche_loss, 0.0, 1.0)


def price_tranche_mc(
    portfolio_loss: np.ndarray,
    nodes: np.ndarray,
    discount_factors: np.ndarray,
    attachment: float,
    detachment: float,
    coupon: float = 0.0,
    running_spread: float = 1.0,
) -> Tuple[float, float, float, float]:
    """
    Price a CDO tranche using Monte Carlo portfolio loss paths.

    Computes protection leg PV and premium leg PV (per unit spread).

    Protection leg: E[sum_k (TL(t_k) - TL(t_{k-1})) * P(t_k)]
    Premium leg: E[sum_k (1 - TL(t_{k-1})) * Delta_k * P(t_k)]

    where TL = tranche loss fraction, P(t) = discount factor.

    Parameters
    ----------
    portfolio_loss : np.ndarray
        Portfolio loss fraction paths, shape (n_paths, K+1).
    nodes : np.ndarray
        Time nodes [t_0, ..., t_K]. Shape (K+1,).
    discount_factors : np.ndarray
        Discount factors P(t_k) at each node. Shape (K+1,).
    attachment : float
        Attachment point.
    detachment : float
        Detachment point.
    coupon : float
        Fixed coupon rate (for upfront calculation).
    running_spread : float
        Running spread multiplier (usually 1.0 for par spread calculation).

    Returns
    -------
    Tuple[float, float, float, float]
        (protection_pv, premium_pv_per_unit_spread, par_spread, mc_std_error)
    """
    K = len(nodes) - 1
    deltas = np.diff(nodes)  # shape (K,)

    # Tranche loss fraction paths, shape (n_paths, K+1)
    tl = tranche_loss_fraction(portfolio_loss, attachment, detachment)

    # Protection leg: sum_k E[(TL(t_k) - TL(t_{k-1})) * P(t_k)]
    delta_tl = np.diff(tl, axis=1)  # shape (n_paths, K)
    prot_cashflows = delta_tl * discount_factors[1:][np.newaxis, :]  # shape (n_paths, K)
    prot_pv_paths = np.sum(prot_cashflows, axis=1)  # shape (n_paths,)
    protection_pv = float(np.mean(prot_pv_paths))

    # Premium leg: sum_k E[(1 - TL(t_{k-1})) * Delta_k * P(t_k)]
    # Using beginning-of-period outstanding notional
    outstanding = 1.0 - tl[:, :-1]  # shape (n_paths, K)
    prem_cashflows = (
        outstanding * deltas[np.newaxis, :] * discount_factors[1:][np.newaxis, :]
    )  # shape (n_paths, K)
    prem_pv_paths = np.sum(prem_cashflows, axis=1)  # shape (n_paths,)
    premium_pv_per_unit = float(np.mean(prem_pv_paths))

    # Par spread (running spread that makes PV = 0)
    if premium_pv_per_unit > 1e-10:
        par_spread = protection_pv / premium_pv_per_unit
    else:
        par_spread = np.nan

    # MC standard error on protection PV
    mc_std_error = float(np.std(prot_pv_paths) / np.sqrt(len(prot_pv_paths)))

    return protection_pv, premium_pv_per_unit, par_spread, mc_std_error


def price_all_tranches(
    portfolio_loss: np.ndarray,
    nodes: np.ndarray,
    discount_factors: np.ndarray,
    tranches: List[TrancheSpec],
) -> List[dict]:
    """
    Price all tranches in a list.

    Parameters
    ----------
    portfolio_loss : np.ndarray
        Portfolio loss fraction paths, shape (n_paths, K+1).
    nodes : np.ndarray
        Time nodes. Shape (K+1,).
    discount_factors : np.ndarray
        Discount factors at each node. Shape (K+1,).
    tranches : list of TrancheSpec
        Tranche specifications.

    Returns
    -------
    list of dict
        Each dict contains tranche pricing results.
    """
    results = []
    for tranche in tranches:
        prot_pv, prem_pv, par_spread, mc_se = price_tranche_mc(
            portfolio_loss=portfolio_loss,
            nodes=nodes,
            discount_factors=discount_factors,
            attachment=tranche.attachment,
            detachment=tranche.detachment,
        )
        results.append({
            "tranche": tranche.name,
            "attachment": tranche.attachment,
            "detachment": tranche.detachment,
            "protection_pv": prot_pv,
            "premium_pv_per_unit": prem_pv,
            "par_spread": par_spread,
            "mc_std_error": mc_se,
        })
    return results


def run_tranche_pricing(
    c_matrix: np.ndarray,
    nodes: np.ndarray,
    params: MultigammaParams,
    recovery_rates: np.ndarray,
    weights: np.ndarray,
    discount_factors: np.ndarray,
    tranches: List[TrancheSpec],
    n_paths: int = 50000,
    seed: int = 42,
) -> List[dict]:
    """
    Full tranche pricing pipeline: simulate paths and price all tranches.

    Parameters
    ----------
    c_matrix : np.ndarray
        Calibrated intensities for all names, shape (n_names, K).
    nodes : np.ndarray
        Time nodes. Shape (K+1,).
    params : MultigammaParams
        Business-time process parameters.
    recovery_rates : np.ndarray
        Recovery rates for each name, shape (n_names,).
    weights : np.ndarray
        Portfolio weights for each name, shape (n_names,).
    discount_factors : np.ndarray
        Discount factors at each node. Shape (K+1,).
    tranches : list of TrancheSpec
        Tranche specifications.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    list of dict
        Tranche pricing results.
    """
    rng = np.random.default_rng(seed)

    # Simulate business-time increments
    delta_I = simulate_gamma_increments(n_paths, nodes, params, rng)

    # Simulate portfolio loss
    _, portfolio_loss = simulate_portfolio_loss(
        delta_I=delta_I,
        c_matrix=c_matrix,
        nodes=nodes,
        recovery_rates=recovery_rates,
        weights=weights,
        rng=rng,
    )

    # Price all tranches
    return price_all_tranches(portfolio_loss, nodes, discount_factors, tranches)


def compute_expected_tranche_loss(
    portfolio_loss: np.ndarray,
    attachment: float,
    detachment: float,
    maturity_idx: int = -1,
) -> float:
    """
    Compute expected tranche loss at a given maturity.

    Parameters
    ----------
    portfolio_loss : np.ndarray
        Portfolio loss fraction paths, shape (n_paths, K+1).
    attachment : float
        Attachment point.
    detachment : float
        Detachment point.
    maturity_idx : int
        Index of maturity node (-1 for last node).

    Returns
    -------
    float
        Expected tranche loss fraction at maturity.
    """
    tl = tranche_loss_fraction(portfolio_loss[:, maturity_idx], attachment, detachment)
    return float(np.mean(tl))


def validate_tranche_monotonicity(
    portfolio_loss: np.ndarray,
    nodes: np.ndarray,
    discount_factors: np.ndarray,
    attachment_grid: np.ndarray,
) -> dict:
    """
    Validate monotonicity of equity tranche expected loss amounts.

    The expected loss AMOUNT E[min(L_T, D)] * D (unnormalized) must be
    non-decreasing in D. Note: the normalized protection PV (loss fraction)
    is NOT necessarily monotone in D.

    Parameters
    ----------
    portfolio_loss : np.ndarray
        Portfolio loss fraction paths, shape (n_paths, K+1).
    nodes : np.ndarray
        Time nodes. Shape (K+1,).
    discount_factors : np.ndarray
        Discount factors. Shape (K+1,).
    attachment_grid : np.ndarray
        Grid of attachment/detachment points to test.

    Returns
    -------
    dict
        Monotonicity check results.
    """
    # Compute expected loss AMOUNT for equity tranches [0, D]
    # Amount = protection_pv_fraction * D (unnormalized)
    expected_loss_amounts = []
    for det in attachment_grid[1:]:
        prot_pv, _, _, _ = price_tranche_mc(
            portfolio_loss, nodes, discount_factors, 0.0, det
        )
        # Unnormalized expected loss amount = prot_pv * det
        expected_loss_amounts.append(prot_pv * det)

    expected_loss_amounts = np.array(expected_loss_amounts)
    diffs = np.diff(expected_loss_amounts)
    is_monotone = bool(np.all(diffs >= -1e-4))

    return {
        "detachment_points": attachment_grid[1:].tolist(),
        "expected_loss_amounts": expected_loss_amounts.tolist(),
        "is_monotone": is_monotone,
        "max_violation": float(np.min(diffs)) if len(diffs) > 0 else 0.0,
    }
