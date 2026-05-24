"""
Core Intensity Gamma (IG) model formulas.

The model uses a common business-time process:
    I_t = a*t + sum_{ell=1}^{n} G_t^{(ell)}

where G_t^{(ell)} ~ Gamma(gamma_ell * t, lambda_ell).

For each name i, the default intensity per unit business time is piecewise-constant:
    c_i(t) = c_{i,k}  on interval (t_{k-1}, t_k].

The interval survival probability (corrected from paper Eq. 4.2):
    q_{i,k} = exp(-a * c_{i,k} * Delta_k)
              * prod_ell (1 + c_{i,k}/lambda_ell)^(-gamma_ell * Delta_k)

NOTE: The paper prints exp(-a * Delta_k) without the c_{i,k} factor, which is
inconsistent with the stated process definition. We implement the corrected form.

NOTE on gamma variance: The paper states variance gamma/lambda, but for a
Gamma(gamma*t, lambda) process the correct variance is gamma*t/lambda^2.

# Custom — Context7 found no library equivalent (paper Eq. 4.2)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class MultigammaParams:
    """
    Parameters for the multigamma business-time process.

    I_t = a*t + sum_{ell=1}^{n} G_t^{(ell)}

    Attributes
    ----------
    a : float
        Drift coefficient. Fixed to 1.0 to remove scale redundancy.
    gammas : list of float
        Shape parameters gamma_ell for each gamma component.
    lambdas : list of float
        Rate parameters lambda_ell for each gamma component.
    """
    a: float = 1.0
    gammas: List[float] = field(default_factory=lambda: [1.0])
    lambdas: List[float] = field(default_factory=lambda: [1.0])

    def __post_init__(self) -> None:
        assert len(self.gammas) == len(self.lambdas), (
            "gammas and lambdas must have the same length"
        )
        assert self.a >= 0, "Drift a must be non-negative"
        assert all(g > 0 for g in self.gammas), "All gamma_ell must be positive"
        assert all(l > 0 for l in self.lambdas), "All lambda_ell must be positive"

    @property
    def n_components(self) -> int:
        """Number of gamma components."""
        return len(self.gammas)

    def to_array(self) -> np.ndarray:
        """Flatten parameters to array [gamma_1, lambda_1, ..., gamma_n, lambda_n]."""
        arr = []
        for g, l in zip(self.gammas, self.lambdas):
            arr.extend([g, l])
        return np.array(arr)

    @classmethod
    def from_array(cls, arr: np.ndarray, a: float = 1.0) -> "MultigammaParams":
        """Reconstruct from flattened array."""
        assert len(arr) % 2 == 0, "Array length must be even"
        gammas = arr[0::2].tolist()
        lambdas = arr[1::2].tolist()
        return cls(a=a, gammas=gammas, lambdas=lambdas)


def log_interval_survival(
    c: float,
    delta: float,
    params: MultigammaParams,
) -> float:
    """
    Compute log of interval survival probability for a single interval.

    Implements the corrected formula (paper Eq. 4.2 with typo fixed):
        log q = -a * c * Delta - sum_ell gamma_ell * Delta * log(1 + c/lambda_ell)

    Parameters
    ----------
    c : float
        Intensity per unit business time (c_{i,k} >= 0).
    delta : float
        Interval length Delta_k = t_k - t_{k-1} in years.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    float
        Log of interval survival probability.
    """
    # Drift contribution: -a * c * Delta
    log_q = -params.a * c * delta

    # Gamma component contributions: -sum_ell gamma_ell * Delta * log(1 + c/lambda_ell)
    for gamma_ell, lambda_ell in zip(params.gammas, params.lambdas):
        log_q -= gamma_ell * delta * np.log1p(c / lambda_ell)

    return log_q


def log_interval_survival_typo(
    c: float,
    delta: float,
    params: MultigammaParams,
) -> float:
    """
    Compute log of interval survival using the TYPO version from paper Eq. (4.2).

    The paper prints: exp(-a * Delta_k) instead of exp(-a * c_{i,k} * Delta_k).
    This function implements the typo version for comparison purposes.

    Parameters
    ----------
    c : float
        Intensity per unit business time.
    delta : float
        Interval length in years.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    float
        Log of interval survival (typo version).
    """
    # Typo version: drift does NOT depend on c
    log_q = -params.a * delta

    for gamma_ell, lambda_ell in zip(params.gammas, params.lambdas):
        log_q -= gamma_ell * delta * np.log1p(c / lambda_ell)

    return log_q


def d_log_survival_dc(
    c: float,
    delta: float,
    params: MultigammaParams,
) -> float:
    """
    Compute derivative of log interval survival w.r.t. c.

    d/dc [log q] = -a * Delta - sum_ell gamma_ell * Delta / (lambda_ell + c)

    Parameters
    ----------
    c : float
        Intensity per unit business time.
    delta : float
        Interval length in years.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    float
        Derivative of log survival w.r.t. c.
    """
    deriv = -params.a * delta

    for gamma_ell, lambda_ell in zip(params.gammas, params.lambdas):
        deriv -= gamma_ell * delta / (lambda_ell + c)

    return deriv


def interval_survival(
    c: float,
    delta: float,
    params: MultigammaParams,
) -> float:
    """
    Compute interval survival probability q_{i,k}.

    q_{i,k} = exp(-a * c * Delta) * prod_ell (1 + c/lambda_ell)^(-gamma_ell * Delta)

    Parameters
    ----------
    c : float
        Intensity per unit business time.
    delta : float
        Interval length in years.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    float
        Interval survival probability in (0, 1].
    """
    return np.exp(log_interval_survival(c, delta, params))


def analytic_survival_curve(
    c_vec: np.ndarray,
    nodes: np.ndarray,
    params: MultigammaParams,
) -> np.ndarray:
    """
    Reconstruct full analytic survival curve from calibrated intensities.

    S(t_k) = prod_{j=1}^{k} q_{i,j}

    Parameters
    ----------
    c_vec : np.ndarray
        Calibrated intensities c_{i,k} for each interval, shape (K,).
    nodes : np.ndarray
        Time nodes [t_0, t_1, ..., t_K] with t_0=0, shape (K+1,).
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    np.ndarray
        Survival probabilities at nodes [S(t_0), S(t_1), ..., S(t_K)],
        shape (K+1,). S(t_0) = 1.0 by convention.
    """
    K = len(c_vec)
    assert len(nodes) == K + 1, "nodes must have length K+1"

    survivals = np.ones(K + 1)
    for k in range(K):
        delta_k = nodes[k + 1] - nodes[k]
        q_k = interval_survival(c_vec[k], delta_k, params)
        survivals[k + 1] = survivals[k] * q_k

    return survivals


def laplace_exponent(
    u: float,
    t: float,
    params: MultigammaParams,
) -> float:
    """
    Compute the Laplace exponent of I_t: E[exp(-u * I_t)] = exp(-t * psi(u)).

    psi(u) = a*u + sum_ell gamma_ell * log(1 + u/lambda_ell)

    Parameters
    ----------
    u : float
        Laplace argument (u >= 0).
    t : float
        Time horizon.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    float
        E[exp(-u * I_t)].
    """
    psi = params.a * u
    for gamma_ell, lambda_ell in zip(params.gammas, params.lambdas):
        psi += gamma_ell * np.log1p(u / lambda_ell)

    return np.exp(-t * psi)


def gamma_process_mean(t: float, gamma: float, lam: float) -> float:
    """
    Mean of Gamma(gamma*t, lambda) process at time t.

    E[G_t] = gamma * t / lambda

    Parameters
    ----------
    t : float
        Time.
    gamma : float
        Shape parameter.
    lam : float
        Rate parameter.

    Returns
    -------
    float
        Mean of gamma process.
    """
    return gamma * t / lam


def gamma_process_variance(t: float, gamma: float, lam: float) -> float:
    """
    Variance of Gamma(gamma*t, lambda) process at time t.

    Var[G_t] = gamma * t / lambda^2

    NOTE: The paper states variance gamma/lambda, which is incorrect.
    The correct formula for Gamma(gamma*t, lambda) is gamma*t/lambda^2.

    Parameters
    ----------
    t : float
        Time.
    gamma : float
        Shape parameter.
    lam : float
        Rate parameter.

    Returns
    -------
    float
        Variance of gamma process.
    """
    return gamma * t / (lam ** 2)


def business_time_mean(t: float, params: MultigammaParams) -> float:
    """
    Mean of business-time process I_t.

    E[I_t] = a*t + sum_ell gamma_ell * t / lambda_ell

    Parameters
    ----------
    t : float
        Time.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    float
        Mean of I_t.
    """
    mean = params.a * t
    for gamma_ell, lambda_ell in zip(params.gammas, params.lambdas):
        mean += gamma_ell * t / lambda_ell
    return mean


def business_time_variance(t: float, params: MultigammaParams) -> float:
    """
    Variance of business-time process I_t.

    Var[I_t] = sum_ell gamma_ell * t / lambda_ell^2

    Parameters
    ----------
    t : float
        Time.
    params : MultigammaParams
        Business-time process parameters.

    Returns
    -------
    float
        Variance of I_t.
    """
    var = 0.0
    for gamma_ell, lambda_ell in zip(params.gammas, params.lambdas):
        var += gamma_ell * t / (lambda_ell ** 2)
    return var
