"""
Data loading module for the Intensity Gamma model experiments.

Attempts to load data from the Massive API. Falls back to synthetic data
if the API is unavailable or the token is not set.

Note: The Massive API provides equity/ETF data. For credit data (CDS spreads),
we use synthetic data generation that mimics realistic CDX/iTraxx parameters.
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data.synthetic_data import (
    get_cdx_ig_snapshot,
    get_itraxx_snapshot,
    generate_ig_portfolio_survival_curves,
    generate_discount_factors,
    STANDARD_NODES,
    CDX_IG_TRANCHES,
    ITRAXX_TRANCHES,
)


def try_load_massive_data(
    ticker: str,
    from_date: str = "2004-01-01",
    to_date: str = "2004-12-31",
) -> Optional[pd.DataFrame]:
    """
    Attempt to load data from Massive API.

    Parameters
    ----------
    ticker : str
        Ticker symbol.
    from_date : str
        Start date in YYYY-MM-DD format.
    to_date : str
        End date in YYYY-MM-DD format.

    Returns
    -------
    pd.DataFrame or None
        Price data if available, None otherwise.
    """
    api_key = os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY")
    if not api_key:
        warnings.warn(
            "MASSIVE_TOKEN not set. Using synthetic data for experiments.",
            UserWarning,
        )
        return None

    try:
        from massive import RESTClient
        client = RESTClient(api_key=api_key)

        aggs = []
        for a in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=from_date,
            to=to_date,
            limit=50000,
        ):
            aggs.append(a)

        if not aggs:
            return None

        df = pd.DataFrame(aggs)
        return df

    except Exception as e:
        warnings.warn(f"Massive API error: {e}. Using synthetic data.", UserWarning)
        return None


def load_experiment_data(
    experiment: str = "exp1",
    n_names: int = 125,
    seed: int = 42,
    regime: str = "pre_may2005_ig",
) -> dict:
    """
    Load data for a specific experiment.

    Tries Massive API first, falls back to synthetic data.

    Parameters
    ----------
    experiment : str
        Experiment identifier ('exp1', 'exp2', 'exp3', 'exp4', 'exp5').
    n_names : int
        Number of portfolio names.
    seed : int
        Random seed for synthetic data.
    regime : str
        Market regime for synthetic data.

    Returns
    -------
    dict
        Complete data snapshot for the experiment.
    """
    # For credit experiments, we use synthetic data since Massive API
    # provides equity data, not CDS spreads
    if experiment in ("exp1", "exp2", "exp3", "exp5"):
        nodes = np.array([0.0, 1.0, 3.0, 5.0])
        snapshot = get_cdx_ig_snapshot(
            n_names=n_names,
            maturity=5.0,
            nodes=nodes,
            seed=seed,
            regime=regime,
        )
    elif experiment == "exp4":
        # Multiple regimes for robustness test
        snapshots = {}
        for reg, s in [
            ("pre_may2005_ig", 42),
            ("post_may2005_ig", 123),
            ("post_may2005_hy", 456),
        ]:
            nodes = np.array([0.0, 1.0, 3.0, 5.0])
            snapshots[reg] = get_cdx_ig_snapshot(
                n_names=n_names,
                maturity=5.0,
                nodes=nodes,
                seed=s,
                regime=reg,
            )
        return snapshots
    else:
        nodes = STANDARD_NODES
        snapshot = get_cdx_ig_snapshot(
            n_names=n_names,
            maturity=5.0,
            nodes=nodes,
            seed=seed,
            regime=regime,
        )

    return snapshot


def load_multi_maturity_data(
    n_names: int = 125,
    maturities: Optional[List[float]] = None,
    seed: int = 42,
) -> dict:
    """
    Load data for multi-maturity experiment (Exp 3).

    Parameters
    ----------
    n_names : int
        Number of names.
    maturities : list of float, optional
        Target maturities. Defaults to [4, 5, 6, 7].
    seed : int
        Random seed.

    Returns
    -------
    dict
        Data with survival curves extended to maximum maturity.
    """
    if maturities is None:
        maturities = [4.0, 5.0, 6.0, 7.0]

    max_maturity = max(maturities)
    nodes = np.array([0.0, 1.0, 3.0, 5.0, 7.0, 10.0])

    survival_curves = generate_ig_portfolio_survival_curves(
        n_names=n_names, nodes=nodes, seed=seed, regime="pre_may2005_ig"
    )
    discount_factors = generate_discount_factors(nodes, flat_rate=0.05)
    recovery_rates = np.full(n_names, 0.40)
    weights = np.full(n_names, 1.0 / n_names)

    return {
        "survival_curves": survival_curves,
        "nodes": nodes,
        "discount_factors": discount_factors,
        "recovery_rates": recovery_rates,
        "weights": weights,
        "n_names": n_names,
        "maturities": maturities,
        "tranches": CDX_IG_TRANCHES,
        "index": "CDX.NA.IG",
        "regime": "pre_may2005_ig",
    }
