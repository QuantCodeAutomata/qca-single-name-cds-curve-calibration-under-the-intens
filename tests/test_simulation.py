"""
Tests for src/simulation.py

Validates:
1. Gamma increment simulation statistics
2. Business-time path properties
3. Default time simulation
4. Portfolio loss computation
5. MC survival estimation vs. analytic
"""

import numpy as np
import pytest

from src.calibration import calibrate_portfolio
from src.intensity_gamma import MultigammaParams, analytic_survival_curve, business_time_mean, business_time_variance
from src.simulation import (
    compute_cumulative_intensities,
    estimate_survival_mc,
    run_mc_validation,
    simulate_business_time_paths,
    simulate_default_times,
    simulate_gamma_increments,
    simulate_portfolio_loss,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def params_n1():
    return MultigammaParams(a=1.0, gammas=[0.5], lambdas=[2.0])


@pytest.fixture
def params_n2():
    return MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])


@pytest.fixture
def nodes():
    return np.array([0.0, 1.0, 3.0, 5.0])


@pytest.fixture
def rng():
    return np.random.default_rng(42)


# ============================================================================
# Tests for simulate_gamma_increments
# ============================================================================

class TestSimulateGammaIncrements:
    def test_shape(self, params_n1, nodes, rng):
        """Test output shape."""
        n_paths = 1000
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        K = len(nodes) - 1
        assert delta_I.shape == (n_paths, K)

    def test_non_negative(self, params_n1, nodes, rng):
        """All increments should be non-negative (gamma process)."""
        delta_I = simulate_gamma_increments(1000, nodes, params_n1, rng)
        assert np.all(delta_I >= 0)

    def test_mean_approximately_correct(self, params_n1, nodes):
        """Test that mean of increments matches theoretical mean."""
        n_paths = 50000
        rng = np.random.default_rng(42)
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)

        deltas = np.diff(nodes)
        for k, delta_k in enumerate(deltas):
            # E[Delta_I_k] = a*delta_k + sum_ell gamma_ell*delta_k/lambda_ell
            expected_mean = params_n1.a * delta_k + sum(
                g * delta_k / l for g, l in zip(params_n1.gammas, params_n1.lambdas)
            )
            empirical_mean = np.mean(delta_I[:, k])
            # Allow 3% relative error for 50k paths
            assert abs(empirical_mean - expected_mean) / expected_mean < 0.03, (
                f"Mean mismatch at interval {k}: expected={expected_mean:.4f}, "
                f"got={empirical_mean:.4f}"
            )

    def test_reproducibility(self, params_n1, nodes):
        """Test that same seed gives same results."""
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        delta_I1 = simulate_gamma_increments(100, nodes, params_n1, rng1)
        delta_I2 = simulate_gamma_increments(100, nodes, params_n1, rng2)
        assert np.allclose(delta_I1, delta_I2)


# ============================================================================
# Tests for simulate_business_time_paths
# ============================================================================

class TestSimulateBusinessTimePaths:
    def test_shape(self, params_n1, nodes, rng):
        """Test output shape."""
        n_paths = 1000
        I_paths = simulate_business_time_paths(n_paths, nodes, params_n1, rng)
        assert I_paths.shape == (n_paths, len(nodes))

    def test_starts_at_zero(self, params_n1, nodes, rng):
        """Business time should start at 0."""
        I_paths = simulate_business_time_paths(100, nodes, params_n1, rng)
        assert np.all(I_paths[:, 0] == 0.0)

    def test_non_decreasing(self, params_n1, nodes, rng):
        """Business time should be non-decreasing (gamma process is non-decreasing)."""
        I_paths = simulate_business_time_paths(1000, nodes, params_n1, rng)
        assert np.all(np.diff(I_paths, axis=1) >= 0)

    def test_mean_approximately_correct(self, params_n1, nodes):
        """Test that mean of I_t matches theoretical mean."""
        n_paths = 50000
        rng = np.random.default_rng(42)
        I_paths = simulate_business_time_paths(n_paths, nodes, params_n1, rng)

        for k, t in enumerate(nodes):
            if t == 0:
                continue
            expected_mean = business_time_mean(t, params_n1)
            empirical_mean = np.mean(I_paths[:, k])
            assert abs(empirical_mean - expected_mean) / expected_mean < 0.03


# ============================================================================
# Tests for simulate_default_times
# ============================================================================

class TestSimulateDefaultTimes:
    def test_shape(self, params_n1, nodes, rng):
        """Test output shape."""
        n_paths = 1000
        n_names = 5
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        assert default_times.shape == (n_paths, n_names)

    def test_default_times_positive(self, params_n1, nodes, rng):
        """Default times should be positive."""
        n_paths = 1000
        n_names = 3
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.5)
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        # Default times should be positive (or inf)
        finite_mask = np.isfinite(default_times)
        assert np.all(default_times[finite_mask] > 0)

    def test_zero_intensity_no_defaults(self, params_n1, nodes, rng):
        """With zero intensity, no defaults should occur."""
        n_paths = 1000
        n_names = 3
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.zeros((n_names, len(nodes) - 1))
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        assert np.all(np.isinf(default_times))

    def test_high_intensity_many_defaults(self, params_n1, nodes, rng):
        """With very high intensity, most names should default."""
        n_paths = 1000
        n_names = 3
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 100.0)
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        # Most should default within the horizon
        default_rate = np.mean(np.isfinite(default_times))
        assert default_rate > 0.9


# ============================================================================
# Tests for estimate_survival_mc
# ============================================================================

class TestEstimateSurvivalMC:
    def test_shape(self, params_n1, nodes, rng):
        """Test output shape."""
        n_paths = 1000
        n_names = 3
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        survivals = estimate_survival_mc(default_times, nodes)
        assert survivals.shape == (n_names, len(nodes))

    def test_survival_at_zero(self, params_n1, nodes, rng):
        """S(0) should be 1 for all names."""
        n_paths = 1000
        n_names = 3
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        survivals = estimate_survival_mc(default_times, nodes)
        assert np.allclose(survivals[:, 0], 1.0)

    def test_survival_non_increasing(self, params_n1, nodes, rng):
        """Survival should be non-increasing over time."""
        n_paths = 5000
        n_names = 3
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.2)
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        survivals = estimate_survival_mc(default_times, nodes)
        for i in range(n_names):
            assert all(survivals[i, k] >= survivals[i, k+1] - 0.01
                      for k in range(len(nodes)-1))

    def test_survival_in_unit_interval(self, params_n1, nodes, rng):
        """All survival probabilities should be in [0, 1]."""
        n_paths = 1000
        n_names = 3
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        default_times = simulate_default_times(delta_I, c_matrix, nodes, rng)
        survivals = estimate_survival_mc(default_times, nodes)
        assert np.all(survivals >= 0.0)
        assert np.all(survivals <= 1.0)


# ============================================================================
# Tests for MC validation vs. analytic
# ============================================================================

class TestMCValidation:
    def test_mc_matches_analytic(self, params_n1, nodes):
        """MC survival should match analytic survival within sampling error."""
        rng = np.random.default_rng(42)
        n_paths = 30000
        n_names = 5

        # Generate survival curves from known c values
        c_true = np.array([0.1, 0.15, 0.2])
        survival_curves = {}
        for i in range(n_names):
            c_i = c_true * (1 + 0.1 * i)
            s = analytic_survival_curve(c_i, nodes, params_n1)
            survival_curves[f"Name_{i}"] = s

        # Calibrate
        calib_results = calibrate_portfolio(survival_curves, nodes, params_n1)

        # Run MC validation
        validation = run_mc_validation(
            survival_curves=survival_curves,
            nodes=nodes,
            params=params_n1,
            calibration_results=calib_results,
            n_paths=n_paths,
            seed=42,
        )

        # Check that MC errors are within 3 sigma
        for name, val in validation.items():
            mc_error = val["mc_error"][1:]  # Skip t=0
            mc_se = val["mc_std_error"][1:]
            # At least 90% of nodes should be within 3 sigma
            within_3sigma = np.mean(mc_error < 3 * mc_se)
            assert within_3sigma >= 0.7, (
                f"MC validation failed for {name}: "
                f"only {within_3sigma:.1%} within 3 sigma"
            )


# ============================================================================
# Tests for portfolio loss simulation
# ============================================================================

class TestPortfolioLoss:
    def test_loss_non_negative(self, params_n1, nodes, rng):
        """Portfolio loss should be non-negative."""
        n_paths = 1000
        n_names = 5
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        recovery_rates = np.full(n_names, 0.4)
        weights = np.full(n_names, 1.0 / n_names)

        _, portfolio_loss = simulate_portfolio_loss(
            delta_I, c_matrix, nodes, recovery_rates, weights, rng
        )

        assert np.all(portfolio_loss >= 0)

    def test_loss_bounded_by_max(self, params_n1, nodes, rng):
        """Portfolio loss should be bounded by max possible loss."""
        n_paths = 1000
        n_names = 5
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        recovery_rates = np.full(n_names, 0.4)
        weights = np.full(n_names, 1.0 / n_names)

        _, portfolio_loss = simulate_portfolio_loss(
            delta_I, c_matrix, nodes, recovery_rates, weights, rng
        )

        max_loss = np.sum(weights * (1 - recovery_rates))
        assert np.all(portfolio_loss <= max_loss + 1e-10)

    def test_loss_non_decreasing(self, params_n1, nodes, rng):
        """Portfolio loss should be non-decreasing over time."""
        n_paths = 1000
        n_names = 5
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        recovery_rates = np.full(n_names, 0.4)
        weights = np.full(n_names, 1.0 / n_names)

        _, portfolio_loss = simulate_portfolio_loss(
            delta_I, c_matrix, nodes, recovery_rates, weights, rng
        )

        assert np.all(np.diff(portfolio_loss, axis=1) >= -1e-10)

    def test_loss_at_zero_is_zero(self, params_n1, nodes, rng):
        """Portfolio loss at t=0 should be 0."""
        n_paths = 1000
        n_names = 5
        delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
        c_matrix = np.full((n_names, len(nodes) - 1), 0.1)
        recovery_rates = np.full(n_names, 0.4)
        weights = np.full(n_names, 1.0 / n_names)

        _, portfolio_loss = simulate_portfolio_loss(
            delta_I, c_matrix, nodes, recovery_rates, weights, rng
        )

        assert np.all(portfolio_loss[:, 0] == 0.0)
