"""
Tests for src/calibration.py

Validates:
1. Single-interval root solving (Newton + Brent)
2. Single-name calibration accuracy
3. Portfolio calibration
4. Calibration error thresholds
5. Solver robustness
6. Typo comparison
"""

import time

import numpy as np
import pytest

from src.calibration import (
    CalibrationResult,
    calibrate_portfolio,
    calibrate_single_interval,
    calibrate_single_name,
    calibration_summary,
    compare_typo_vs_corrected,
)
from src.intensity_gamma import (
    MultigammaParams,
    analytic_survival_curve,
    interval_survival,
    log_interval_survival,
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
def simple_nodes():
    return np.array([0.0, 1.0, 3.0, 5.0])


@pytest.fixture
def simple_survival(simple_nodes):
    """Simple flat-hazard survival curve."""
    h = 0.01  # 1% annual hazard
    s = np.exp(-h * simple_nodes)
    s[0] = 1.0
    return s


@pytest.fixture
def steep_survival(simple_nodes):
    """Steep survival curve (high hazard)."""
    h = 0.05  # 5% annual hazard
    s = np.exp(-h * simple_nodes)
    s[0] = 1.0
    return s


# ============================================================================
# Tests for calibrate_single_interval
# ============================================================================

class TestCalibrateSingleInterval:
    def test_basic_solve(self, params_n1):
        """Test basic root solve for a simple case."""
        c_true = 0.5
        delta = 1.0
        log_q_market = log_interval_survival(c_true, delta, params_n1)

        c_sol, n_iter, method = calibrate_single_interval(
            log_q_market, delta, params_n1
        )

        assert abs(c_sol - c_true) < 1e-8
        assert c_sol >= 0.0
        assert n_iter >= 0

    def test_trivial_case(self, params_n1):
        """Test trivial case: log_q = 0 (no default risk)."""
        c_sol, n_iter, method = calibrate_single_interval(
            0.0, 1.0, params_n1
        )
        assert c_sol == 0.0
        assert method == "trivial"

    def test_solution_non_negative(self, params_n1):
        """Solution should always be non-negative."""
        for log_q in [-0.001, -0.01, -0.1, -0.5, -1.0]:
            c_sol, _, _ = calibrate_single_interval(log_q, 1.0, params_n1)
            assert c_sol >= 0.0

    def test_residual_small(self, params_n1):
        """Residual at solution should be very small."""
        log_q_market = -0.05
        delta = 1.0
        c_sol, _, _ = calibrate_single_interval(log_q_market, delta, params_n1)
        residual = log_interval_survival(c_sol, delta, params_n1) - log_q_market
        assert abs(residual) < 1e-8

    def test_n2_solve(self, params_n2):
        """Test root solve with two-gamma parameters."""
        c_true = 0.8
        delta = 2.0
        log_q_market = log_interval_survival(c_true, delta, params_n2)

        c_sol, _, _ = calibrate_single_interval(log_q_market, delta, params_n2)
        assert abs(c_sol - c_true) < 1e-8

    def test_various_c_values(self, params_n1):
        """Test solve for various true c values."""
        delta = 1.0
        for c_true in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]:
            log_q = log_interval_survival(c_true, delta, params_n1)
            c_sol, _, _ = calibrate_single_interval(log_q, delta, params_n1)
            assert abs(c_sol - c_true) < 1e-6, f"Failed for c_true={c_true}"

    def test_various_delta_values(self, params_n1):
        """Test solve for various interval lengths."""
        c_true = 0.5
        for delta in [0.5, 1.0, 2.0, 5.0]:
            log_q = log_interval_survival(c_true, delta, params_n1)
            c_sol, _, _ = calibrate_single_interval(log_q, delta, params_n1)
            assert abs(c_sol - c_true) < 1e-6, f"Failed for delta={delta}"


# ============================================================================
# Tests for calibrate_single_name
# ============================================================================

class TestCalibrateSingleName:
    def test_exact_calibration_n1(self, params_n1, simple_nodes, simple_survival):
        """Test that calibration achieves near-exact node matching for n=1."""
        result = calibrate_single_name(
            "TestName", simple_survival, simple_nodes, params_n1
        )

        assert result.converged
        assert np.max(result.node_errors) < 1e-8
        assert len(result.c_vec) == len(simple_nodes) - 1

    def test_exact_calibration_n2(self, params_n2, simple_nodes, simple_survival):
        """Test that calibration achieves near-exact node matching for n=2."""
        result = calibrate_single_name(
            "TestName", simple_survival, simple_nodes, params_n2
        )

        assert result.converged
        assert np.max(result.node_errors) < 1e-8

    def test_steep_survival_calibration(self, params_n1, simple_nodes, steep_survival):
        """Test calibration with steep survival curve."""
        result = calibrate_single_name(
            "SteepName", steep_survival, simple_nodes, params_n1
        )

        assert result.converged
        assert np.max(result.node_errors) < 1e-8

    def test_calibrated_c_non_negative(self, params_n1, simple_nodes, simple_survival):
        """All calibrated intensities should be non-negative."""
        result = calibrate_single_name(
            "TestName", simple_survival, simple_nodes, params_n1
        )
        assert np.all(result.c_vec >= 0.0)

    def test_analytic_matches_market(self, params_n1, simple_nodes, simple_survival):
        """Analytic survival should match market at all nodes."""
        result = calibrate_single_name(
            "TestName", simple_survival, simple_nodes, params_n1
        )
        assert np.allclose(result.analytic_survivals, result.market_survivals, atol=1e-8)

    def test_result_structure(self, params_n1, simple_nodes, simple_survival):
        """Test that result has correct structure."""
        result = calibrate_single_name(
            "TestName", simple_survival, simple_nodes, params_n1
        )
        K = len(simple_nodes) - 1
        assert len(result.c_vec) == K
        assert len(result.analytic_survivals) == K + 1
        assert len(result.market_survivals) == K + 1
        assert len(result.node_errors) == K + 1
        assert len(result.solver_iterations) == K
        assert len(result.solver_methods) == K
        assert result.elapsed_seconds > 0

    def test_timing(self, params_n1, simple_nodes, simple_survival):
        """Test that calibration is fast (< 1 second per name)."""
        result = calibrate_single_name(
            "TestName", simple_survival, simple_nodes, params_n1
        )
        assert result.elapsed_seconds < 1.0

    def test_calibration_error_threshold(self, params_n1, simple_nodes):
        """Test calibration error is below 1e-8 threshold (paper requirement)."""
        # Generate survival from known c values
        c_true = np.array([0.1, 0.2, 0.3])
        market_survivals = analytic_survival_curve(c_true, simple_nodes, params_n1)

        result = calibrate_single_name(
            "TestName", market_survivals, simple_nodes, params_n1
        )

        # Should recover exact c values
        assert np.allclose(result.c_vec, c_true, atol=1e-8)
        assert np.max(result.node_errors) < 1e-8


# ============================================================================
# Tests for calibrate_portfolio
# ============================================================================

class TestCalibratePortfolio:
    def test_portfolio_calibration(self, params_n1, simple_nodes):
        """Test portfolio calibration for multiple names."""
        rng = np.random.default_rng(42)
        n_names = 10
        survival_curves = {}
        for i in range(n_names):
            h = rng.uniform(0.005, 0.05)
            s = np.exp(-h * simple_nodes)
            s[0] = 1.0
            survival_curves[f"Name_{i}"] = s

        results = calibrate_portfolio(survival_curves, simple_nodes, params_n1)

        assert len(results) == n_names
        for name, result in results.items():
            assert result.converged
            assert np.max(result.node_errors) < 1e-8

    def test_portfolio_summary(self, params_n1, simple_nodes):
        """Test calibration summary statistics."""
        rng = np.random.default_rng(42)
        survival_curves = {}
        for i in range(5):
            h = rng.uniform(0.005, 0.05)
            s = np.exp(-h * simple_nodes)
            s[0] = 1.0
            survival_curves[f"Name_{i}"] = s

        results = calibrate_portfolio(survival_curves, simple_nodes, params_n1)
        summary = calibration_summary(results)

        assert summary["n_names"] == 5
        assert summary["max_node_error"] < 1e-8
        assert summary["all_converged"]
        assert summary["n_failed"] == 0
        assert summary["total_elapsed_seconds"] > 0


# ============================================================================
# Tests for compare_typo_vs_corrected
# ============================================================================

class TestTypoComparison:
    def test_comparison_returns_dict(self, params_n1):
        """Test that comparison returns expected keys."""
        # Use log_q_market more negative than -a*delta=-1.0 so typo can find a root
        result = compare_typo_vs_corrected(-1.5, 1.0, params_n1)
        assert "c_corrected" in result
        assert "c_typo" in result
        assert "residual_corrected" in result
        assert "residual_typo" in result

    def test_corrected_residual_small(self, params_n1):
        """Corrected version should have very small residual."""
        result = compare_typo_vs_corrected(-0.05, 1.0, params_n1)
        assert abs(result["residual_corrected"]) < 1e-8

    def test_typo_residual_small(self, params_n1):
        """Typo version should have small residual when a root exists.

        NOTE: The typo formula log_q_typo(c) = -a*delta - sum_ell gamma_ell*delta*log(1+c/lambda_ell)
        has a maximum value of -a*delta at c=0. For log_q_market > -a*delta (e.g., -0.05 > -1.0),
        the typo formula cannot match the market, demonstrating the inconsistency.
        We test with log_q_market < -a*delta so a root exists.
        """
        # Use log_q_market more negative than -a*delta=-1.0
        result = compare_typo_vs_corrected(-1.5, 1.0, params_n1)
        if not np.isnan(result["residual_typo"]):
            assert abs(result["residual_typo"]) < 1e-6

    def test_typo_cannot_match_small_default_prob(self, params_n1):
        """Typo version cannot match market when log_q_market > -a*delta.

        This demonstrates the key inconsistency of the paper's Eq. (4.2) typo:
        for small default probabilities (log_q close to 0), the typo formula
        always gives log_q <= -a*delta, so it cannot match the market.
        """
        # log_q_market = -0.05 > -a*delta = -1.0
        result = compare_typo_vs_corrected(-0.05, 1.0, params_n1)
        # Typo version should fail (NaN) because no root exists
        assert np.isnan(result["c_typo"]) or result["c_typo"] == 0.0

    def test_c_values_differ_when_root_exists(self, params_n1):
        """Corrected and typo c values should differ when both have roots."""
        # Use log_q_market more negative than -a*delta=-1.0
        result = compare_typo_vs_corrected(-1.5, 1.0, params_n1)
        if not np.isnan(result["c_typo"]):
            assert abs(result["c_corrected"] - result["c_typo"]) > 1e-6


# ============================================================================
# Regression tests with known outcomes
# ============================================================================

class TestRegressionKnownOutcomes:
    def test_known_c_recovery(self):
        """Regression test: recover known c values from generated survival curve."""
        params = MultigammaParams(a=1.0, gammas=[0.5], lambdas=[2.0])
        nodes = np.array([0.0, 1.0, 3.0, 5.0])
        c_true = np.array([0.15, 0.25, 0.35])

        # Generate market survival from known c
        market_survivals = analytic_survival_curve(c_true, nodes, params)

        # Calibrate
        result = calibrate_single_name("Test", market_survivals, nodes, params)

        # Should recover c_true exactly
        assert np.allclose(result.c_vec, c_true, atol=1e-8)
        assert np.max(result.node_errors) < 1e-10

    def test_n2_known_c_recovery(self):
        """Regression test: recover known c values with n=2 parameters."""
        params = MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])
        nodes = np.array([0.0, 1.0, 3.0, 5.0])
        c_true = np.array([0.08, 0.12, 0.18])

        market_survivals = analytic_survival_curve(c_true, nodes, params)
        result = calibrate_single_name("Test", market_survivals, nodes, params)

        assert np.allclose(result.c_vec, c_true, atol=1e-8)
        assert np.max(result.node_errors) < 1e-10
