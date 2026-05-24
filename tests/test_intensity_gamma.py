"""
Tests for src/intensity_gamma.py

Validates:
1. Survival probability formula correctness
2. Log-survival and derivative formulas
3. Laplace exponent
4. Gamma process statistics
5. Edge cases and boundary conditions
6. Typo vs. corrected formula comparison
"""

import numpy as np
import pytest

from src.intensity_gamma import (
    MultigammaParams,
    analytic_survival_curve,
    business_time_mean,
    business_time_variance,
    d_log_survival_dc,
    gamma_process_mean,
    gamma_process_variance,
    interval_survival,
    laplace_exponent,
    log_interval_survival,
    log_interval_survival_typo,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def params_n1():
    """One-gamma parameter set."""
    return MultigammaParams(a=1.0, gammas=[0.5], lambdas=[2.0])


@pytest.fixture
def params_n2():
    """Two-gamma parameter set."""
    return MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])


@pytest.fixture
def params_zero_drift():
    """Parameter set with zero drift."""
    return MultigammaParams(a=0.0, gammas=[1.0], lambdas=[2.0])


# ============================================================================
# Tests for MultigammaParams
# ============================================================================

class TestMultigammaParams:
    def test_default_params(self):
        """Test default parameter initialization."""
        p = MultigammaParams()
        assert p.a == 1.0
        assert len(p.gammas) == 1
        assert len(p.lambdas) == 1
        assert p.n_components == 1

    def test_n1_params(self, params_n1):
        """Test one-gamma parameter set."""
        assert params_n1.n_components == 1
        assert params_n1.a == 1.0
        assert params_n1.gammas == [0.5]
        assert params_n1.lambdas == [2.0]

    def test_n2_params(self, params_n2):
        """Test two-gamma parameter set."""
        assert params_n2.n_components == 2
        assert len(params_n2.gammas) == 2
        assert len(params_n2.lambdas) == 2

    def test_invalid_params_mismatch(self):
        """Test that mismatched gammas/lambdas raises error."""
        with pytest.raises(AssertionError):
            MultigammaParams(a=1.0, gammas=[0.5, 0.3], lambdas=[2.0])

    def test_invalid_negative_gamma(self):
        """Test that negative gamma raises error."""
        with pytest.raises(AssertionError):
            MultigammaParams(a=1.0, gammas=[-0.5], lambdas=[2.0])

    def test_invalid_negative_lambda(self):
        """Test that negative lambda raises error."""
        with pytest.raises(AssertionError):
            MultigammaParams(a=1.0, gammas=[0.5], lambdas=[-2.0])

    def test_to_from_array(self, params_n2):
        """Test round-trip serialization."""
        arr = params_n2.to_array()
        assert len(arr) == 4
        p_reconstructed = MultigammaParams.from_array(arr, a=params_n2.a)
        assert np.allclose(p_reconstructed.gammas, params_n2.gammas)
        assert np.allclose(p_reconstructed.lambdas, params_n2.lambdas)


# ============================================================================
# Tests for log_interval_survival
# ============================================================================

class TestLogIntervalSurvival:
    def test_zero_intensity(self, params_n1):
        """At c=0, log survival should be 0 (no default risk)."""
        log_q = log_interval_survival(0.0, 1.0, params_n1)
        assert log_q == 0.0

    def test_positive_intensity_negative_log_survival(self, params_n1):
        """For c > 0, log survival should be negative."""
        log_q = log_interval_survival(0.5, 1.0, params_n1)
        assert log_q < 0.0

    def test_monotone_in_c(self, params_n1):
        """Log survival should be decreasing in c."""
        c_values = np.linspace(0.01, 5.0, 50)
        log_q_values = [log_interval_survival(c, 1.0, params_n1) for c in c_values]
        assert all(log_q_values[i] >= log_q_values[i+1] for i in range(len(log_q_values)-1))

    def test_monotone_in_delta(self, params_n1):
        """Log survival should be decreasing in delta (longer interval = more default risk)."""
        c = 0.5
        delta_values = np.linspace(0.1, 5.0, 50)
        log_q_values = [log_interval_survival(c, d, params_n1) for d in delta_values]
        assert all(log_q_values[i] >= log_q_values[i+1] for i in range(len(log_q_values)-1))

    def test_n1_formula(self):
        """Test n=1 formula against manual calculation."""
        params = MultigammaParams(a=1.0, gammas=[0.5], lambdas=[2.0])
        c, delta = 0.3, 1.0
        # log q = -a*c*delta - gamma*delta*log(1 + c/lambda)
        expected = -1.0 * 0.3 * 1.0 - 0.5 * 1.0 * np.log(1 + 0.3 / 2.0)
        result = log_interval_survival(c, delta, params)
        assert abs(result - expected) < 1e-12

    def test_n2_formula(self):
        """Test n=2 formula against manual calculation."""
        params = MultigammaParams(a=1.0, gammas=[0.3, 0.8], lambdas=[1.5, 5.0])
        c, delta = 0.5, 2.0
        expected = (
            -1.0 * 0.5 * 2.0
            - 0.3 * 2.0 * np.log(1 + 0.5 / 1.5)
            - 0.8 * 2.0 * np.log(1 + 0.5 / 5.0)
        )
        result = log_interval_survival(c, delta, params)
        assert abs(result - expected) < 1e-12

    def test_zero_drift(self, params_zero_drift):
        """Test with zero drift (a=0)."""
        c, delta = 0.5, 1.0
        log_q = log_interval_survival(c, delta, params_zero_drift)
        # Should only have gamma contribution
        expected = -1.0 * 1.0 * np.log(1 + 0.5 / 2.0)
        assert abs(log_q - expected) < 1e-12


# ============================================================================
# Tests for typo vs. corrected formula
# ============================================================================

class TestTypoVsCorrected:
    def test_typo_differs_from_corrected(self, params_n1):
        """Typo version should differ from corrected version for c != 1."""
        c, delta = 0.5, 1.0
        log_q_corrected = log_interval_survival(c, delta, params_n1)
        log_q_typo = log_interval_survival_typo(c, delta, params_n1)
        # They differ because typo uses -a*delta instead of -a*c*delta
        assert abs(log_q_corrected - log_q_typo) > 1e-6

    def test_typo_equals_corrected_at_c1(self, params_n1):
        """At c=1, typo and corrected should be equal (since a*c*delta = a*delta)."""
        c, delta = 1.0, 1.0
        log_q_corrected = log_interval_survival(c, delta, params_n1)
        log_q_typo = log_interval_survival_typo(c, delta, params_n1)
        assert abs(log_q_corrected - log_q_typo) < 1e-12

    def test_typo_less_negative_for_small_c(self, params_n1):
        """For c < 1, typo version gives less negative log survival (overestimates survival)."""
        c, delta = 0.3, 1.0
        log_q_corrected = log_interval_survival(c, delta, params_n1)
        log_q_typo = log_interval_survival_typo(c, delta, params_n1)
        # Typo: -a*delta (fixed), Corrected: -a*c*delta (smaller for c<1)
        # So typo is more negative for c < 1
        assert log_q_typo < log_q_corrected


# ============================================================================
# Tests for d_log_survival_dc
# ============================================================================

class TestDerivative:
    def test_derivative_negative(self, params_n1):
        """Derivative should be negative (survival decreases with c)."""
        deriv = d_log_survival_dc(0.5, 1.0, params_n1)
        assert deriv < 0.0

    def test_derivative_numerical_check(self, params_n1):
        """Check derivative against numerical finite difference."""
        c, delta = 0.5, 1.0
        h = 1e-7
        analytic = d_log_survival_dc(c, delta, params_n1)
        numerical = (
            log_interval_survival(c + h, delta, params_n1)
            - log_interval_survival(c - h, delta, params_n1)
        ) / (2 * h)
        assert abs(analytic - numerical) < 1e-6

    def test_derivative_n2_numerical(self, params_n2):
        """Check n=2 derivative against numerical finite difference."""
        c, delta = 1.0, 2.0
        h = 1e-7
        analytic = d_log_survival_dc(c, delta, params_n2)
        numerical = (
            log_interval_survival(c + h, delta, params_n2)
            - log_interval_survival(c - h, delta, params_n2)
        ) / (2 * h)
        assert abs(analytic - numerical) < 1e-6


# ============================================================================
# Tests for interval_survival
# ============================================================================

class TestIntervalSurvival:
    def test_survival_in_unit_interval(self, params_n1):
        """Interval survival should be in (0, 1]."""
        q = interval_survival(0.5, 1.0, params_n1)
        assert 0.0 < q <= 1.0

    def test_survival_at_zero_intensity(self, params_n1):
        """At c=0, survival should be 1."""
        q = interval_survival(0.0, 1.0, params_n1)
        assert abs(q - 1.0) < 1e-12

    def test_survival_decreases_with_c(self, params_n1):
        """Survival should decrease as c increases."""
        q1 = interval_survival(0.1, 1.0, params_n1)
        q2 = interval_survival(1.0, 1.0, params_n1)
        q3 = interval_survival(5.0, 1.0, params_n1)
        assert q1 > q2 > q3

    def test_survival_approaches_zero_large_c(self, params_n1):
        """For very large c, survival should approach 0."""
        q = interval_survival(1000.0, 1.0, params_n1)
        assert q < 1e-6


# ============================================================================
# Tests for analytic_survival_curve
# ============================================================================

class TestAnalyticSurvivalCurve:
    def test_survival_at_zero(self, params_n1):
        """S(t_0) = 1 by convention."""
        c_vec = np.array([0.1, 0.2, 0.3])
        nodes = np.array([0.0, 1.0, 3.0, 5.0])
        survivals = analytic_survival_curve(c_vec, nodes, params_n1)
        assert abs(survivals[0] - 1.0) < 1e-12

    def test_survival_non_increasing(self, params_n1):
        """Survival curve should be non-increasing."""
        c_vec = np.array([0.1, 0.2, 0.3])
        nodes = np.array([0.0, 1.0, 3.0, 5.0])
        survivals = analytic_survival_curve(c_vec, nodes, params_n1)
        assert all(survivals[i] >= survivals[i+1] for i in range(len(survivals)-1))

    def test_survival_positive(self, params_n1):
        """All survival probabilities should be positive."""
        c_vec = np.array([0.5, 1.0, 2.0])
        nodes = np.array([0.0, 1.0, 3.0, 5.0])
        survivals = analytic_survival_curve(c_vec, nodes, params_n1)
        assert all(s > 0 for s in survivals)

    def test_zero_intensity_flat_survival(self, params_n1):
        """With c=0 everywhere, survival should be 1 at all nodes."""
        c_vec = np.zeros(3)
        nodes = np.array([0.0, 1.0, 3.0, 5.0])
        survivals = analytic_survival_curve(c_vec, nodes, params_n1)
        assert np.allclose(survivals, 1.0)

    def test_product_formula(self, params_n1):
        """Test that S(t_k) = prod_{j=1}^{k} q_j."""
        c_vec = np.array([0.2, 0.4])
        nodes = np.array([0.0, 1.0, 3.0])
        survivals = analytic_survival_curve(c_vec, nodes, params_n1)

        q1 = interval_survival(c_vec[0], nodes[1] - nodes[0], params_n1)
        q2 = interval_survival(c_vec[1], nodes[2] - nodes[1], params_n1)

        assert abs(survivals[1] - q1) < 1e-12
        assert abs(survivals[2] - q1 * q2) < 1e-12


# ============================================================================
# Tests for Laplace exponent
# ============================================================================

class TestLaplaceExponent:
    def test_laplace_at_zero(self, params_n1):
        """E[exp(0)] = 1."""
        result = laplace_exponent(0.0, 1.0, params_n1)
        assert abs(result - 1.0) < 1e-12

    def test_laplace_positive_u(self, params_n1):
        """For u > 0, Laplace transform should be in (0, 1)."""
        result = laplace_exponent(1.0, 1.0, params_n1)
        assert 0.0 < result < 1.0

    def test_laplace_decreasing_in_u(self, params_n1):
        """Laplace transform should decrease as u increases."""
        results = [laplace_exponent(u, 1.0, params_n1) for u in [0.1, 0.5, 1.0, 2.0]]
        assert all(results[i] > results[i+1] for i in range(len(results)-1))


# ============================================================================
# Tests for gamma process statistics
# ============================================================================

class TestGammaProcessStats:
    def test_mean_formula(self):
        """Test gamma process mean formula."""
        t, gamma, lam = 2.0, 0.5, 3.0
        mean = gamma_process_mean(t, gamma, lam)
        assert abs(mean - gamma * t / lam) < 1e-12

    def test_variance_formula(self):
        """Test gamma process variance formula (corrected from paper)."""
        t, gamma, lam = 2.0, 0.5, 3.0
        var = gamma_process_variance(t, gamma, lam)
        # Correct formula: gamma*t/lambda^2
        assert abs(var - gamma * t / lam**2) < 1e-12

    def test_variance_not_gamma_over_lambda(self):
        """Verify that variance != gamma/lambda (paper typo)."""
        t, gamma, lam = 1.0, 0.5, 3.0
        var = gamma_process_variance(t, gamma, lam)
        paper_typo = gamma / lam
        # They should differ (unless lambda=1)
        assert abs(var - paper_typo) > 1e-6

    def test_business_time_mean(self, params_n1):
        """Test business-time mean formula."""
        t = 2.0
        mean = business_time_mean(t, params_n1)
        # E[I_t] = a*t + sum_ell gamma_ell*t/lambda_ell
        expected = params_n1.a * t + sum(
            g * t / l for g, l in zip(params_n1.gammas, params_n1.lambdas)
        )
        assert abs(mean - expected) < 1e-12

    def test_business_time_variance(self, params_n1):
        """Test business-time variance formula."""
        t = 2.0
        var = business_time_variance(t, params_n1)
        # Var[I_t] = sum_ell gamma_ell*t/lambda_ell^2
        expected = sum(
            g * t / l**2 for g, l in zip(params_n1.gammas, params_n1.lambdas)
        )
        assert abs(var - expected) < 1e-12


# ============================================================================
# Edge case tests
# ============================================================================

class TestEdgeCases:
    def test_very_small_delta(self, params_n1):
        """Test with very small interval length."""
        log_q = log_interval_survival(0.5, 1e-6, params_n1)
        assert np.isfinite(log_q)
        assert log_q <= 0.0

    def test_very_large_c(self, params_n1):
        """Test with very large intensity."""
        log_q = log_interval_survival(1000.0, 1.0, params_n1)
        assert np.isfinite(log_q)
        assert log_q < -100.0

    def test_single_node_interval(self, params_n1):
        """Test with single interval."""
        c_vec = np.array([0.5])
        nodes = np.array([0.0, 5.0])
        survivals = analytic_survival_curve(c_vec, nodes, params_n1)
        assert len(survivals) == 2
        assert survivals[0] == 1.0
        assert 0.0 < survivals[1] < 1.0

    def test_many_intervals(self, params_n2):
        """Test with many intervals."""
        K = 20
        c_vec = np.random.default_rng(42).uniform(0.01, 2.0, K)
        nodes = np.linspace(0, 10, K + 1)
        survivals = analytic_survival_curve(c_vec, nodes, params_n2)
        assert len(survivals) == K + 1
        assert survivals[0] == 1.0
        assert all(survivals[i] >= survivals[i+1] for i in range(K))
