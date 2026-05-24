"""
Tests for src/base_correlation.py

Validates:
1. Gaussian copula conditional default probability
2. Expected tranche loss computation
3. Base correlation inversion
4. Mathematical properties (monotonicity, bounds)
"""

import numpy as np
import pytest

from src.base_correlation import (
    compute_base_correlations_from_expected_losses,
    gaussian_copula_default_prob,
    gaussian_copula_expected_loss_homogeneous,
    invert_base_correlation,
)


# ============================================================================
# Tests for gaussian_copula_default_prob
# ============================================================================

class TestGaussianCopulaDefaultProb:
    def test_zero_default_prob(self):
        """Zero unconditional default prob gives zero conditional."""
        p_cond = gaussian_copula_default_prob(0.0, 0.5, 0.0)
        assert p_cond == 0.0

    def test_one_default_prob(self):
        """Unit unconditional default prob gives unit conditional."""
        p_cond = gaussian_copula_default_prob(1.0, 0.5, 0.0)
        assert p_cond == 1.0

    def test_in_unit_interval(self):
        """Conditional default prob should be in [0, 1]."""
        for p_i in [0.01, 0.05, 0.1, 0.3]:
            for rho in [0.1, 0.3, 0.5, 0.7]:
                for m in [-2.0, -1.0, 0.0, 1.0, 2.0]:
                    p_cond = gaussian_copula_default_prob(p_i, rho, m)
                    assert 0.0 <= p_cond <= 1.0

    def test_increases_with_negative_m(self):
        """Conditional default prob increases as m decreases (bad factor)."""
        p_i, rho = 0.05, 0.5
        p_good = gaussian_copula_default_prob(p_i, rho, 2.0)
        p_bad = gaussian_copula_default_prob(p_i, rho, -2.0)
        assert p_bad > p_good

    def test_zero_correlation(self):
        """At rho=0, conditional prob equals unconditional."""
        p_i = 0.05
        for m in [-1.0, 0.0, 1.0]:
            p_cond = gaussian_copula_default_prob(p_i, 1e-6, m)
            assert abs(p_cond - p_i) < 0.01


# ============================================================================
# Tests for gaussian_copula_expected_loss_homogeneous
# ============================================================================

class TestGaussianCopulaExpectedLoss:
    def test_zero_default_prob(self):
        """Zero default prob gives zero expected loss."""
        el = gaussian_copula_expected_loss_homogeneous(
            0.0, 0.4, 125, 0.3, 0.0, 0.03
        )
        assert abs(el) < 1e-6

    def test_expected_loss_in_unit_interval(self):
        """Expected tranche loss should be in [0, 1]."""
        el = gaussian_copula_expected_loss_homogeneous(
            0.05, 0.4, 125, 0.3, 0.0, 0.03
        )
        assert 0.0 <= el <= 1.0

    def test_increases_with_default_prob(self):
        """Expected loss should increase with default probability."""
        el1 = gaussian_copula_expected_loss_homogeneous(
            0.01, 0.4, 125, 0.3, 0.0, 0.03
        )
        el2 = gaussian_copula_expected_loss_homogeneous(
            0.05, 0.4, 125, 0.3, 0.0, 0.03
        )
        assert el2 > el1

    def test_expected_loss_amount_increases_with_detachment(self):
        """Expected equity tranche loss AMOUNT (el * D) should increase with detachment.

        Note: the normalized expected loss fraction E[TL(0,D)] is NOT necessarily
        monotone in D. The correct monotonicity is on the unnormalized amount E[min(L,D)].
        """
        default_prob, recovery, n_names, rho = 0.05, 0.4, 125, 0.3
        el1 = gaussian_copula_expected_loss_homogeneous(
            default_prob, recovery, n_names, rho, 0.0, 0.03
        )
        el2 = gaussian_copula_expected_loss_homogeneous(
            default_prob, recovery, n_names, rho, 0.0, 0.07
        )
        # Expected loss AMOUNT = el * D should be non-decreasing
        assert el1 * 0.03 <= el2 * 0.07 + 1e-6

    def test_correlation_effect_on_senior_tranche(self):
        """For senior tranches, higher correlation increases expected loss.

        When expected portfolio loss << attachment, higher correlation increases
        the probability of large losses reaching the senior tranche.
        """
        # Senior tranche [0.15, 0.30] with default_prob=0.05
        # Expected portfolio loss = 0.05 * 0.6 = 0.03 << 0.15 (attachment)
        el_low = gaussian_copula_expected_loss_homogeneous(
            0.05, 0.4, 125, 0.1, 0.15, 0.30
        )
        el_high = gaussian_copula_expected_loss_homogeneous(
            0.05, 0.4, 125, 0.7, 0.15, 0.30
        )
        # Higher correlation -> more dispersion -> higher senior tranche loss
        assert el_high > el_low


# ============================================================================
# Tests for invert_base_correlation
# ============================================================================

class TestInvertBaseCorrelation:
    def test_inversion_round_trip(self):
        """Test that inversion recovers the original expected loss."""
        rho_true = 0.3
        default_prob = 0.05
        recovery = 0.4
        n_names = 125
        attachment = 0.0
        detachment = 0.03

        # Compute expected loss at rho_true
        el_target = gaussian_copula_expected_loss_homogeneous(
            default_prob, recovery, n_names, rho_true, attachment, detachment
        )

        # Invert to get rho
        rho_inverted = invert_base_correlation(
            el_target, default_prob, recovery, n_names, attachment, detachment
        )

        assert abs(rho_inverted - rho_true) < 1e-4

    def test_result_in_unit_interval(self):
        """Base correlation should be in [0, 1)."""
        rho = invert_base_correlation(
            0.3, 0.05, 0.4, 125, 0.0, 0.03
        )
        assert 0.0 <= rho < 1.0

    def test_zero_expected_loss(self):
        """Zero expected loss gives zero base correlation."""
        rho = invert_base_correlation(0.0, 0.05, 0.4, 125, 0.0, 0.03)
        assert rho == 0.0

    def test_round_trip_multiple_values(self):
        """Test round-trip inversion for multiple expected loss values."""
        default_prob, recovery, n_names = 0.05, 0.4, 125
        attachment, detachment = 0.0, 0.03

        for rho_true in [0.1, 0.3, 0.5, 0.7]:
            el = gaussian_copula_expected_loss_homogeneous(
                default_prob, recovery, n_names, rho_true, attachment, detachment
            )
            if el > 1e-6:
                rho_inv = invert_base_correlation(
                    el, default_prob, recovery, n_names, attachment, detachment
                )
                assert abs(rho_inv - rho_true) < 1e-3, (
                    f"Round-trip failed for rho_true={rho_true}: got {rho_inv:.4f}"
                )


# ============================================================================
# Tests for compute_base_correlations_from_expected_losses
# ============================================================================

class TestComputeBaseCorrelations:
    def test_shape(self):
        """Output should have same shape as input."""
        detachments = np.array([0.03, 0.07, 0.10, 0.15, 0.30])
        expected_losses = np.array([0.3, 0.2, 0.15, 0.1, 0.05])
        bc = compute_base_correlations_from_expected_losses(
            detachments, expected_losses, 0.05, 0.4, 125
        )
        assert len(bc) == len(detachments)

    def test_values_in_unit_interval(self):
        """All base correlations should be in [0, 1)."""
        detachments = np.array([0.03, 0.07, 0.10, 0.15, 0.30])
        expected_losses = np.array([0.3, 0.2, 0.15, 0.1, 0.05])
        bc = compute_base_correlations_from_expected_losses(
            detachments, expected_losses, 0.05, 0.4, 125
        )
        assert np.all(bc >= 0.0)
        assert np.all(bc < 1.0)
