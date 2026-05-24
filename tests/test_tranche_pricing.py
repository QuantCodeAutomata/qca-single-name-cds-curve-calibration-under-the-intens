"""
Tests for src/tranche_pricing.py

Validates:
1. Tranche loss fraction computation
2. Tranche pricing (protection and premium legs)
3. Par spread computation
4. Monotonicity of tranche prices
5. Internal consistency checks
"""

import numpy as np
import pytest

from src.intensity_gamma import MultigammaParams
from src.simulation import simulate_gamma_increments, simulate_portfolio_loss
from src.tranche_pricing import (
    TrancheSpec,
    compute_expected_tranche_loss,
    price_all_tranches,
    price_tranche_mc,
    tranche_loss_fraction,
    validate_tranche_monotonicity,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def params_n1():
    return MultigammaParams(a=1.0, gammas=[0.5], lambdas=[2.0])


@pytest.fixture
def nodes():
    return np.array([0.0, 1.0, 3.0, 5.0])


@pytest.fixture
def discount_factors(nodes):
    return np.exp(-0.05 * nodes)


@pytest.fixture
def simple_portfolio_loss(params_n1, nodes):
    """Generate simple portfolio loss paths."""
    n_paths = 5000
    n_names = 20
    rng = np.random.default_rng(42)
    delta_I = simulate_gamma_increments(n_paths, nodes, params_n1, rng)
    c_matrix = np.full((n_names, len(nodes) - 1), 0.05)
    recovery_rates = np.full(n_names, 0.4)
    weights = np.full(n_names, 1.0 / n_names)
    _, portfolio_loss = simulate_portfolio_loss(
        delta_I, c_matrix, nodes, recovery_rates, weights, rng
    )
    return portfolio_loss


# ============================================================================
# Tests for TrancheSpec
# ============================================================================

class TestTrancheSpec:
    def test_basic_creation(self):
        """Test basic tranche creation."""
        t = TrancheSpec(0.0, 0.03)
        assert t.attachment == 0.0
        assert t.detachment == 0.03
        assert t.width == pytest.approx(0.03)

    def test_auto_name(self):
        """Test automatic name generation."""
        t = TrancheSpec(0.03, 0.07)
        assert "3" in t.name
        assert "7" in t.name

    def test_custom_name(self):
        """Test custom name."""
        t = TrancheSpec(0.0, 0.03, name="Equity")
        assert t.name == "Equity"

    def test_invalid_attachment_detachment(self):
        """Test that invalid attachment/detachment raises error."""
        with pytest.raises(AssertionError):
            TrancheSpec(0.07, 0.03)  # attachment > detachment

    def test_invalid_negative_attachment(self):
        """Test that negative attachment raises error."""
        with pytest.raises(AssertionError):
            TrancheSpec(-0.01, 0.03)


# ============================================================================
# Tests for tranche_loss_fraction
# ============================================================================

class TestTrancheLossFraction:
    def test_zero_loss(self):
        """Zero portfolio loss gives zero tranche loss."""
        portfolio_loss = np.zeros((100, 4))
        tl = tranche_loss_fraction(portfolio_loss, 0.0, 0.03)
        assert np.all(tl == 0.0)

    def test_full_loss_equity(self):
        """Full portfolio loss gives full equity tranche loss."""
        portfolio_loss = np.ones((100, 4))
        tl = tranche_loss_fraction(portfolio_loss, 0.0, 0.03)
        assert np.allclose(tl, 1.0)

    def test_loss_below_attachment(self):
        """Loss below attachment gives zero tranche loss."""
        portfolio_loss = np.full((100, 4), 0.02)  # Below 3% attachment
        tl = tranche_loss_fraction(portfolio_loss, 0.03, 0.07)
        assert np.all(tl == 0.0)

    def test_loss_above_detachment(self):
        """Loss above detachment gives full tranche loss."""
        portfolio_loss = np.full((100, 4), 0.10)  # Above 7% detachment
        tl = tranche_loss_fraction(portfolio_loss, 0.03, 0.07)
        assert np.allclose(tl, 1.0)

    def test_partial_loss(self):
        """Test partial tranche loss."""
        # Portfolio loss = 5% (between 3% and 7%)
        portfolio_loss = np.full((100, 4), 0.05)
        tl = tranche_loss_fraction(portfolio_loss, 0.03, 0.07)
        # Tranche loss = (0.05 - 0.03) / (0.07 - 0.03) = 0.5
        assert np.allclose(tl, 0.5)

    def test_in_unit_interval(self):
        """Tranche loss fraction should be in [0, 1]."""
        portfolio_loss = np.random.default_rng(42).uniform(0, 0.3, (100, 4))
        tl = tranche_loss_fraction(portfolio_loss, 0.03, 0.07)
        assert np.all(tl >= 0.0)
        assert np.all(tl <= 1.0)


# ============================================================================
# Tests for price_tranche_mc
# ============================================================================

class TestPriceTrancheMC:
    def test_protection_pv_positive(self, simple_portfolio_loss, nodes, discount_factors):
        """Protection PV should be positive for non-trivial loss."""
        prot_pv, _, _, _ = price_tranche_mc(
            simple_portfolio_loss, nodes, discount_factors, 0.0, 0.03
        )
        assert prot_pv >= 0.0

    def test_premium_pv_positive(self, simple_portfolio_loss, nodes, discount_factors):
        """Premium PV per unit spread should be positive."""
        _, prem_pv, _, _ = price_tranche_mc(
            simple_portfolio_loss, nodes, discount_factors, 0.0, 0.03
        )
        assert prem_pv > 0.0

    def test_par_spread_positive(self, simple_portfolio_loss, nodes, discount_factors):
        """Par spread should be positive."""
        _, _, par_spread, _ = price_tranche_mc(
            simple_portfolio_loss, nodes, discount_factors, 0.0, 0.03
        )
        assert par_spread > 0.0

    def test_equity_higher_spread_than_senior(
        self, simple_portfolio_loss, nodes, discount_factors
    ):
        """Equity tranche should have higher spread than senior tranche."""
        _, _, equity_spread, _ = price_tranche_mc(
            simple_portfolio_loss, nodes, discount_factors, 0.0, 0.03
        )
        _, _, senior_spread, _ = price_tranche_mc(
            simple_portfolio_loss, nodes, discount_factors, 0.15, 0.30
        )
        assert equity_spread > senior_spread

    def test_mc_std_error_positive(self, simple_portfolio_loss, nodes, discount_factors):
        """MC standard error should be positive."""
        _, _, _, mc_se = price_tranche_mc(
            simple_portfolio_loss, nodes, discount_factors, 0.0, 0.03
        )
        assert mc_se > 0.0


# ============================================================================
# Tests for price_all_tranches
# ============================================================================

class TestPriceAllTranches:
    def test_returns_correct_number(self, simple_portfolio_loss, nodes, discount_factors):
        """Should return one result per tranche."""
        tranches = [
            TrancheSpec(0.0, 0.03),
            TrancheSpec(0.03, 0.07),
            TrancheSpec(0.07, 0.10),
        ]
        results = price_all_tranches(
            simple_portfolio_loss, nodes, discount_factors, tranches
        )
        assert len(results) == 3

    def test_result_keys(self, simple_portfolio_loss, nodes, discount_factors):
        """Each result should have required keys."""
        tranches = [TrancheSpec(0.0, 0.03)]
        results = price_all_tranches(
            simple_portfolio_loss, nodes, discount_factors, tranches
        )
        required_keys = [
            "tranche", "attachment", "detachment",
            "protection_pv", "premium_pv_per_unit", "par_spread", "mc_std_error"
        ]
        for key in required_keys:
            assert key in results[0]


# ============================================================================
# Tests for monotonicity
# ============================================================================

class TestMonotonicity:
    def test_equity_tranche_expected_loss_amount_monotone(
        self, simple_portfolio_loss, nodes, discount_factors
    ):
        """Equity tranche expected loss AMOUNT should increase with detachment.

        Note: the normalized protection PV (loss fraction) is NOT necessarily
        monotone in D. The correct monotonicity check is on the unnormalized
        expected loss amount = protection_pv * detachment.
        """
        attachment_grid = np.array([0.0, 0.03, 0.07, 0.10, 0.15, 0.30])
        mono_check = validate_tranche_monotonicity(
            simple_portfolio_loss, nodes, discount_factors, attachment_grid
        )
        assert mono_check["is_monotone"], (
            f"Monotonicity violated: max_violation={mono_check['max_violation']:.4f}"
        )

    def test_expected_loss_amount_increases_with_detachment(
        self, simple_portfolio_loss, nodes, discount_factors
    ):
        """Expected loss AMOUNT for equity tranches should increase with detachment."""
        detachments = [0.03, 0.07, 0.10, 0.15, 0.30]
        amounts = []
        for det in detachments:
            pv, _, _, _ = price_tranche_mc(
                simple_portfolio_loss, nodes, discount_factors, 0.0, det
            )
            # Unnormalized amount = pv * det
            amounts.append(pv * det)

        # Should be non-decreasing
        assert all(amounts[i] <= amounts[i+1] + 1e-4 for i in range(len(amounts)-1))


# ============================================================================
# Tests for expected tranche loss
# ============================================================================

class TestExpectedTrancheLoss:
    def test_expected_loss_in_unit_interval(
        self, simple_portfolio_loss
    ):
        """Expected tranche loss should be in [0, 1]."""
        el = compute_expected_tranche_loss(simple_portfolio_loss, 0.0, 0.03)
        assert 0.0 <= el <= 1.0

    def test_equity_higher_expected_loss(self, simple_portfolio_loss):
        """Equity tranche should have higher expected loss than senior."""
        el_equity = compute_expected_tranche_loss(simple_portfolio_loss, 0.0, 0.03)
        el_senior = compute_expected_tranche_loss(simple_portfolio_loss, 0.15, 0.30)
        assert el_equity >= el_senior
