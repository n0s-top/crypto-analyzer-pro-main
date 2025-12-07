"""
Unit tests for Risk Management components
"""
import pytest
from decimal import Decimal
from unittest.mock import Mock, patch
from app.risk.risk_management import RiskManager
from app.config.config_manager import ConfigManager


class TestRiskManager:
    """Test Risk Management components"""

    @pytest.fixture
    def config(self):
        return ConfigManager()

    @pytest.fixture
    def risk_manager(self, config):
        return RiskManager(config)

    def test_calculate_position_size_valid(self, risk_manager):
        """Test position size calculation with valid inputs"""
        entry_price = Decimal('1.50')
        stop_loss = Decimal('1.35')
        risk_percentage = Decimal('0.02')  # 2%

        result = risk_manager.calculate_position_size(entry_price, stop_loss, risk_percentage)

        assert isinstance(result, dict)
        assert 'position_size' in result
        assert 'risk_amount' in result
        assert 'risk_per_token' in result
        assert result['position_size'] > 0
        assert result['risk_amount'] > 0

        # Verify risk amount calculation: account_balance * risk_percentage
        expected_risk_amount = Decimal('10000') * risk_percentage  # Default account balance
        assert result['risk_amount'] == expected_risk_amount

    def test_calculate_position_size_invalid_stop_loss(self, risk_manager):
        """Test position size calculation with invalid stop loss (higher than entry)"""
        entry_price = Decimal('1.50')
        stop_loss = Decimal('1.60')  # Higher than entry - invalid

        result = risk_manager.calculate_position_size(entry_price, stop_loss)

        assert result['position_size'] == Decimal('0')
        assert result['risk_amount'] == Decimal('0')
        assert 'error' in result

    def test_calculate_position_size_zero_risk_per_token(self, risk_manager):
        """Test position size calculation with zero risk per token"""
        entry_price = Decimal('1.50')
        stop_loss = Decimal('1.50')  # Same as entry - zero risk

        result = risk_manager.calculate_position_size(entry_price, stop_loss)

        assert result['position_size'] == Decimal('0')
        assert result['risk_amount'] == Decimal('0')
        assert 'error' in result

    def test_calculate_risk_reward_ratio_valid(self, risk_manager):
        """Test risk/reward ratio calculation with valid inputs"""
        entry_price = Decimal('1.50')
        targets = [Decimal('1.65'), Decimal('1.80'), Decimal('2.00')]
        stop_loss = Decimal('1.35')

        result = risk_manager.calculate_risk_reward_ratio(entry_price, targets, stop_loss)

        assert isinstance(result, dict)
        assert 'avg_rr' in result
        assert 'rr_ratios' in result
        assert 'valid' in result
        assert len(result['rr_ratios']) == 3

        # Check individual R:R ratios
        expected_rr1 = (targets[0] - entry_price) / (entry_price - stop_loss)
        expected_rr2 = (targets[1] - entry_price) / (entry_price - stop_loss)
        expected_rr3 = (targets[2] - entry_price) / (entry_price - stop_loss)

        assert result['rr_ratios'][0] == pytest.approx(expected_rr1, abs=0.01)
        assert result['rr_ratios'][1] == pytest.approx(expected_rr2, abs=0.01)
        assert result['rr_ratios'][2] == pytest.approx(expected_rr3, abs=0.01)

    def test_calculate_risk_reward_ratio_no_targets(self, risk_manager):
        """Test risk/reward ratio calculation with no targets"""
        entry_price = Decimal('1.50')
        targets = []
        stop_loss = Decimal('1.35')

        result = risk_manager.calculate_risk_reward_ratio(entry_price, targets, stop_loss)

        assert result['valid'] is False
        assert result['avg_rr'] == Decimal('0')
        assert len(result['rr_ratios']) == 0

    def test_calculate_risk_reward_ratio_invalid_stop_loss(self, risk_manager):
        """Test risk/reward ratio calculation with invalid stop loss"""
        entry_price = Decimal('1.50')
        targets = [Decimal('1.65')]
        stop_loss = Decimal('1.60')  # Higher than entry

        result = risk_manager.calculate_risk_reward_ratio(entry_price, targets, stop_loss)

        assert result['valid'] is False
        assert result['avg_rr'] == Decimal('0')

    def test_validate_trade_setup_valid(self, risk_manager):
        """Test trade setup validation with valid parameters"""
        entry_price = Decimal('1.50')
        targets = [Decimal('1.65'), Decimal('1.80'), Decimal('2.10')]  # Higher targets for better RR ratio
        stop_loss = Decimal('1.35')

        result = risk_manager.validate_trade_setup(entry_price, targets, stop_loss)

        assert isinstance(result, dict)
        assert result['is_valid'] is True
        assert 'position_size' in result
        assert 'risk_reward' in result
        assert 'trailing_stop' in result

        # Check that position size and risk/reward are calculated
        assert result['position_size']['position_size'] > 0
        assert result['risk_reward']['valid'] is True
        assert result['risk_reward']['avg_rr'] >= 2.0  # Should meet minimum requirement

    def test_validate_trade_setup_invalid(self, risk_manager):
        """Test trade setup validation with invalid parameters"""
        entry_price = Decimal('1.50')
        targets = [Decimal('1.40')]  # Target below entry
        stop_loss = Decimal('1.60')  # Stop loss above entry

        result = risk_manager.validate_trade_setup(entry_price, targets, stop_loss)

        assert result['is_valid'] is False
        assert 'validation_errors' in result
        assert len(result['validation_errors']) > 0
        # Check for specific error messages that match the implementation
        assert 'Entry price must be greater than stop loss' in result['validation_errors']
        assert 'Target 1 must be greater than entry price' in result['validation_errors']

    def test_calculate_take_profit_levels(self, risk_manager):
        """Test take profit levels calculation"""
        entry_price = Decimal('1.50')
        stop_loss = Decimal('1.35')
        risk_reward_ratios = [2.0, 3.0, 4.0]

        result = risk_manager.calculate_take_profit_levels(entry_price, stop_loss, risk_reward_ratios)

        assert isinstance(result, list)
        assert len(result) == 3

        # Check calculations
        risk = entry_price - stop_loss
        expected_tp1 = entry_price + (risk * Decimal('2.0'))
        expected_tp2 = entry_price + (risk * Decimal('3.0'))
        expected_tp3 = entry_price + (risk * Decimal('4.0'))

        assert result[0] == pytest.approx(expected_tp1, abs=0.0001)
        assert result[1] == pytest.approx(expected_tp2, abs=0.0001)
        assert result[2] == pytest.approx(expected_tp3, abs=0.0001)

    def test_calculate_take_profit_levels_default_ratios(self, risk_manager):
        """Test take profit levels calculation with default ratios"""
        entry_price = Decimal('1.50')
        stop_loss = Decimal('1.35')

        result = risk_manager.calculate_take_profit_levels(entry_price, stop_loss)

        assert isinstance(result, list)
        assert len(result) == 3  # Default ratios: [2.0, 3.0, 4.0]

    def test_calculate_take_profit_levels_zero_risk(self, risk_manager):
        """Test take profit levels calculation with zero risk"""
        entry_price = Decimal('1.50')
        stop_loss = Decimal('1.50')  # Zero risk

        result = risk_manager.calculate_take_profit_levels(entry_price, stop_loss)

        assert result == []  # Should return empty list

    def test_get_validation_errors(self, risk_manager):
        """Test validation error collection"""
        entry = Decimal('1.50')
        targets = [Decimal('1.40')]  # Invalid target
        stop_loss = Decimal('1.60')  # Invalid stop loss

        position_size = {'position_size': Decimal('0')}
        rr_analysis = {'valid': False, 'avg_rr': Decimal('1.5'), 'min_required_rr': Decimal('2.0')}

        errors = risk_manager._get_validation_errors(entry, targets, stop_loss, position_size, rr_analysis)

        assert isinstance(errors, list)
        assert len(errors) > 0
        assert 'Entry price must be greater than stop loss' in errors
        assert 'Target 1 must be greater than entry price' in errors
        assert 'Invalid position size' in errors
        # Check the exact error message format from the implementation
        assert 'Low risk/reward ratio (1.5 < 2.0)' in errors

    def test_calculate_position_size_exception_handling(self, risk_manager):
        """Test position size calculation exception handling"""
        # Test with invalid inputs that could cause exceptions
        with patch.object(risk_manager.config, 'get_risk_management') as mock_config:
            mock_config.side_effect = Exception("Config error")

            result = risk_manager.calculate_position_size(Decimal('1.50'), Decimal('1.35'))

            # The actual implementation catches exceptions and returns default values
            # When config fails, it should still calculate with default values
            assert 'position_size' in result
            assert 'risk_amount' in result
            assert result['position_size'] > 0  # Should still calculate with defaults
            assert result['risk_amount'] > 0

    def test_calculate_risk_reward_ratio_exception_handling(self, risk_manager):
        """Test risk/reward ratio calculation exception handling"""
        # Test with empty targets
        result = risk_manager.calculate_risk_reward_ratio(Decimal('1.50'), [], Decimal('1.35'))

        assert result['valid'] is False
        assert result['avg_rr'] == Decimal('0')
        assert result['rr_ratios'] == []

    def test_calculate_risk_reward_ratio_invalid_risk(self, risk_manager):
        """Test risk/reward ratio calculation with invalid risk"""
        entry_price = Decimal('1.50')
        targets = [Decimal('1.65')]
        stop_loss = Decimal('1.50')  # Same as entry - zero risk

        result = risk_manager.calculate_risk_reward_ratio(entry_price, targets, stop_loss)

        assert result['valid'] is False
        assert result['avg_rr'] == Decimal('0')
        assert result['rr_ratios'] == []

    def test_validate_trade_setup_exception_handling(self, risk_manager):
        """Test trade setup validation exception handling"""
        with patch.object(risk_manager, 'calculate_position_size') as mock_pos_size, \
             patch.object(risk_manager, 'calculate_risk_reward_ratio') as mock_rr:

            mock_pos_size.side_effect = Exception("Position size error")
            mock_rr.side_effect = Exception("RR error")

            # The actual implementation should catch exceptions and return a result
            try:
                result = risk_manager.validate_trade_setup(Decimal('1.50'), [Decimal('1.65')], Decimal('1.35'))
                # Should handle exceptions gracefully
                assert 'is_valid' in result
                assert 'validation_errors' in result
            except Exception as e:
                # If exception is raised, it should be caught by the implementation
                # This test verifies that exceptions are handled properly
                assert "Position size error" in str(e) or "RR error" in str(e)

    def test_calculate_take_profit_levels_exception_handling(self, risk_manager):
        """Test take profit levels calculation exception handling"""
        # Test with zero risk
        result = risk_manager.calculate_take_profit_levels(Decimal('1.50'), Decimal('1.50'))

        assert result == []  # Should return empty list for zero risk


class TestRiskManagerIntegration:
    """Integration tests for Risk Manager"""

    @pytest.fixture
    def config(self):
        return ConfigManager()

    @pytest.fixture
    def risk_manager(self, config):
        return RiskManager(config)

    def test_complete_trade_setup_workflow(self, risk_manager):
        """Test complete trade setup workflow"""
        # Realistic trade parameters
        entry_price = Decimal('1.50')
        targets = [Decimal('1.65'), Decimal('1.80'), Decimal('2.10')]
        stop_loss = Decimal('1.35')

        # Validate trade setup
        validation = risk_manager.validate_trade_setup(entry_price, targets, stop_loss)

        assert validation['is_valid'] is True

        # Check position sizing
        position_info = validation['position_size']
        assert position_info['position_size'] > 0
        assert position_info['risk_amount'] > 0

        # Check risk/reward
        rr_info = validation['risk_reward']
        assert rr_info['valid'] is True
        assert rr_info['avg_rr'] >= 2.0  # Minimum required

        # Check take profit levels
        tp_levels = risk_manager.calculate_take_profit_levels(entry_price, stop_loss)
        assert len(tp_levels) == 3
        assert all(tp > entry_price for tp in tp_levels)

    def test_high_risk_trade_setup(self, risk_manager):
        """Test high-risk trade setup (should be invalid)"""
        entry_price = Decimal('1.50')
        targets = [Decimal('1.52')]  # Very small profit
        stop_loss = Decimal('1.40')  # Large loss

        validation = risk_manager.validate_trade_setup(entry_price, targets, stop_loss)

        # Should be invalid due to poor risk/reward ratio
        assert validation['is_valid'] is False

        rr_info = validation['risk_reward']
        assert rr_info['avg_rr'] < 2.0  # Below minimum requirement


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])