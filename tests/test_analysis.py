"""
Unit tests for Analysis components
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, AsyncMock
from decimal import Decimal
from app.analysis.technical import TechnicalAnalyzer
from app.analysis.fundamental import FundamentalAnalyzer
from app.analysis.ml_predictor import MLPredictor


class TestTechnicalAnalyzer:
    """Test Technical Analysis components"""

    @pytest.fixture
    def analyzer(self):
        return TechnicalAnalyzer()

    @pytest.fixture
    def sample_dataframe(self):
        """Create sample OHLCV dataframe for testing"""
        dates = pd.date_range('2023-01-01', periods=100, freq='1H')
        np.random.seed(42)
        data = {
            'time': dates,
            'open': np.random.uniform(1.0, 2.0, 100),
            'high': np.random.uniform(1.5, 2.5, 100),
            'low': np.random.uniform(0.5, 1.5, 100),
            'close': np.random.uniform(1.0, 2.0, 100),
            'volume': np.random.uniform(1000, 10000, 100)
        }
        return pd.DataFrame(data)

    def test_get_signal_strength_bullish(self, analyzer, sample_dataframe):
        """Test signal strength calculation for bullish signals"""
        # Add bullish indicators to dataframe
        sample_dataframe['RSI'] = 25  # Oversold
        sample_dataframe['MACD'] = 0.1
        sample_dataframe['MACD_signal'] = 0.05
        sample_dataframe['EMA_short'] = sample_dataframe['close'] * 1.02
        sample_dataframe['EMA_long'] = sample_dataframe['close'] * 0.98
        sample_dataframe['Volume_MA_20'] = sample_dataframe['volume'] * 0.8
        sample_dataframe['Volume_ratio'] = 1.8  # High volume

        result = analyzer.get_signal_strength(sample_dataframe)

        assert isinstance(result, dict)
        assert 'strength' in result
        assert 'signals' in result
        assert result['strength'] >= 0
        assert result['strength'] <= 5

    def test_get_signal_strength_bearish(self, analyzer, sample_dataframe):
        """Test signal strength calculation for bearish signals"""
        # Add bearish indicators to dataframe
        sample_dataframe['RSI'] = 75  # Overbought
        sample_dataframe['MACD'] = -0.1
        sample_dataframe['MACD_signal'] = -0.05
        sample_dataframe['EMA_short'] = sample_dataframe['close'] * 0.98
        sample_dataframe['EMA_long'] = sample_dataframe['close'] * 1.02
        sample_dataframe['Volume_MA_20'] = sample_dataframe['volume'] * 1.2
        sample_dataframe['Volume_ratio'] = 0.3  # Low volume

        result = analyzer.get_signal_strength(sample_dataframe)

        assert isinstance(result, dict)
        assert result['strength'] >= 0
        assert result['strength'] <= 5

    def test_detect_pump_dump_pump(self, analyzer):
        """Test pump detection with proper thresholds"""
        # Create pump pattern that meets detection criteria:
        # max_price_change > 20, avg_volume_change > 50, volatility > 5
        pump_df = pd.DataFrame({
            'time': range(15),  # More than 10 rows required
            'open': [1.0] * 15,
            'high': [1.0] * 15,
            'low': [1.0] * 15,
            'close': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # First 10 stable
                      1.5, 2.0, 3.0, 4.5, 6.0],  # Last 5: 500% increase (meets >20% threshold)
            'volume': [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,  # First 10 stable
                       2000, 5000, 10000, 20000, 50000]  # Last 5: high volume increase (meets >50% threshold)
        })

        result = analyzer.detect_pump_dump(pump_df, Decimal('6.0'))

        assert isinstance(result, dict)
        assert 'is_pump' in result
        assert 'is_dump' in result
        assert 'confidence' in result
        assert 'price_change_5periods' in result
        assert 'volume_change_5periods' in result
        assert isinstance(result['is_pump'], bool)
        assert isinstance(result['is_dump'], bool)
        assert isinstance(result['confidence'], (int, float))
        assert result['confidence'] >= 0.0
        assert result['confidence'] <= 1.0

    def test_detect_pump_dump_dump(self, analyzer):
        """Test dump detection with proper thresholds"""
        # Create dump pattern that meets detection criteria:
        # max_price_change < -15, avg_volume_change > 30, volatility > 4
        dump_df = pd.DataFrame({
            'time': range(15),  # More than 10 rows required
            'open': [6.0] * 15,
            'high': [6.0] * 15,
            'low': [6.0] * 15,
            'close': [6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0,  # First 10 stable
                      5.0, 4.0, 3.0, 2.0, 1.0],  # Last 5: 83% decrease (meets <-15% threshold)
            'volume': [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,  # First 10 stable
                       2000, 5000, 10000, 20000, 50000]  # Last 5: high volume increase (meets >30% threshold)
        })

        result = analyzer.detect_pump_dump(dump_df, Decimal('1.0'))

        assert isinstance(result, dict)
        assert 'is_pump' in result
        assert 'is_dump' in result
        assert 'confidence' in result
        assert 'price_change_5periods' in result
        assert 'volume_change_5periods' in result
        assert isinstance(result['is_pump'], bool)
        assert isinstance(result['is_dump'], bool)
        assert isinstance(result['confidence'], (int, float))
        assert result['confidence'] >= 0.0
        assert result['confidence'] <= 1.0

    def test_detect_pump_dump_insufficient_data(self, analyzer):
        """Test pump/dump detection with insufficient data"""
        # Less than 10 rows should return default values
        small_df = pd.DataFrame({
            'time': range(5),
            'open': [1.0] * 5,
            'high': [1.0] * 5,
            'low': [1.0] * 5,
            'close': [1.0, 1.1, 1.2, 1.3, 1.4],
            'volume': [1000, 1100, 1200, 1300, 1400]
        })

        result = analyzer.detect_pump_dump(small_df, Decimal('1.4'))

        assert result['is_pump'] is False
        assert result['is_dump'] is False
        assert result['confidence'] == 0.0

    def test_detect_pump_dump_exception_handling(self, analyzer):
        """Test pump/dump detection exception handling"""
        # Empty dataframe should handle gracefully
        empty_df = pd.DataFrame()

        result = analyzer.detect_pump_dump(empty_df, Decimal('1.0'))

        assert result['is_pump'] is False
        assert result['is_dump'] is False
        assert result['confidence'] == 0.0


class TestFundamentalAnalyzer:
    """Test Fundamental Analysis components"""

    @pytest.fixture
    def analyzer(self):
        return FundamentalAnalyzer()

    @pytest.mark.asyncio
    async def test_analyze_fundamentals_success(self, analyzer):
        """Test successful fundamental analysis"""
        pool_data = {
            'token_0_address': 'test_token_address',
            'current_price': 1.23,
            'market_cap': 1000000,
            'volume_24h': 50000,
            'liquidity': 100000
        }

        with patch.object(analyzer, '_get_holders_info', new_callable=AsyncMock) as mock_holders, \
             patch.object(analyzer, '_get_tokenomics_info', new_callable=AsyncMock) as mock_tokenomics, \
             patch.object(analyzer, '_get_developer_activity', new_callable=AsyncMock) as mock_dev:

            mock_holders.return_value = {
                'total_holders': 1000,
                'top_10_percent': 25.0,
                'concentration_risk': False
            }
            mock_tokenomics.return_value = {
                'total_supply': 1000000,
                'circulating_supply': 800000,
                'mint_revoked': True
            }
            mock_dev.return_value = {
                'dev_percentage': 2.0,
                'dev_score': 8.0
            }

            result = await analyzer.analyze_fundamentals(pool_data)

            assert result['success'] is True
            assert 'fundamental_score' in result
            assert result['fundamental_score'] >= 0
            assert result['fundamental_score'] <= 10

    @pytest.mark.asyncio
    async def test_analyze_fundamentals_no_token_address(self, analyzer):
        """Test fundamental analysis with no token address"""
        pool_data = {}

        result = await analyzer.analyze_fundamentals(pool_data)

        assert 'error' in result
        assert 'No token address provided' in result['error']
        assert result.get('success') is not True  # Should not be successful

    @pytest.mark.asyncio
    async def test_analyze_fundamentals_exception_handling(self, analyzer):
        """Test fundamental analysis exception handling"""
        pool_data = {
            'token_0_address': 'test_token_address'
        }

        with patch.object(analyzer, '_get_holders_info', new_callable=AsyncMock) as mock_holders:
            mock_holders.side_effect = Exception("Test error")

            result = await analyzer.analyze_fundamentals(pool_data)

            assert result['success'] is False
            assert 'error' in result
            assert result['fundamental_score'] == 0

    @pytest.mark.asyncio
    async def test_get_holders_info_success(self, analyzer):
        """Test successful holders info retrieval"""
        token_address = 'test_token_address'

        with patch('app.analysis.fundamental.solana_client') as mock_solana:
            mock_solana.get_token_largest_accounts = AsyncMock(return_value=[
                {'address': 'addr1', 'amount': '1000000'},
                {'address': 'addr2', 'amount': '500000'}
            ])
            mock_solana.get_token_supply = AsyncMock(return_value={'amount': Decimal('10000000')})

            result = await analyzer._get_holders_info(token_address)

            assert 'total_holders' in result
            assert 'top_10_percent' in result
            assert 'concentration_risk' in result

    @pytest.mark.asyncio
    async def test_get_holders_info_exception(self, analyzer):
        """Test holders info exception handling"""
        token_address = 'test_token_address'

        with patch('app.analysis.fundamental.solana_client') as mock_solana:
            mock_solana.get_token_largest_accounts = AsyncMock(side_effect=Exception("API Error"))

            result = await analyzer._get_holders_info(token_address)

            assert result['total_holders'] == 0
            assert 'error' in result

    @pytest.mark.asyncio
    async def test_get_tokenomics_info_success(self, analyzer):
        """Test successful tokenomics info retrieval"""
        token_address = 'test_token_address'

        with patch('app.analysis.fundamental.solana_client') as mock_solana:
            mock_solana.get_token_supply = AsyncMock(return_value={'ui_amount': 1000000, 'decimals': 9})
            mock_solana.get_mint_authority = AsyncMock(return_value='Unknown')
            mock_solana.get_circulating_supply = AsyncMock(return_value=800000)

            result = await analyzer._get_tokenomics_info(token_address)

            assert 'total_supply' in result
            assert 'circulating_supply' in result
            assert 'mint_revoked' in result
            assert result['mint_revoked'] is True

    @pytest.mark.asyncio
    async def test_get_tokenomics_info_exception(self, analyzer):
        """Test tokenomics info exception handling"""
        token_address = 'test_token_address'

        with patch('app.analysis.fundamental.solana_client') as mock_solana:
            mock_solana.get_token_supply = AsyncMock(side_effect=Exception("API Error"))

            result = await analyzer._get_tokenomics_info(token_address)

            assert result['total_supply'] == 0
            assert 'error' in result

    @pytest.mark.asyncio
    async def test_get_developer_activity(self, analyzer):
        """Test developer activity retrieval"""
        token_address = 'test_token_address'

        result = await analyzer._get_developer_activity(token_address)

        assert 'dev_percentage' in result
        assert 'dev_score' in result
        assert result['dev_percentage'] == 0.0
        assert result['dev_score'] == 0.0

    def test_calculate_fundamental_score_high_score(self, analyzer):
        """Test fundamental score calculation with high score"""
        holders_info = {
            'total_holders': 1500,
            'top_10_percent': 25.0
        }
        tokenomics_info = {
            'mint_revoked': True
        }
        dev_activity = {
            'dev_percentage': 2.0
        }

        score = analyzer._calculate_fundamental_score(holders_info, tokenomics_info, dev_activity)

        assert score >= 0
        assert score <= 10
        assert isinstance(score, float)

    def test_calculate_fundamental_score_low_score(self, analyzer):
        """Test fundamental score calculation with low score"""
        holders_info = {
            'total_holders': 5,
            'top_10_percent': 90.0
        }
        tokenomics_info = {
            'mint_revoked': False,
            'mint_authority': 'SomeAuthority'
        }
        dev_activity = {
            'dev_percentage': 25.0
        }

        score = analyzer._calculate_fundamental_score(holders_info, tokenomics_info, dev_activity)

        assert score >= 0
        assert score <= 10
        assert isinstance(score, float)


class TestMLPredictor:
    """Test ML Predictor components"""

    @pytest.fixture
    def predictor(self):
        return MLPredictor()

    def test_extract_features_valid_data(self, predictor):
        """Test feature extraction with valid data"""
        analysis_data = {
            'price_change_24h': 15.5,
            'volume_ratio': 2.0,
            'signal_strength': {'strength': 3.5, 'rsi': 65},
            'liquidity': 50000,
            'market_cap': 1000000
        }

        features = predictor.extract_features(analysis_data)

        assert features is not None
        assert isinstance(features, pd.DataFrame)
        assert len(features.columns) > 0
        assert len(features) == 1  # One row

    def test_extract_features_missing_data(self, predictor):
        """Test feature extraction with missing data"""
        analysis_data = {}  # Empty data

        features = predictor.extract_features(analysis_data)

        assert features is not None
        assert isinstance(features, pd.DataFrame)

    def test_predict_pump_probability_with_model(self, predictor):
        """Test pump probability prediction with ML model"""
        analysis_data = {
            'price_change_24h': 10.0,
            'volume_ratio': 1.5,
            'signal_strength': {'strength': 4.0, 'rsi': 60},
            'liquidity': 100000,
            'market_cap': 2000000
        }

        with patch.object(predictor, 'model') as mock_model, \
             patch.object(predictor, 'scaler') as mock_scaler:

            mock_model.predict_proba = Mock(return_value=[[0.3, 0.7]])
            mock_scaler.transform = Mock(return_value=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])

            result = predictor.predict_pump_probability(analysis_data)

            assert isinstance(result, dict)
            assert 'pump_probability' in result
            assert 'is_pump' in result
            assert 'confidence' in result
            assert result['pump_probability'] >= 0
            assert result['pump_probability'] <= 1

    def test_predict_pump_probability_rule_based(self, predictor):
        """Test pump probability prediction with rule-based fallback"""
        analysis_data = {
            'price_change_24h': 20.0,
            'volume_ratio': 3.0,
            'signal_strength': {'strength': 4.5, 'rsi': 70},
            'liquidity': 200000,
            'market_cap': 5000000
        }

        with patch.object(predictor, 'model', None):  # Force rule-based
            result = predictor.predict_pump_probability(analysis_data)

            assert isinstance(result, dict)
            assert 'pump_probability' in result
            assert 'model_type' in result
            assert result['model_type'] == 'rule_based'


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])