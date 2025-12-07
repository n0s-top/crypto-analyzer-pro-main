from decimal import Decimal, ROUND_DOWN
from typing import Dict, Any, List
import logging
from app.utils.helpers import ensure_decimal
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class PositionSizing:
    def __init__(self, config: ConfigManager):
        self.config = config
        self.risk_config = config.get_risk_management()
    
    def calculate_kelly_criterion(self, win_probability: Decimal, win_loss_ratio: Decimal) -> Decimal:
        """Calculate position size using Kelly Criterion"""
        try:
            # Kelly formula: f = (bp - q) / b
            # where f is fraction of capital to risk
            # b is win/loss ratio, p is win probability, q is loss probability (1-p)
            
            p = ensure_decimal(win_probability)
            b = ensure_decimal(win_loss_ratio)
            q = Decimal('1') - p
            
            if b <= Decimal('0') or p <= Decimal('0'):
                return Decimal('0')
            
            kelly_fraction = (b * p - q) / b
            # Limit to half Kelly for conservative approach
            half_kelly = kelly_fraction / Decimal('2')
            
            # Ensure it's positive and not more than max risk per trade
            max_risk = ensure_decimal(self.risk_config.get('max_risk_per_trade', 0.02))
            return max(Decimal('0'), min(half_kelly, max_risk)).quantize(Decimal('0.0001'), rounding=ROUND_DOWN)
            
        except Exception as e:
            logger.error(f"Error calculating Kelly criterion: {e}")
            return Decimal('0')
    
    def calculate_volatility_based_position(self, entry_price: Decimal, atr: Decimal, 
                                          atr_multiplier: Decimal = Decimal('2.0')) -> Dict[str, Any]:
        """Calculate position size based on volatility (ATR)"""
        try:
            if atr <= Decimal('0') or entry_price <= Decimal('0'):
                return {
                    'position_size': Decimal('0'),
                    'stop_loss': Decimal('0'),
                    'atr_multiplier': float(atr_multiplier)
                }
            
            # Calculate stop loss based on ATR
            stop_loss = entry_price - (atr * atr_multiplier)
            
            # Use normal position sizing with ATR-based stop loss
            from app.risk.risk_management import risk_manager
            position_info = risk_manager.calculate_position_size(entry_price, stop_loss)
            
            return {
                **position_info,
                'stop_loss': stop_loss.quantize(Decimal('0.00000001'), rounding=ROUND_DOWN),
                'atr_multiplier': float(atr_multiplier),
                'atr_value': atr.quantize(Decimal('0.00000001'), rounding=ROUND_DOWN)
            }
            
        except Exception as e:
            logger.error(f"Error calculating volatility-based position: {e}")
            return {
                'position_size': Decimal('0'),
                'stop_loss': Decimal('0'),
                'error': str(e)
            }
    
    def calculate_multi_timeframe_position(self, analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate position size considering multiple timeframe analysis"""
        try:
            # Extract confidence scores from different timeframes
            tf_scores = {
                '1m': analysis_results.get('1m_score', 0),
                '5m': analysis_results.get('5m_score', 0),
                '15m': analysis_results.get('15m_score', 0),
                '1h': analysis_results.get('1h_score', 0),
                '4h': analysis_results.get('4h_score', 0)
            }
            
            # Calculate weighted average score
            weights = {'1m': 0.1, '5m': 0.2, '15m': 0.3, '1h': 0.3, '4h': 0.1}
            weighted_score = sum(tf_scores[tf] * weights[tf] for tf in tf_scores)
            
            # Adjust risk percentage based on confidence
            base_risk = ensure_decimal(self.risk_config.get('max_risk_per_trade', 0.02))
            adjusted_risk = base_risk * (ensure_decimal(weighted_score) / Decimal('10'))
            
            # Ensure risk is within bounds
            min_risk = base_risk * Decimal('0.1')  # 10% of base risk
            max_risk = base_risk * Decimal('2.0')   # 200% of base risk
            final_risk = max(min_risk, min(adjusted_risk, max_risk))
            
            return {
                'confidence_score': float(weighted_score),
                'base_risk_percentage': float(base_risk * 100),
                'adjusted_risk_percentage': float(final_risk * 100),
                'position_size_multiplier': float(final_risk / base_risk),
                'timeframe_scores': tf_scores
            }
            
        except Exception as e:
            logger.error(f"Error calculating multi-timeframe position: {e}")
            return {
                'confidence_score': 0,
                'adjusted_risk_percentage': float(self.risk_config.get('max_risk_per_trade', 0.02) * 100),
                'error': str(e)
            }
    
    def calculate_correlation_adjusted_position(self, base_position: Decimal, 
                                              correlation_score: Decimal) -> Decimal:
        """Adjust position size based on market correlation"""
        try:
            # correlation_score: -1 (inverse) to +1 (positive correlation)
            # Adjust position size based on correlation
            # Positive correlation: reduce position (higher risk)
            # Negative correlation: increase position (diversification benefit)
            
            adjustment_factor = Decimal('1') - (ensure_decimal(correlation_score) * Decimal('0.3'))
            adjusted_position = base_position * adjustment_factor
            
            return max(Decimal('0'), adjusted_position).quantize(Decimal('0.01'), rounding=ROUND_DOWN)
            
        except Exception as e:
            logger.error(f"Error calculating correlation-adjusted position: {e}")
            return base_position

# Singleton instance
position_sizer = PositionSizing(ConfigManager())