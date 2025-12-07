from decimal import Decimal, ROUND_DOWN
from typing import Dict, Any, List, Tuple
import logging
from app.utils.helpers import ensure_decimal, safe_divide
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class RiskManager:
    def __init__(self, config: ConfigManager):
        self.config = config
        self.risk_config = config.get_risk_management()
        
    def calculate_position_size(self, entry_price: Decimal, stop_loss: Decimal, risk_percentage: Decimal = None) -> Dict[str, Any]:
        """Calculate position size based on risk management rules"""
        try:
            if risk_percentage is None:
                risk_percentage = ensure_decimal(self.risk_config.get('max_risk_per_trade', 0.02))
            
            account_balance = ensure_decimal(self.risk_config.get('account_balance', 10000))
            
            # Calculate risk per token
            risk_per_token = entry_price - stop_loss
            if risk_per_token <= Decimal('0'):
                return {
                    'position_size': Decimal('0'),
                    'risk_amount': Decimal('0'),
                    'risk_per_token': Decimal('0'),
                    'error': 'Invalid risk per token (entry <= stop_loss)'
                }
            
            # Calculate risk amount and position size
            risk_amount = account_balance * risk_percentage
            position_size = risk_amount / risk_per_token
            
            return {
                'position_size': position_size.quantize(Decimal('0.01'), rounding=ROUND_DOWN),
                'risk_amount': risk_amount.quantize(Decimal('0.01'), rounding=ROUND_DOWN),
                'risk_per_token': risk_per_token.quantize(Decimal('0.00000001'), rounding=ROUND_DOWN),
                'risk_percentage': float(risk_percentage * 100),
                'account_balance': account_balance
            }
            
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return {
                'position_size': Decimal('0'),
                'risk_amount': Decimal('0'),
                'error': str(e)
            }
    
    def calculate_risk_reward_ratio(self, entry_price: Decimal, targets: List[Decimal], stop_loss: Decimal) -> Dict[str, Any]:
        """Calculate risk/reward ratio for multiple targets"""
        try:
            if not targets or stop_loss <= Decimal('0'):
                return {
                    'avg_rr': Decimal('0'),
                    'rr_ratios': [],
                    'valid': False
                }
            
            risk = entry_price - stop_loss
            if risk <= Decimal('0'):
                return {
                    'avg_rr': Decimal('0'),
                    'rr_ratios': [],
                    'valid': False
                }
            
            rr_ratios = []
            for target in targets:
                if target > entry_price:
                    reward = target - entry_price
                    rr_ratio = safe_divide(reward, risk)
                    rr_ratios.append(rr_ratio)
            
            if not rr_ratios:
                return {
                    'avg_rr': Decimal('0'),
                    'rr_ratios': [],
                    'valid': False
                }
            
            avg_rr = sum(rr_ratios) / len(rr_ratios)
            min_required_rr = ensure_decimal(self.risk_config.get('min_rr_ratio', 2.0))
            
            return {
                'avg_rr': avg_rr.quantize(Decimal('0.01'), rounding=ROUND_DOWN),
                'rr_ratios': [rr.quantize(Decimal('0.01'), rounding=ROUND_DOWN) for rr in rr_ratios],
                'valid': avg_rr >= min_required_rr,
                'min_required_rr': min_required_rr,
                'meets_requirement': avg_rr >= min_required_rr
            }
            
        except Exception as e:
            logger.error(f"Error calculating risk/reward ratio: {e}")
            return {
                'avg_rr': Decimal('0'),
                'rr_ratios': [],
                'valid': False,
                'error': str(e)
            }
    
    def validate_trade_setup(self, entry_price: Decimal, targets: List[Decimal], stop_loss: Decimal) -> Dict[str, Any]:
        """Validate complete trade setup"""
        position_size = self.calculate_position_size(entry_price, stop_loss)
        rr_analysis = self.calculate_risk_reward_ratio(entry_price, targets, stop_loss)
        
        # Calculate trailing stop
        trailing_stop_factor = ensure_decimal(self.risk_config.get('trailing_stop_factor', 0.5))
        trailing_stop = entry_price - (entry_price - stop_loss) * trailing_stop_factor
        
        is_valid = (
            position_size['position_size'] > Decimal('0') and
            rr_analysis['valid'] and
            entry_price > stop_loss and
            all(target > entry_price for target in targets)
        )
        
        return {
            'is_valid': is_valid,
            'position_size': position_size,
            'risk_reward': rr_analysis,
            'trailing_stop': trailing_stop.quantize(Decimal('0.00000001'), rounding=ROUND_DOWN),
            'trailing_stop_factor': float(trailing_stop_factor),
            'validation_errors': self._get_validation_errors(entry_price, targets, stop_loss, position_size, rr_analysis)
        }
    
    def _get_validation_errors(self, entry: Decimal, targets: List[Decimal], stop_loss: Decimal,
                              position_size: Dict[str, Any], rr_analysis: Dict[str, Any]) -> List[str]:
        """Get validation errors for trade setup"""
        errors = []

        if position_size['position_size'] <= Decimal('0'):
            errors.append('Invalid position size')

        if not rr_analysis['valid']:
            # Safely get min_required_rr with fallback
            min_required_rr = rr_analysis.get('min_required_rr', Decimal('2.0'))
            errors.append(f'Low risk/reward ratio ({rr_analysis["avg_rr"]} < {min_required_rr})')

        if entry <= stop_loss:
            errors.append('Entry price must be greater than stop loss')

        if not targets:
            errors.append('No targets specified')
        else:
            for i, target in enumerate(targets, 1):
                if target <= entry:
                    errors.append(f'Target {i} must be greater than entry price')

        return errors
    
    def calculate_take_profit_levels(self, entry_price: Decimal, stop_loss: Decimal, 
                                   risk_reward_ratios: List[float] = None) -> List[Decimal]:
        """Calculate take profit levels based on risk/reward ratios"""
        if risk_reward_ratios is None:
            risk_reward_ratios = [2.0, 3.0, 4.0]
        
        risk = entry_price - stop_loss
        if risk <= Decimal('0'):
            return []
        
        take_profits = []
        for rr_ratio in risk_reward_ratios:
            profit = risk * ensure_decimal(rr_ratio)
            take_profit = entry_price + profit
            take_profits.append(take_profit.quantize(Decimal('0.00000001'), rounding=ROUND_DOWN))
        
        return take_profits

# Singleton instance
risk_manager = RiskManager(ConfigManager())