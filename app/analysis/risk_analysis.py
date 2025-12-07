"""
Risk Analysis Module for Crypto Analyzer Pro
"""
from decimal import Decimal
from typing import Dict, Any, List
from app.risk.risk_management import risk_manager
from app.utils.utils import normalize_timeframe


class RiskAnalyzer:
    """Risk Analysis Class"""

    def __init__(self):
        pass

    async def analyze_risk(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform advanced risk analysis using AI trade setup and timeframe-specific strategies"""
        try:
            current_price: Decimal = Decimal(
                str(analysis_data.get("current_price", 0.01))
            )

            entry: Decimal = Decimal(str(analysis_data.get("entry", current_price)))
            fallback_target1: float = (
                float(current_price * Decimal("1.03")) if current_price > 0 else 0.0103
            )
            fallback_target2: float = (
                float(current_price * Decimal("1.08")) if current_price > 0 else 0.0108
            )
            fallback_sl: float = (
                float(current_price * Decimal("0.95")) if current_price > 0 else 0.0095
            )

            if "targets" in analysis_data:
                targets: List[float] = analysis_data.get(
                    "targets", [fallback_target1, fallback_target2]
                )
            else:
                target1: float = analysis_data.get("target_1", fallback_target1)
                target2: float = analysis_data.get("target_2", fallback_target2)
                targets = [target1, target2]

            target_1: Decimal = Decimal(str(targets[0]))
            target_2: Decimal = Decimal(str(targets[1]))
            stop_loss: Decimal = Decimal(
                str(analysis_data.get("stop_loss", fallback_sl))
            )

            try:
                trade_validation: Dict[str, Any] = risk_manager.validate_trade_setup(
                    entry, [target_1, target_2], stop_loss
                )
            except (KeyError, AttributeError) as e:
                print(f"⚠️ Error in validate_trade_setup: {e}. Using default.")
                trade_validation = {"valid": False, "risk_reward": {"avg_rr": 0}}

            # Enhanced position sizing based on AI recommendations
            position_info: Dict[str, Any] = self._calculate_ai_position_size(
                analysis_data, entry, stop_loss
            )

            # Timeframe-specific risk adjustments
            risk_adjustments = self._apply_timeframe_risk_adjustments(
                analysis_data, trade_validation, position_info
            )

            return {
                "entry": float(entry),
                "targets": [float(target_1), float(target_2)],
                "stop_loss": float(stop_loss),
                "trade_validation": trade_validation,
                "position_info": position_info,
                "risk_adjustments": risk_adjustments,
                "risk_analysis_complete": True,
            }

        except Exception as e:
            print(f"❌ Error in risk analysis: {e}")
            return {
                "risk_analysis_complete": False,
                "risk_error": str(e),
                "targets": [0.0103, 0.0108],
                "stop_loss": 0.0095,
                "trade_validation": {"valid": False, "risk_reward": {"avg_rr": 0}},
                "position_info": {},
                "risk_adjustments": {},
            }

    def _calculate_ai_position_size(
        self, analysis_data: Dict[str, Any], entry: Decimal, stop_loss: Decimal
    ) -> Dict[str, Any]:
        """Calculate position size based on AI recommendations and timeframe"""
        try:
            # Get AI-recommended position size percentage
            ai_pos_size_pct = analysis_data.get("position_size_pct", 0.02)  # Default 2%

            # Get timeframe for risk adjustment
            timeframe = analysis_data.get("timeframe", "15m")
            strategy_type = analysis_data.get("strategy_type", "unknown")

            # Base position sizing from risk manager
            base_position_info = risk_manager.calculate_position_size(entry, stop_loss)

            # Adjust position size based on timeframe and strategy
            timeframe_multiplier = self._get_timeframe_risk_multiplier(
                timeframe, strategy_type
            )

            # Apply AI confidence adjustment
            confidence = analysis_data.get("confidence", 0.5)
            confidence_multiplier = min(1.5, max(0.5, confidence * 1.2))  # 0.5x to 1.5x

            # Calculate final position size
            adjusted_pos_size_pct = (
                ai_pos_size_pct * timeframe_multiplier * confidence_multiplier
            )
            adjusted_pos_size_pct = min(
                0.1, max(0.005, adjusted_pos_size_pct)
            )  # Cap at 10%, min 0.5%

            # Update position info
            base_position_info.update(
                {
                    "ai_recommended_pct": ai_pos_size_pct,
                    "timeframe_multiplier": timeframe_multiplier,
                    "confidence_multiplier": confidence_multiplier,
                    "final_position_pct": adjusted_pos_size_pct,
                    "max_position_value": float(
                        entry * Decimal(str(adjusted_pos_size_pct)) * 1000
                    ),  # Assuming $1000 portfolio
                    "risk_amount": float(
                        (entry - stop_loss) * Decimal(str(adjusted_pos_size_pct)) * 1000
                    ),
                }
            )

            return base_position_info

        except Exception as e:
            print(f"❌ Error calculating AI position size: {e}")
            return risk_manager.calculate_position_size(entry, stop_loss)

    def _get_timeframe_risk_multiplier(
        self, timeframe: str, strategy_type: str
    ) -> float:
        """Get risk multiplier based on timeframe and strategy type"""
        # Base multipliers for different timeframes
        timeframe_multipliers = {
            "5m": 0.3,  # Very short-term, lower position size
            "15m": 0.5,  # Short-term scalping
            "30m": 0.7,  # Short-term trading
            "1h": 1.0,  # Base multiplier for 1h
            "4h": 1.2,  # Medium-term
            "1d": 1.5,  # Daily timeframe
            "1w": 2.0,  # Weekly, higher risk tolerance
        }

        # Strategy-specific adjustments
        strategy_multipliers = {
            "scalping": 0.4,
            "day_trading": 0.8,
            "swing_trading": 1.2,
            "position_trading": 1.8,
            "long_term": 2.0,
        }

        tf_multiplier = timeframe_multipliers.get(timeframe, 1.0)
        strategy_multiplier = strategy_multipliers.get(strategy_type, 1.0)

        return tf_multiplier * strategy_multiplier

    def _apply_timeframe_risk_adjustments(
        self,
        analysis_data: Dict[str, Any],
        trade_validation: Dict[str, Any],
        position_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply timeframe-specific risk adjustments"""
        try:
            timeframe = analysis_data.get("timeframe", "15m")
            strategy_type = analysis_data.get("strategy_type", "unknown")
            risk_level = analysis_data.get("risk_level", "medium")

            # Timeframe-specific stop loss adjustments
            sl_adjustments = {
                "5m": {"trailing_stop": 0.005, "max_holding_time": "30 minutes"},
                "15m": {"trailing_stop": 0.01, "max_holding_time": "2 hours"},
                "1h": {"trailing_stop": 0.02, "max_holding_time": "8 hours"},
                "4h": {"trailing_stop": 0.03, "max_holding_time": "24 hours"},
                "1d": {"trailing_stop": 0.05, "max_holding_time": "3 days"},
                "1w": {"trailing_stop": 0.10, "max_holding_time": "2 weeks"},
            }

            adjustments = sl_adjustments.get(
                timeframe, {"trailing_stop": 0.02, "max_holding_time": "4 hours"}
            )

            # Risk level adjustments
            risk_multipliers = {"low": 0.7, "medium": 1.0, "high": 1.3}

            risk_multiplier = risk_multipliers.get(risk_level.lower(), 1.0)
            adjustments["risk_multiplier"] = risk_multiplier
            adjustments["adjusted_stop_loss"] = position_info.get("stop_loss", 0) * (
                1 - risk_multiplier * 0.01
            )

            # Strategy-specific adjustments
            if strategy_type == "scalping":
                adjustments["max_trades_per_day"] = 20
                adjustments["profit_target_per_trade"] = 0.005
            elif strategy_type == "day_trading":
                adjustments["max_trades_per_day"] = 5
                adjustments["profit_target_per_trade"] = 0.02
            elif strategy_type == "swing_trading":
                adjustments["max_trades_per_week"] = 3
                adjustments["profit_target_per_trade"] = 0.05

            return adjustments

        except Exception as e:
            print(f"❌ Error applying timeframe risk adjustments: {e}")
            return {}


# Global instance
risk_analyzer = RiskAnalyzer()