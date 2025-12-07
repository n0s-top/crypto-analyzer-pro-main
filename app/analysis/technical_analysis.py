"""
Technical Analysis Module for Crypto Analyzer Pro
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from decimal import Decimal
from app.analysis.technical import technical_analyzer
from app.utils.utils import calculate_z_score


class TechnicalAnalyzer:
    """Technical Analysis Class"""

    def __init__(self):
        pass

    async def analyze_technicals(self, pool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform technical analysis"""
        try:
            ohlcv_list: List[List[Any]] = pool_data["ohlcv_data"]["data"]["attributes"][
                "ohlcv_list"
            ]

            if not ohlcv_list:
                print("⚠️ No OHLCV data for technical analysis")
                return {
                    "technical_analysis_complete": False,
                    "technical_error": "No OHLCV data",
                    "signal_strength": {"strength": 0, "signals": []},
                    "pump_dump_analysis": {
                        "is_pump": False,
                        "is_dump": False,
                        "confidence": 0.0,
                    },
                }

            df: pd.DataFrame = pd.DataFrame(
                ohlcv_list, columns=["time", "open", "high", "low", "close", "volume"]
            )

            df = technical_analyzer.calculate_indicators(df)

            if df.empty:
                return {
                    "technical_analysis_complete": False,
                    "technical_error": "Empty DataFrame after indicator calculation",
                    "signal_strength": {"strength": 0, "signals": []},
                    "pump_dump_analysis": {
                        "is_pump": False,
                        "is_dump": False,
                        "confidence": 0.0,
                    },
                }

            try:
                signal_strength: Dict[str, Any] = (
                    technical_analyzer.get_signal_strength(df)
                )
            except AttributeError:
                print(
                    "⚠️ get_signal_strength method not implemented in TechnicalAnalyzer. Using default signal."
                )
                signal_strength = self._calculate_signal_strength(df)

            current_price: Decimal = (
                Decimal(str(df["close"].iloc[-1]))
                if not df["close"].empty
                else Decimal("0")
            )
            try:
                pump_dump_analysis: Dict[str, Any] = (
                    technical_analyzer.detect_pump_dump(df, current_price)
                )
            except AttributeError:
                print(
                    "⚠️ detect_pump_dump method not implemented in TechnicalAnalyzer. Using fallback detection."
                )
                pump_dump_analysis = self._detect_pump_dump(df, current_price)

            return {
                "technical_dataframe": df.to_dict(),
                "current_price": float(current_price),
                "signal_strength": signal_strength,
                "pump_dump_analysis": pump_dump_analysis,
                "technical_analysis_complete": True,
            }

        except Exception as e:
            print(f"❌ Error in technical analysis: {e}")
            return {
                "technical_analysis_complete": False,
                "technical_error": str(e),
                "signal_strength": {"strength": 0, "signals": []},
                "pump_dump_analysis": {
                    "is_pump": False,
                    "is_dump": False,
                    "confidence": 0.0,
                },
            }

    def _calculate_signal_strength(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Fallback method cải tiến để tính signal strength"""
        try:
            rsi: float = df["rsi"].iloc[-1] if "rsi" in df.columns else 50.0
            macd: float = df["macd"].iloc[-1] if "macd" in df.columns else 0.0
            macd_signal: float = (
                df["macd_signal"].iloc[-1] if "macd_signal" in df.columns else 0.0
            )
            ema_short: float = (
                df["ema_12"].iloc[-1]
                if "ema_12" in df.columns
                else df["close"].iloc[-1]
            )
            ema_long: float = (
                df["ema_26"].iloc[-1]
                if "ema_26" in df.columns
                else df["close"].iloc[-1]
            )

            volumes: np.ndarray = df["volume"].values
            if len(volumes) >= 20:
                volume_sma: float = np.mean(volumes[-20:])
            else:
                volume_sma = np.mean(volumes)
            current_volume: float = volumes[-1]

            signals: List[str] = []
            raw_strength: float = 0.0

            if rsi < 30:
                signals.append("RSI Oversold (Buy)")
                raw_strength += 2 * 0.25
            elif rsi > 70:
                signals.append("RSI Overbought (Sell)")
                raw_strength -= 2 * 0.25

            if macd > macd_signal and macd > 0:
                signals.append("MACD Bullish Crossover")
                raw_strength += 2 * 0.3
            elif macd < macd_signal and macd < 0:
                signals.append("MACD Bearish Crossover")
                raw_strength -= 2 * 0.3

            if ema_short > ema_long:
                signals.append("EMA Bullish Crossover")
                raw_strength += 1.5 * 0.25
            else:
                raw_strength -= 1.5 * 0.25

            volume_ratio: float = current_volume / volume_sma if volume_sma > 0 else 1.0
            if volume_ratio > 1.5:
                signals.append("High Volume Confirmation")
                raw_strength *= 1.1
            elif volume_ratio < 0.5:
                raw_strength *= 0.9

            strength: float = max(0, min(5, (raw_strength + 5) / 2))

            return {
                "strength": round(strength, 1),
                "signals": signals[:3],
            }
        except Exception as e:
            print(f"❌ Error in improved fallback signal strength: {e}")
            return {"strength": 0.0, "signals": []}

    def _detect_pump_dump(
        self, df: pd.DataFrame, current_price: Decimal
    ) -> Dict[str, Any]:
        """Fallback method cải tiến để detect pump/dump"""
        try:
            if len(df) < 10:
                return {"is_pump": False, "is_dump": False, "confidence": 0.0}

            recent_df: pd.DataFrame = df.tail(10).copy()
            closes: np.ndarray = recent_df["close"].values.astype(float)
            volumes: np.ndarray = recent_df["volume"].values.astype(float)

            cum_change: float = (closes[-1] / closes[0] - 1) * 100
            volume_sma: float = np.mean(volumes)
            volume_spike: bool = volumes[-1] > volume_sma * 2.0

            price_changes: np.ndarray = np.diff(closes) / closes[:-1] * 100
            price_mean: float = np.mean(price_changes)
            price_std: float = np.std(price_changes)
            price_z: float = calculate_z_score(
                price_changes, price_mean, price_std
            )

            volume_mean: float = np.mean(volumes)
            volume_std: float = np.std(volumes)
            volume_z: float = calculate_z_score(volumes, volume_mean, volume_std)

            confidence: float = min(1.0, (abs(price_z) + abs(volume_z)) / 4.0)

            is_pump: bool = (cum_change > 25) and volume_spike and (price_z > 2)
            is_dump: bool = (cum_change < -20) and volume_spike and (price_z < -2)

            return {
                "is_pump": is_pump,
                "is_dump": is_dump,
                "confidence": round(confidence, 2),
            }
        except Exception as e:
            print(f"❌ Error in improved fallback pump/dump detection: {e}")
            return {"is_pump": False, "is_dump": False, "confidence": 0.0}


# Global instance
technical_analyzer_instance = TechnicalAnalyzer()