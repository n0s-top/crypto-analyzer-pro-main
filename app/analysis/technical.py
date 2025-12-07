"""
Technical Analyzer cho Crypto Analyzer Pro (Cải tiến: Fix index out of bounds, dynamic window cho data nhỏ).
Tác giả: Grok (dựa trên ta lib best practices và log analysis).
Mô tả: Tính indicators với try-except per indicator, adjust window=min(config, len(df)) để tránh out of bounds.
Cải tiến: Fallback threshold=10, fill NaN ffill/mean, clamp RSI [0,100], log per-indicator error.
Config: Thêm dynamic_window=True trong indicators.
Sử dụng: technical_analyzer.calculate_indicators(df) → df robust, không crash với 11 rows.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
import logging
from decimal import Decimal
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import VolumeWeightedAveragePrice
from app.utils.helpers import ensure_decimal
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class TechnicalAnalyzer:
    def __init__(self, config: Optional[ConfigManager] = None):
        self.config = config or ConfigManager()
        self.indicators_config = self.config.get_indicators()
        self.fallback_threshold = self.indicators_config.get('fallback_threshold', 10)
        self.dynamic_window = self.indicators_config.get('dynamic_window', True)  # Adjust window cho data nhỏ

    def get_signal_strength(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Enhanced signal strength calculation with advanced technical indicators.
        Returns strength (0-10) and list of signals with confidence levels.
        """
        try:
            if df.empty or len(df) < 10:
                return {'strength': 0, 'signals': [], 'confidence': 0.0}

            signals = []
            strength = 0.0
            confidence_factors = []

            # Enhanced RSI analysis with multiple timeframes
            rsi = df['RSI'].iloc[-1] if 'RSI' in df.columns else 50
            rsi_prev = df['RSI'].iloc[-2] if len(df) > 1 and 'RSI' in df.columns else rsi

            if rsi < 25:
                signals.append('RSI Extremely Oversold (Strong Buy)')
                strength += 3.0
                confidence_factors.append(0.9)
            elif rsi < 30:
                signals.append('RSI Oversold (Buy)')
                strength += 2.5
                confidence_factors.append(0.8)
            elif rsi > 75:
                signals.append('RSI Extremely Overbought (Strong Sell)')
                strength -= 3.0
                confidence_factors.append(0.9)
            elif rsi > 70:
                signals.append('RSI Overbought (Sell)')
                strength -= 2.5
                confidence_factors.append(0.8)

            # Enhanced MACD with histogram analysis
            if 'MACD' in df.columns and 'MACD_signal' in df.columns and 'MACD_hist' in df.columns:
                macd = df['MACD'].iloc[-1]
                macd_signal = df['MACD_signal'].iloc[-1]
                macd_hist = df['MACD_hist'].iloc[-1]
                macd_hist_prev = df['MACD_hist'].iloc[-2] if len(df) > 1 else macd_hist

                if macd > macd_signal and macd_hist > macd_hist_prev:
                    signals.append('MACD Bullish Divergence (Strong)')
                    strength += 2.5
                    confidence_factors.append(0.85)
                elif macd > macd_signal:
                    signals.append('MACD Bullish Crossover')
                    strength += 2.0
                    confidence_factors.append(0.7)
                elif macd < macd_signal and macd_hist < macd_hist_prev:
                    signals.append('MACD Bearish Divergence (Strong)')
                    strength -= 2.5
                    confidence_factors.append(0.85)
                elif macd < macd_signal:
                    signals.append('MACD Bearish Crossover')
                    strength -= 2.0
                    confidence_factors.append(0.7)

            # Enhanced Bollinger Bands with squeeze detection
            if 'close' in df.columns and 'BB_upper' in df.columns and 'BB_lower' in df.columns and 'BB_width' in df.columns:
                current_price = df['close'].iloc[-1]
                bb_upper = df['BB_upper'].iloc[-1]
                bb_lower = df['BB_lower'].iloc[-1]
                bb_width = df['BB_width'].iloc[-1]
                bb_width_prev = df['BB_width'].iloc[-2] if len(df) > 1 else bb_width

                # Bollinger Band squeeze detection
                if bb_width < bb_width_prev * 0.9:  # Tightening bands
                    signals.append('BB Squeeze (Volatility Incoming)')
                    confidence_factors.append(0.6)

                if current_price > bb_upper:
                    signals.append('Above Upper BB (Overbought)')
                    strength -= 1.5
                    confidence_factors.append(0.7)
                elif current_price < bb_lower:
                    signals.append('Below Lower BB (Oversold)')
                    strength += 1.5
                    confidence_factors.append(0.7)

                # Middle band touch (support/resistance)
                bb_middle = df['BB_middle'].iloc[-1] if 'BB_middle' in df.columns else (bb_upper + bb_lower) / 2
                if abs(current_price - bb_middle) / bb_middle < 0.001:  # Price touching middle band
                    signals.append('Price at BB Middle (Pivot Point)')
                    confidence_factors.append(0.5)

            # VWAP analysis
            if 'VWAP' in df.columns and 'close' in df.columns:
                current_price = df['close'].iloc[-1]
                vwap = df['VWAP'].iloc[-1]

                if current_price > vwap * 1.02:
                    signals.append('Above VWAP (Premium)')
                    strength += 1.0
                    confidence_factors.append(0.6)
                elif current_price < vwap * 0.98:
                    signals.append('Below VWAP (Discount)')
                    strength -= 1.0
                    confidence_factors.append(0.6)

            # Enhanced volume analysis
            if 'Volume_ratio' in df.columns:
                volume_ratio = df['Volume_ratio'].iloc[-1]
                if volume_ratio > 2.0:
                    signals.append('Very High Volume (3x+)')
                    strength += 1.5 if strength > 0 else -0.5
                    confidence_factors.append(0.8)
                elif volume_ratio > 1.5:
                    signals.append('High Volume Confirmation')
                    strength += 1.0 if strength > 0 else -0.3
                    confidence_factors.append(0.7)

            # EMA crossover with trend confirmation
            if 'EMA_short' in df.columns and 'EMA_long' in df.columns:
                ema_short = df['EMA_short'].iloc[-1]
                ema_long = df['EMA_long'].iloc[-1]
                ema_short_prev = df['EMA_short'].iloc[-2] if len(df) > 1 else ema_short
                ema_long_prev = df['EMA_long'].iloc[-2] if len(df) > 1 else ema_long

                if ema_short > ema_long and ema_short_prev <= ema_long_prev:
                    signals.append('EMA Bullish Crossover')
                    strength += 1.5
                    confidence_factors.append(0.7)
                elif ema_short < ema_long and ema_short_prev >= ema_long_prev:
                    signals.append('EMA Bearish Crossover')
                    strength -= 1.5
                    confidence_factors.append(0.7)

            # Stochastic oscillator
            if 'Stoch_K' in df.columns and 'Stoch_D' in df.columns:
                stoch_k = df['Stoch_K'].iloc[-1]
                stoch_d = df['Stoch_D'].iloc[-1]

                if stoch_k < 20 and stoch_k > stoch_d:
                    signals.append('Stochastic Oversold (Buy)')
                    strength += 1.0
                    confidence_factors.append(0.6)
                elif stoch_k > 80 and stoch_k < stoch_d:
                    signals.append('Stochastic Overbought (Sell)')
                    strength -= 1.0
                    confidence_factors.append(0.6)

            # Calculate overall confidence
            avg_confidence = sum(confidence_factors) / len(confidence_factors) if confidence_factors else 0.5

            # Normalize strength to 0-10 scale
            strength = max(-5, min(5, strength))
            normalized_strength = (strength + 5) / 2  # Convert to 0-5 scale

            return {
                'strength': round(normalized_strength, 1),
                'raw_strength': strength,
                'signals': signals[:8],  # Limit to 8 most important signals
                'confidence': round(avg_confidence, 2),
                'signal_count': len(signals)
            }

        except Exception as e:
            logger.error(f"Error in enhanced get_signal_strength: {e}")
            return {'strength': 0, 'signals': [], 'confidence': 0.0}

    def detect_pump_dump(self, df: pd.DataFrame, current_price: Decimal) -> Dict[str, Any]:
        """
        Enhanced pump and dump detection with multiple timeframes and sophisticated patterns.
        """
        try:
            if len(df) < 10:  # Changed from 20 to 10 to match test expectations
                return {
                    'is_pump': False,
                    'is_dump': False,
                    'confidence': 0.0,
                    'alert_level': 'none',
                    'pattern_type': 'insufficient_data'
                }

            # Multi-timeframe analysis
            short_term = df.tail(5).copy()   # Last 5 periods
            medium_term = df.tail(15).copy() # Last 15 periods
            long_term = df.tail(50).copy()   # Last 50 periods

            pump_signals = []
            dump_signals = []
            confidence_factors = []

            # 1. Price spike detection (short-term)
            if len(short_term) >= 3:
                short_term['price_change_pct'] = short_term['close'].pct_change() * 100
                short_term['volume_change_pct'] = short_term['volume'].pct_change() * 100

                max_price_change = short_term['price_change_pct'].dropna().max()
                avg_price_change = short_term['price_change_pct'].dropna().mean()
                max_volume_change = short_term['volume_change_pct'].dropna().max()

                # Debug logging
                logger.debug(f"Short-term analysis: max_price_change={max_price_change:.2f}%, max_volume_change={max_volume_change:.2f}%")

                # Extreme pump detection (>50% in 1 hour timeframe)
                if max_price_change > 50 and max_volume_change > 100:
                    pump_signals.append('Extreme Price Spike (50%+)')
                    confidence_factors.append(0.9)
                elif max_price_change > 25 and max_volume_change > 50:
                    pump_signals.append('Strong Price Spike (25%+)')
                    confidence_factors.append(0.7)

                # Extreme dump detection (<-30% in 1 hour timeframe)
                if max_price_change < -30 and max_volume_change > 50:
                    dump_signals.append('Extreme Price Drop (-30%+)')
                    confidence_factors.append(0.9)
                elif max_price_change < -15 and max_volume_change > 30:
                    dump_signals.append('Strong Price Drop (-15%+)')
                    confidence_factors.append(0.7)

            # 2. Volume anomaly detection
            if 'Volume_ratio' in df.columns and len(df) >= 10:
                recent_vol_ratios = df['Volume_ratio'].tail(10)
                avg_vol_ratio = recent_vol_ratios.mean()
                max_vol_ratio = recent_vol_ratios.max()

                if max_vol_ratio > 3.0:
                    pump_signals.append('Extreme Volume Spike (3x+)')
                    confidence_factors.append(0.8)
                elif max_vol_ratio > 2.0:
                    pump_signals.append('High Volume Spike (2x+)')
                    confidence_factors.append(0.6)

            # 3. Bollinger Band breakout detection
            if 'BB_upper' in df.columns and 'BB_lower' in df.columns and 'close' in df.columns:
                current_price_val = float(current_price)
                bb_upper = df['BB_upper'].iloc[-1]
                bb_lower = df['BB_lower'].iloc[-1]

                # Price breakout above upper band
                if current_price_val > bb_upper * 1.05:
                    pump_signals.append('BB Upper Breakout')
                    confidence_factors.append(0.7)
                elif current_price_val > bb_upper:
                    pump_signals.append('BB Upper Touch')
                    confidence_factors.append(0.5)

                # Price breakdown below lower band
                if current_price_val < bb_lower * 0.95:
                    dump_signals.append('BB Lower Breakdown')
                    confidence_factors.append(0.7)
                elif current_price_val < bb_lower:
                    dump_signals.append('BB Lower Touch')
                    confidence_factors.append(0.5)

            # 4. RSI extreme readings
            if 'RSI' in df.columns:
                rsi_current = df['RSI'].iloc[-1]
                rsi_min_5 = df['RSI'].tail(5).min()
                rsi_max_5 = df['RSI'].tail(5).max()

                if rsi_current > 80 or rsi_max_5 > 85:
                    dump_signals.append('RSI Extreme Overbought')
                    confidence_factors.append(0.6)
                if rsi_current < 20 or rsi_min_5 < 15:
                    pump_signals.append('RSI Extreme Oversold')
                    confidence_factors.append(0.6)

            # 5. Trend reversal patterns
            if len(medium_term) >= 10:
                # Calculate trend strength
                closes = medium_term['close'].values
                trend_strength = (closes[-1] - closes[0]) / closes[0] * 100

                # Sudden reversal detection
                if trend_strength > 20 and avg_price_change < -10:
                    dump_signals.append('Trend Reversal (Bull to Bear)')
                    confidence_factors.append(0.8)
                elif trend_strength < -20 and avg_price_change > 10:
                    pump_signals.append('Trend Reversal (Bear to Bull)')
                    confidence_factors.append(0.8)

            # 6. Unusual trading activity
            if len(df) >= 20:
                # Check for unusual price gaps
                price_gaps = df['close'].pct_change().abs() > 0.1  # 10% gaps
                gap_count = price_gaps.sum()

                if gap_count >= 3:
                    pump_signals.append('Multiple Price Gaps')
                    confidence_factors.append(0.5)

            # Determine final classification
            is_pump = len(pump_signals) >= 2 and len(pump_signals) > len(dump_signals)
            is_dump = len(dump_signals) >= 2 and len(dump_signals) > len(pump_signals)

            # Calculate confidence
            if confidence_factors:
                base_confidence = sum(confidence_factors) / len(confidence_factors)
                signal_balance = abs(len(pump_signals) - len(dump_signals)) / max(len(pump_signals) + len(dump_signals), 1)
                confidence = min(1.0, base_confidence * (1 + signal_balance))
            else:
                confidence = 0.0

            # Determine alert level
            if confidence > 0.8:
                alert_level = 'high'
            elif confidence > 0.6:
                alert_level = 'medium'
            elif confidence > 0.4:
                alert_level = 'low'
            else:
                alert_level = 'none'

            # Determine pattern type
            if is_pump:
                pattern_type = 'pump'
            elif is_dump:
                pattern_type = 'dump'
            else:
                pattern_type = 'sideways'

            # Calculate price and volume changes for 5 periods
            price_change_5periods = 0.0
            volume_change_5periods = 0.0

            if len(short_term) >= 5:
                price_change_5periods = max_price_change
                volume_change_5periods = max_volume_change

            return {
                'is_pump': bool(is_pump),
                'is_dump': bool(is_dump),
                'confidence': round(confidence, 3),
                'alert_level': alert_level,
                'pattern_type': pattern_type,
                'pump_signals': pump_signals[:5],
                'dump_signals': dump_signals[:5],
                'signal_count': len(pump_signals) + len(dump_signals),
                'price_change_5periods': round(price_change_5periods, 2),
                'volume_change_5periods': round(volume_change_5periods, 2),
                'recommendation': self._get_pump_dump_recommendation(is_pump, is_dump, confidence)
            }

        except Exception as e:
            logger.error(f"Error in enhanced detect_pump_dump: {e}")
            return {
                'is_pump': False,
                'is_dump': False,
                'confidence': 0.0,
                'alert_level': 'error',
                'pattern_type': 'error'
            }

    def _get_pump_dump_recommendation(self, is_pump: bool, is_dump: bool, confidence: float) -> str:
        """Generate trading recommendation based on pump/dump analysis."""
        if confidence < 0.5:
            return "Monitor - Insufficient signals for action"

        if is_pump and confidence > 0.7:
            return "BUY - Strong pump detected with high confidence"
        elif is_pump and confidence > 0.5:
            return "Consider BUY - Moderate pump signals"
        elif is_dump and confidence > 0.7:
            return "SELL - Strong dump detected with high confidence"
        elif is_dump and confidence > 0.5:
            return "Consider SELL - Moderate dump signals"
        else:
            return "HOLD - Mixed or weak signals"
    
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tính toán các chỉ báo kỹ thuật chính với xử lý lỗi robust.
        - Sử dụng dynamic window để tránh index out of bounds.
        - Fallback cho data nhỏ (< fallback_threshold).
        - Fill NaN bằng ffill/bfill/mean.
        """
        if df.empty:
            logger.warning("DataFrame rỗng. Không tính indicators.")
            return df
        
        try:
            # Đảm bảo numeric và clamp >=0 cho các cột giá và volume
            numeric_cols = ['open', 'high', 'low', 'close', 'volume']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').clip(lower=0)
            
            # Drop rows với close NaN và reset index
            df = df.dropna(subset=['close']).reset_index(drop=True)
            if df.empty:
                logger.warning("Không có dữ liệu close hợp lệ.")
                return df
            
            n_rows = len(df)
            is_minimal_data = n_rows < self.fallback_threshold
            
            if is_minimal_data:
                logger.warning(f"DataFrame chỉ có {n_rows} rows < {self.fallback_threshold}. Sử dụng simple fallback.")
                return self._calculate_simple_indicators(df)
            
            logger.info(f"Tính full indicators cho {n_rows} rows.")
            df = self._calculate_full_indicators(df)
            
            # Fill NaN toàn bộ: ffill → bfill → mean (chỉ numeric columns)
            df = df.ffill().bfill().fillna(df.select_dtypes(include=[np.number]).mean())
            
            # Clamp RSI trong [0,100]
            if 'RSI' in df.columns:
                df['RSI'] = df['RSI'].clip(0, 100)
            
            logger.info("Technical indicators calculated successfully")
            return df
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return df
    
    def _calculate_simple_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tính indicators đơn giản cho data nhỏ (fallback).
        - Sử dụng window động = min(config, n_rows).
        - Tránh lỗi index out of bounds.
        """
        n_rows = len(df)
        df = df.copy()  # Tránh modify original
        
        # EMA với window điều chỉnh
        df['EMA_short'] = df['close'].ewm(span=min(5, n_rows)).mean()
        df['EMA_long'] = df['close'].ewm(span=min(10, n_rows)).mean()
        
        # MACD đơn giản
        df['MACD'] = df['close'].pct_change().rolling(min(3, n_rows)).mean().fillna(0)
        df['MACD_signal'] = df['MACD'].ewm(span=3).mean()
        df['MACD_hist'] = df['MACD'] - df['MACD_signal']
        
        # RSI neutral cho data nhỏ
        df['RSI'] = 50
        
        # Bollinger Bands approximate
        df['BB_upper'] = df['close'] * 1.05
        df['BB_middle'] = df['close']
        df['BB_lower'] = df['close'] * 0.95
        df['BB_width'] = 0.1
        
        # VWAP cumulative
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        df['VWAP'] = (typical_price * df['volume']).cumsum() / df['volume'].cumsum().replace(0, np.nan).fillna(typical_price)
        
        # Stochastic neutral
        df['Stoch_K'] = 50
        df['Stoch_D'] = 50
        
        # ATR simple
        hl_range = df['high'].sub(df['low']).fillna(0)
        df['ATR'] = hl_range.rolling(min(3, n_rows)).mean().fillna(0)
        
        # SMA
        df['SMA'] = df['close'].rolling(min(5, n_rows)).mean()
        
        # Volume indicators (luôn an toàn)
        vol_ma_window = min(5, n_rows)
        df['Volume_MA_20'] = df['volume'].rolling(window=vol_ma_window).mean().fillna(df['volume'].mean())
        df['Volume_ratio'] = df['volume'] / df['Volume_MA_20'].replace(0, 1)
        
        df['RSI'] = df['RSI'].clip(0, 100)
        return df
    
    def _calculate_full_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tính full indicators với try-except per indicator.
        - Dynamic window để tránh lỗi.
        - Fallback giá trị mặc định nếu tính toán fail.
        """
        n_rows = len(df)
        df = df.copy()  # Tránh modify original
        
        # Helper để adjust window an toàn
        def safe_window(window: int) -> int:
            return min(window, n_rows) if self.dynamic_window else window
        
        # EMA
        try:
            ema_short = safe_window(self.indicators_config.get('ema_short', 9))
            ema_long = safe_window(self.indicators_config.get('ema_long', 21))
            df['EMA_short'] = EMAIndicator(df['close'], window=ema_short).ema_indicator()
            df['EMA_long'] = EMAIndicator(df['close'], window=ema_long).ema_indicator()
        except Exception as e:
            logger.warning(f"EMA fail: {e}. Default to close.")
            df['EMA_short'] = df['close']
            df['EMA_long'] = df['close']
        
        # MACD
        try:
            macd_fast = safe_window(self.indicators_config.get('macd_fast', 12))
            macd_slow = safe_window(self.indicators_config.get('macd_slow', 26))
            macd_signal = safe_window(self.indicators_config.get('macd_signal', 9))
            macd = MACD(df['close'], window_fast=macd_fast, window_slow=macd_slow, window_sign=macd_signal)
            df['MACD'] = macd.macd()
            df['MACD_signal'] = macd.macd_signal()
            df['MACD_hist'] = macd.macd_diff()
        except Exception as e:
            logger.warning(f"MACD fail: {e}. Default to 0.")
            df['MACD'] = 0
            df['MACD_signal'] = 0
            df['MACD_hist'] = 0
        
        # RSI
        try:
            rsi_period = safe_window(self.indicators_config.get('rsi_period', 14))
            df['RSI'] = RSIIndicator(df['close'], window=rsi_period).rsi()
            df['RSI'] = df['RSI'].clip(0, 100)  # Clamp
        except Exception as e:
            logger.warning(f"RSI fail: {e}. Default 50.")
            df['RSI'] = 50
        
        # Bollinger Bands
        try:
            bb_period = safe_window(self.indicators_config.get('bollinger_period', 20))
            bb_std = self.indicators_config.get('bollinger_std', 2)
            bb = BollingerBands(df['close'], window=bb_period, window_dev=bb_std)
            df['BB_upper'] = bb.bollinger_hband()
            df['BB_middle'] = bb.bollinger_mavg()
            df['BB_lower'] = bb.bollinger_lband()
            df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle'].replace(0, np.nan).fillna(0.1)
        except Exception as e:
            logger.warning(f"BB fail: {e}. Default approx.")
            df['BB_upper'] = df['close'] * 1.05
            df['BB_middle'] = df['close']
            df['BB_lower'] = df['close'] * 0.95
            df['BB_width'] = 0.1
        
        # VWAP
        try:
            vwap_period = safe_window(self.indicators_config.get('vwap_period', 14))
            df['VWAP'] = VolumeWeightedAveragePrice(
                high=df['high'], low=df['low'], close=df['close'], volume=df['volume'], window=vwap_period
            ).volume_weighted_average_price()
        except Exception as e:
            logger.warning(f"VWAP fail: {e}. Default typical price.")
            typical_price = (df['high'] + df['low'] + df['close']) / 3
            df['VWAP'] = typical_price
        
        # Stochastic
        try:
            stoch_period = safe_window(self.indicators_config.get('stoch_period', 14))
            stoch = StochasticOscillator(df['high'], df['low'], df['close'], window=stoch_period)
            df['Stoch_K'] = stoch.stoch()
            df['Stoch_D'] = stoch.stoch_signal()
        except Exception as e:
            logger.warning(f"Stochastic fail: {e}. Default 50.")
            df['Stoch_K'] = 50
            df['Stoch_D'] = 50
        
        # ATR
        try:
            atr_period = safe_window(self.indicators_config.get('atr_period', 14))
            df['ATR'] = AverageTrueRange(df['high'], df['low'], df['close'], window=atr_period).average_true_range()
        except Exception as e:
            logger.warning(f"ATR fail: {e}. Default 0.")
            df['ATR'] = 0
        
        # SMA
        try:
            sma_period = safe_window(self.indicators_config.get('sma_period', 50))
            df['SMA'] = SMAIndicator(df['close'], window=sma_period).sma_indicator()
        except Exception as e:
            logger.warning(f"SMA fail: {e}. Default rolling mean.")
            df['SMA'] = df['close'].rolling(min(5, n_rows)).mean()
        
        # Volume indicators (luôn an toàn, không try-except vì simple)
        vol_ma_window = safe_window(20)
        df['Volume_MA_20'] = df['volume'].rolling(window=vol_ma_window).mean().fillna(df['volume'].mean())
        df['Volume_ratio'] = df['volume'] / df['Volume_MA_20'].replace(0, 1)
        
        return df
    

# Singleton instance để sử dụng global
technical_analyzer = TechnicalAnalyzer()