#!/usr/bin/env python3
"""
Crypto Analyzer Pro - Professional Crypto Trading Analysis System
Phiên bản đã được tối ưu hóa và cải tiến
"""
import aiohttp
import asyncio
import logging
import sys
import time
from datetime import datetime
from decimal import Decimal
from typing import Dict, Any, List, Optional, TypedDict
import pandas as pd
import numpy as np
import importlib.util
import os
import re
import json
from dotenv import load_dotenv
from types import MethodType
from colorama import Fore, Style, init
import warnings
from datetime import datetime, timezone



warnings.filterwarnings("ignore", category=RuntimeWarning)
# Load environment variables
load_dotenv()

# Initialize colorama
init(autoreset=True)
logger = logging.getLogger(__name__)

# Disable all logging for clean output
logging.disable(logging.CRITICAL)
logging.getLogger("aiohttp").setLevel(logging.CRITICAL)
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
logging.getLogger("app").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("httpx").setLevel(logging.CRITICAL)
logging.getLogger("solana").setLevel(logging.CRITICAL)
logging.getLogger("solana.rpc").setLevel(logging.CRITICAL)
logging.getLogger("websockets").setLevel(logging.CRITICAL)

# Suppress asyncio cleanup warnings during shutdown
import sys

original_excepthook = sys.excepthook


def suppressed_excepthook(exc_type, exc_value, exc_traceback):
    # Suppress all exception messages
    return


sys.excepthook = suppressed_excepthook


# Import các modules
try:
    from app.config.config_manager import ConfigManager
    from app.utils.logging import setup_logging
    from app.utils.monitoring import start_monitoring_server
    # Note: ensure_decimal, safe_divide, validate_token_address available if needed
    from app.utils.utils import (
        format_crypto_value, calculate_pool_age, parse_timestamp,
        get_creation_date_from_ohlcv, normalize_timeframe,
        extract_timeframe_from_text, calculate_z_score, SuppressStderr
    )
    from app.api.geckoterminal import gecko_client
    from app.api.multi_source_fetcher import multi_source_fetcher
    from app.analysis.technical import technical_analyzer
    from app.analysis.fundamental import fundamental_analyzer
    from app.analysis.ml_predictor import ml_predictor
    from app.analysis.enhanced_trainer import enhanced_trainer
    from app.risk.risk_management import risk_manager
    from app.api.openrouter import openrouter_client
    from app.api.solana_rpc import solana_client
    from app.api.dexscreener import dexscreener_client
    from app.api.twitter_api import twitter_client
    from app.models.database import db_manager
except ImportError as e:
    logger.error(f"Import error: {e}")
    sys.exit(1)


class AnalysisResult(TypedDict, total=False):
    """Định nghĩa kiểu dữ liệu cho kết quả phân tích"""

    pool_address: str
    token_name: str
    current_price: float
    price_change_24h: float
    volume_24h: float
    liquidity: float
    market_cap: float
    fdv: float
    circulating_supply: float
    technical_dataframe: Dict[str, Any]
    signal_strength: Dict[str, Any]
    pump_dump_analysis: Dict[str, Any]
    fundamental_score: float
    ml_prediction: Dict[str, Any]
    entry: float
    targets: List[float]
    stop_loss: float
    trade_validation: Dict[str, Any]
    position_info: Dict[str, Any]
    mc_at_entry: float
    mc_at_targets: List[float]
    mc_at_stop_loss: float
    final_score: float
    analysis_time: str
    success: bool
    error: Optional[str]
    # Advanced AI features
    timeframe: str
    multi_timeframe: Dict[str, str]
    strategy_type: str
    market_regime: str
    winrate: float
    confidence: float
    position_size_pct: float
    recommended_holding_period: str
    risk_level: str
    timeframe_analysis: str
    timeframe_reasoning: str
    strategy_notes: str
    ai_summary: str
    risk_adjustments: Dict[str, Any]


class AppConfig:
    """Lớp quản lý cấu hình ứng dụng với validation"""

    def __init__(self):
        self.pool_addresses = []
        self.timeframe = "auto"  # AI will auto-select optimal timeframe
        self.ohlcv_limit = 1000
        self.max_concurrent = 10  # Increased for better parallel processing
        self.config_manager = ConfigManager()

    def load_config(self) -> List[str]:
        """Load và validate cấu hình, trả về danh sách lỗi"""
        errors = []

        try:
            # Load từ config manager
            self.pool_addresses = self.config_manager.get_pool_addresses()
            self.timeframe = self.config_manager.get("timeframe", "auto")
            self.ohlcv_limit = self.config_manager.get(
                "ohlcv_limit", 200
            )  # Reduced for faster API calls
            self.max_concurrent = self.config_manager.get("max_concurrent", 10)

            # Validation
            if not self.pool_addresses:
                errors.append("Không có địa chỉ pool nào được cấu hình")

            if self.max_concurrent <= 0:
                errors.append("max_concurrent phải là số dương")

            if self.ohlcv_limit <= 0:
                errors.append("ohlcv_limit phải là số dương")

        except Exception as e:
            errors.append(f"Lỗi khi load cấu hình: {e}")

        return errors




class CryptoAnalyzerPro:
    def __init__(self):
        self.config = AppConfig()
        errors = self.config.load_config()
        if errors:
            for error in errors:
                logger.error(error)
            if "Không có địa chỉ pool nào được cấu hình" in errors:
                sys.exit(1)

        self.results: List[AnalysisResult] = []
        self.semaphore: asyncio.Semaphore = asyncio.Semaphore(
            self.config.max_concurrent
        )

    async def _analyze_ai_trade(
        self, pool_data: Dict[str, Any], market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Advanced AI timeframe analysis with multi-timeframe support and strategy recommendations.
        """
        try:
            # First try advanced analysis, fallback to basic if needed
            advanced_result = await self._analyze_ai_trade_advanced(
                pool_data, market_data
            )
            if advanced_result:
                return advanced_result

            # Fallback to basic analysis
            return await self._analyze_ai_trade_basic(pool_data, market_data)
        except Exception as e:
            logger.error(f"Error in advanced AI trade analysis: {e}")
            return await self._analyze_ai_trade_basic(pool_data, market_data)

    async def _analyze_ai_trade_advanced(
        self, pool_data: Dict[str, Any], market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Advanced AI analysis with multi-timeframe strategies and risk management.
        """
        try:
            current_price = pool_data.get("current_price", 0.0)
            technical_data = pool_data.get("technical_dataframe", {})

            # Extract comprehensive technical indicators
            indicators = self._extract_technical_indicators(technical_data)

            # Determine market regime
            market_regime = self._determine_market_regime(market_data, indicators)

            prompt = f"""
PHÂN TÍCH TOKEN ĐỂ TÌM DIP BUYING CƠ HỘI:
Tên: {pool_data.get('token_name', 'Không xác định')}
Giá: ${current_price:.8f}
Vốn hóa: ${market_data.get('market_cap', 0):,.0f}
Khối lượng 24h: ${market_data.get('volume_24h', 0):,.0f}
Thay đổi 24h: {market_data.get('price_change_24h', 0):.1f}%

CHỈ BÁO KỸ THUẬT (TÌM DIP): {indicators[:200]}...

CHIẾN LƯỢC DIP BUYING CHO MEME COIN:
- TÌM ĐIỂM MUA: Khi giá giảm 20-50% từ đỉnh gần nhất
- OVERSOLD SIGNALS: RSI < 30, MACD bearish, volume spike down
- REVERSAL PATTERNS: Hammer, doji, bullish divergence
- VOLUME ANALYSIS: Panic selling volume cao, sau đó giảm dần
- SUPPORT LEVELS: Tìm các mức hỗ trợ mạnh, trendline bounces

PHÂN TÍCH XU HƯỚNG GIÁ:
1. Tính toán drawdown từ đỉnh gần nhất
2. Xác định mức độ oversold (RSI, stochastic, Bollinger)
3. Tìm dấu hiệu capitulation (volume spike + price drop)
4. Xác định potential rebound zones
5. Đánh giá risk/reward của dip buying setup

HƯỚNG DẪN ĐIỂM VÀO CHO MEME COIN (DIP BUYING):
- PHÂN TÍCH NẾN ĐỂ TÌM SUPPORT: Dùng nến 1h/4h để tìm mức hỗ trợ thực tế
- TÍNH TOÁN FIBONACCI RETRACEMENT: Entry tại 0.382, 0.5, hoặc 0.618 retracement
- OVERSOLD + SUPPORT: RSI < 30 kết hợp với support level
- VOLUME PROFILE: Tìm vùng giá có volume cao (strong support)
- WHALE ACCUMULATION: Dấu hiệu whale mua vào vùng dip
- BREAKDOWN PATTERN: Entry khi giá break lên từ consolidation

CHIẾN LƯỢC ENTRY CHÍNH XÁC:
- ENTRY = Current Price * 0.95-0.98 (dưới 2-5% để có fills tốt)
- TARGET = Entry * 1.5-2.0 (50-100% gain từ entry thực tế)
- STOP LOSS = Entry * 0.85 (15% stop loss từ entry)

PHẢN HỒI JSON:
{{
  "primary_timeframe": "TIMEFRAME_TỰ_ĐỘNG_CHỌN",
  "timeframe_reasoning": "Giải thích chi tiết tại sao timeframe này phù hợp với meme coin này",
  "strategy_type": "dip_buying",
  "entry": {current_price * 0.96:.8f},
  "target_1": {current_price * 1.45:.8f},
  "target_2": {current_price * 1.85:.8f},
  "stop_loss": {current_price * 0.81:.8f},
  "winrate": 0.70,
  "confidence": 0.80,
  "entry_reasoning": "Giải thích tại sao entry này tốt cho dip buying"
}}
"""

            response: Optional[str] = await openrouter_client.get_ai_analysis(prompt)
            if not response:
                return {}

            try:
                # Clean and extract JSON from response
                ai_trade: Dict[str, Any] = self._parse_ai_response(response)

                if not ai_trade:
                    return {}

                # Validate and normalize timeframes
                primary_tf = normalize_timeframe(
                    ai_trade.get("primary_timeframe", "15m")
                )
                secondary_tf = normalize_timeframe(
                    ai_trade.get("secondary_timeframe", "1h")
                )
                higher_tf = normalize_timeframe(
                    ai_trade.get("higher_timeframe", "4h")
                )

                # Enhanced trade setup with dip buying optimization
                raw_entry: float = ai_trade.get("entry", current_price)

                # Apply dip buying logic: ensure entry is below current price
                if raw_entry >= current_price:
                    # Calculate better entry based on technical analysis
                    better_entry = self._calculate_optimal_entry(current_price, technical_data)
                    entry: float = better_entry
                else:
                    entry: float = raw_entry

                target1: float = ai_trade.get("target_1", entry * 1.03)
                target2: float = ai_trade.get("target_2", entry * 1.08)
                stop_loss: float = ai_trade.get("stop_loss", entry * 0.95)

                # Advanced metrics
                winrate: float = ai_trade.get("winrate", 0.6)
                risk_reward: float = ai_trade.get("risk_reward", 2.0)
                confidence: float = ai_trade.get("confidence", 0.7)
                position_size_pct: float = ai_trade.get("position_size_pct", 0.02)

                ai_trade.update(
                    {
                        "timeframe": primary_tf,
                        "targets": [target1, target2],
                        "winrate": winrate,
                        "risk_reward": risk_reward,
                        "confidence": confidence,
                        "ai_summary": f"RR: {risk_reward:.1f} | Win: {winrate:.0%} | Conf: {confidence:.0%} | Strategy: {ai_trade.get('strategy_type', 'unknown')}",
                    }
                )

                # Add defaults for fields that might not be provided by AI
                ai_trade.setdefault("strategy_type", "day_trading")
                ai_trade.setdefault("market_regime", "sideways_consolidation")
                ai_trade.setdefault("recommended_holding_period", "2-4 hours")
                ai_trade.setdefault("risk_level", "medium")
                ai_trade.setdefault("position_size_pct", 0.025)
                ai_trade.setdefault(
                    "multi_timeframe",
                    {
                        "primary": primary_tf,
                        "secondary": secondary_tf,
                        "higher": higher_tf,
                    },
                )

                return ai_trade

            except Exception as e:
                return {}

        except Exception as e:
            return {}

    async def _analyze_ai_trade_basic(
        self, pool_data: Dict[str, Any], market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Basic AI trade analysis (fallback method).
        """
        try:
            current_price = pool_data.get("current_price", 0.0)
            technical_data = pool_data.get("technical_dataframe", {})

            # Extract key technical indicators for better AI analysis
            rsi = "N/A"
            macd = "N/A"
            volume_sma = "N/A"

            if technical_data:
                # Try to extract RSI
                if "rsi" in technical_data and technical_data["rsi"]:
                    rsi_values = [
                        v for v in technical_data["rsi"].values() if v is not None
                    ]
                    rsi = f"{rsi_values[-1]:.1f}" if rsi_values else "N/A"

                # Try to extract MACD
                if "macd" in technical_data and technical_data["macd"]:
                    macd_values = [
                        v for v in technical_data["macd"].values() if v is not None
                    ]
                    macd = f"{macd_values[-1]:.4f}" if macd_values else "N/A"

                # Try to extract volume SMA
                if "volume" in technical_data and technical_data["volume"]:
                    volume_values = [
                        v for v in technical_data["volume"].values() if v is not None
                    ]
                    if len(volume_values) >= 20:
                        volume_sma = f"{sum(volume_values[-20:])/20:.0f}"

            prompt = f"""
Token: {pool_data.get('token_name', 'Không xác định')}
Giá: ${current_price:.8f}
Vốn hóa: ${market_data.get('market_cap', 0):,.0f}
Khối lượng 24h: ${market_data.get('volume_24h', 0):,.0f}
Thay đổi: {market_data.get('price_change_24h', 0):.1f}%

RSI: {rsi} | MACD: {macd}

TỰ ĐỘNG CHỌN TIMEFRAME TỐI ƯU:
- Vốn hóa nhỏ/biến động cao → 5m hoặc 15m
- Vốn hóa trung bình/biến động vừa → 15m hoặc 1h
- Vốn hóa lớn/ổn định → 1h hoặc 4h

HƯỚNG DẪN GIAO DỊCH CHO MEME COIN:
- PHÂN TÍCH SUPPORT: Dùng nến 1h để tìm mức hỗ trợ thực tế
- ENTRY TỐT: Current Price * 0.95-0.98 (dưới 2-5% để có fills tốt)
- TARGET CAO: 45% và 85% so với entry (dip recovery potential)
- STOP LOSS: 19% dưới entry (phù hợp với biến động meme coin)

JSON:
{{
"timeframe": "TỰ_ĐỘNG_CHỌN",
"timeframe_reasoning": "Timeframe phù hợp để phát hiện dip và support levels",
"entry": {current_price * 0.96:.8f},
"target_1": {current_price * 1.45:.8f},
"target_2": {current_price * 1.85:.8f},
"stop_loss": {current_price * 0.81:.8f},
"winrate": 0.65,
"confidence": 0.75,
"entry_reasoning": "Entry dưới current price để tận dụng dip buying"
}}
"""

            response: Optional[str] = await openrouter_client.get_ai_analysis(prompt)
            if not response:
                return {}

            try:
                # Use robust JSON parsing
                ai_trade: Dict[str, Any] = self._parse_ai_response(response)

                if not ai_trade:
                    # Try to extract timeframe from raw response as fallback
                    extracted_timeframe = extract_timeframe_from_text(response)
                    if extracted_timeframe:
                        return {
                            "timeframe": extracted_timeframe,
                            "ai_summary": "Trích xuất từ phản hồi AI",
                            "targets": [current_price * 1.03, current_price * 1.08],
                            "stop_loss": current_price * 0.95,
                            "winrate": 0.5,
                        }
                    return {}

                # Validate and normalize timeframe
                timeframe = ai_trade.get("timeframe", "15m")
                timeframe = normalize_timeframe(timeframe)

                # Enhanced fallback logic with dip buying optimization
                raw_entry: float = ai_trade.get("entry", current_price)

                # Apply dip buying logic: ensure entry is below current price
                if raw_entry >= current_price:
                    # Calculate better entry based on technical analysis
                    better_entry = self._calculate_optimal_entry(current_price, technical_data)
                    entry: float = better_entry
                else:
                    entry: float = raw_entry

                target1: float = ai_trade.get("target_1", entry * 1.03)
                target2: float = ai_trade.get("target_2", entry * 1.08)
                stop_loss: float = ai_trade.get("stop_loss", entry * 0.95)
                winrate: float = ai_trade.get("winrate", 0.5)
                risk_reward: float = ai_trade.get("risk_reward", 1.0)
                confidence: float = ai_trade.get("confidence", 0.5)

                ai_trade.update(
                    {
                        "timeframe": timeframe,
                        "targets": [target1, target2],
                        "winrate": winrate,
                        "risk_reward": risk_reward,
                        "confidence": confidence,
                        "ai_summary": f"RR: {risk_reward:.1f} | Winrate: {winrate:.0%} | Confidence: {confidence:.0%}",
                        # ✅ Bổ sung mặc định để tránh thiếu field
                        "multi_timeframe": {
                            "primary": timeframe,
                            "secondary": "1h",
                            "higher": "4h",
                        },
                        "strategy_type": "day_trading",
                        "market_regime": "sideways_consolidation",
                        "recommended_holding_period": "2-4 hours",
                        "risk_level": "medium",
                        "position_size_pct": 0.025,
                    }
                )

                return ai_trade

            except Exception as e:
                # Try to extract timeframe from raw response as final fallback
                extracted_timeframe = extract_timeframe_from_text(response)
                if extracted_timeframe:
                    return {
                        "timeframe": extracted_timeframe,
                        "ai_summary": "Trích xuất từ phản hồi AI",
                        "targets": [current_price * 1.03, current_price * 1.08],
                        "stop_loss": current_price * 0.95,
                        "winrate": 0.5,
                    }
                return {}
        except Exception as e:
            return {}

    def _extract_technical_indicators(self, technical_data: Dict[str, Any]) -> str:
        """Extract and format technical indicators for AI analysis with enhanced dip detection."""
        indicators = []

        try:
            # RSI with oversold emphasis
            if "rsi" in technical_data and technical_data["rsi"]:
                rsi_values = [
                    v for v in technical_data["rsi"].values() if v is not None
                ]
                if rsi_values:
                    current_rsi = rsi_values[-1]
                    rsi_status = "OVERSOLD" if current_rsi < 30 else "OVERBOUGHT" if current_rsi > 70 else "NEUTRAL"
                    indicators.append(f"RSI: {current_rsi:.1f} ({rsi_status})")

            # MACD with crossover detection
            if "macd" in technical_data and technical_data["macd"]:
                macd_values = [
                    v for v in technical_data["macd"].values() if v is not None
                ]
                if macd_values:
                    current_macd = macd_values[-1]
                    macd_status = "BULLISH" if current_macd > 0 else "BEARISH"
                    indicators.append(f"MACD: {current_macd:.4f} ({macd_status})")

            # Moving Averages with crossover detection
            for ma_type in ["ema_12", "ema_26", "sma_50"]:
                if ma_type in technical_data and technical_data[ma_type]:
                    ma_values = [
                        v for v in technical_data[ma_type].values() if v is not None
                    ]
                    if ma_values:
                        current_ma = ma_values[-1]
                        indicators.append(f"{ma_type.upper()}: {current_ma:.4f}")

            # Enhanced Volume Analysis
            if "volume" in technical_data and technical_data["volume"]:
                volume_values = [
                    v for v in technical_data["volume"].values() if v is not None
                ]
                if len(volume_values) >= 20:
                    volume_sma = sum(volume_values[-20:]) / 20
                    current_volume = volume_values[-1]
                    volume_ratio = current_volume / volume_sma if volume_sma > 0 else 1.0
                    volume_status = "HIGH" if volume_ratio > 1.5 else "LOW" if volume_ratio < 0.7 else "NORMAL"
                    indicators.append(f"Volume: {current_volume:.0f} (SMA20: {volume_sma:.0f}, {volume_status})")

            # Bollinger Bands for support/resistance
            if "bb_upper" in technical_data and technical_data["bb_upper"]:
                bb_values = [
                    v for v in technical_data["bb_upper"].values() if v is not None
                ]
                if bb_values:
                    bb_upper = bb_values[-1]
                    bb_lower = technical_data.get("bb_lower", {}).get("values", [None])[-1] if "bb_lower" in technical_data else None
                    bb_middle = technical_data.get("bb_middle", {}).get("values", [None])[-1] if "bb_middle" in technical_data else None

                    if bb_lower:
                        indicators.append(f"BB: Lower={bb_lower:.4f}, Upper={bb_upper:.4f}")

            # Support/Resistance Levels (simplified)
            if "close" in technical_data:
                close_values = [v for v in technical_data["close"].values() if v is not None]
                if len(close_values) >= 20:
                    recent_closes = close_values[-20:]
                    support_level = min(recent_closes)
                    resistance_level = max(recent_closes)
                    indicators.append(f"Support: {support_level:.6f}, Resistance: {resistance_level:.6f}")

        except Exception as e:
            pass

        return (
            "\n".join(f"- {ind}" for ind in indicators)
            if indicators
            else "No technical data available"
        )

    def _calculate_optimal_entry(self, current_price: float, technical_data: Dict[str, Any]) -> float:
        """Calculate optimal entry point for dip buying based on technical analysis."""
        try:
            # Default: 4% below current price for better fills
            optimal_entry = current_price * 0.96

            # Try to find better entry based on support levels
            if "close" in technical_data:
                close_values = [v for v in technical_data["close"].values() if v is not None]
                if len(close_values) >= 10:
                    recent_closes = close_values[-10:]
                    # Find recent low as potential support
                    recent_low = min(recent_closes)
                    # Find current trend support (20-period low)
                    if len(close_values) >= 20:
                        support_level = min(close_values[-20:])
                        # Use support level if it's reasonably close to current price
                        if support_level > current_price * 0.85:  # Within 15% of current
                            optimal_entry = support_level * 1.02  # 2% above support for entry

            # Check Bollinger Bands for entry optimization
            if "bb_lower" in technical_data:
                bb_lower_values = [v for v in technical_data["bb_lower"].values() if v is not None]
                if bb_lower_values:
                    bb_lower = bb_lower_values[-1]
                    # If price is near lower BB, use that as entry
                    if bb_lower > current_price * 0.90:
                        optimal_entry = bb_lower * 1.01

            # Ensure entry is never above current price
            optimal_entry = min(optimal_entry, current_price * 0.98)

            return optimal_entry

        except Exception as e:
            return current_price * 0.96  # Fallback to 4% below current

    def _determine_market_regime(
        self, market_data: Dict[str, Any], indicators: str
    ) -> str:
        """Determine current market regime based on data."""
        try:
            price_change = market_data.get("price_change_24h", 0)
            volume = market_data.get("volume_24h", 0)
            liquidity = market_data.get("liquidity", 0)

            # Simple regime detection
            if price_change > 10 and volume > liquidity * 0.1:
                return "strong_bullish"
            elif price_change > 5:
                return "bullish_trend"
            elif price_change < -10:
                return "strong_bearish"
            elif price_change < -5:
                return "bearish_trend"
            else:
                return "sideways_consolidation"

        except Exception as e:
            return "unknown"



    def _parse_ai_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse AI response with robust JSON extraction"""
        if not response or not response.strip():
            return None

        # Clean the response
        response = response.strip()

        # Try direct JSON parsing first
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code blocks
        import re

        # Look for JSON in ```json ... ``` blocks
        json_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        match = re.search(json_block_pattern, response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Look for JSON between curly braces (find the outermost JSON object)
        json_pattern = r'\{.*\}'
        matches = re.findall(json_pattern, response, re.DOTALL)
        if matches:
            # Try the longest match first (most likely to be complete)
            for match in sorted(matches, key=len, reverse=True):
                try:
                    return json.loads(match)
                except json.JSONDecodeError:
                    continue

        # Try to find JSON after common prefixes
        prefixes_to_remove = [
            r'^Here is the analysis:\s*',
            r'^Analysis result:\s*',
            r'^JSON response:\s*',
            r'^Response:\s*',
            r'^Result:\s*',
            r'.*?(\{.*)',
        ]

        for prefix_pattern in prefixes_to_remove:
            match = re.search(prefix_pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                json_candidate = match.group(1) if match.groups() else match.group(0)
                try:
                    return json.loads(json_candidate)
                except json.JSONDecodeError:
                    continue

        # Last resort: try to extract key-value pairs manually
        try:
            return self._extract_json_from_text(response)
        except Exception:
            pass

        return None

    def _extract_json_from_text(self, text: str) -> Dict[str, Any]:
        """Extract JSON-like structure from plain text"""
        result = {}

        # Extract timeframe
        tf_match = re.search(r'(?:timeframe|primary_timeframe)[\'"\s:]*(\w+)', text, re.IGNORECASE)
        if tf_match:
            result['primary_timeframe'] = tf_match.group(1)

        # Extract strategy
        strategy_match = re.search(r'(?:strategy|strategy_type)[\'"\s:]*([a-zA-Z_]+)', text, re.IGNORECASE)
        if strategy_match:
            result['strategy_type'] = strategy_match.group(1)

        # Extract numeric values
        numeric_patterns = {
            'winrate': r'winrate[\'"\s:]*([0-9.]+)',
            'confidence': r'confidence[\'"\s:]*([0-9.]+)',
            'entry': r'entry[\'"\s:]*\$?([0-9.]+)',
            'target_1': r'target[_ ]?1[\'"\s:]*\$?([0-9.]+)',
            'target_2': r'target[_ ]?2[\'"\s:]*\$?([0-9.]+)',
            'stop_loss': r'stop[_ ]?loss[\'"\s:]*\$?([0-9.]+)',
        }

        for key, pattern in numeric_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    result[key] = float(match.group(1))
                except ValueError:
                    pass

        # Extract reasoning
        reasoning_match = re.search(r'(?:reasoning|timeframe_reasoning)[\'"\s:]*([^\n}]+)', text, re.IGNORECASE)
        if reasoning_match:
            result['timeframe_reasoning'] = reasoning_match.group(1).strip('\'"')

        return result if result else None

    async def _get_pool_creation_date_from_api(self, attributes: Dict[str, Any], pool_address: str) -> str:
        """
        Extract pool creation date from API response with fallback to blockchain.

        Args:
            attributes: API response attributes dictionary
            pool_address: Pool address for blockchain fallback

        Returns:
            ISO format datetime string or empty string if not found
        """
        # Try multiple possible field names for pool creation date
        possible_fields = [
            "pool_created_at", "created_at", "creation_time", "launch_date",
            "deployed_at", "created_timestamp", "pool_creation_date",
            "pool_deployed_at", "pool_launch_date", "deployed_timestamp"
        ]

        # First, try to get from API
        for field in possible_fields:
            if field in attributes and attributes[field]:
                creation_date = parse_timestamp(attributes[field])
                if creation_date:
                    return creation_date

        # Fallback to blockchain if API doesn't have the date
        try:
            blockchain_date = await solana_client.get_pool_creation_date(pool_address)
            if blockchain_date:
                return blockchain_date
        except Exception:
            pass  # Silently fail blockchain lookup

        return ""



    def _set_default_ai_fields(self, pool_data: Dict[str, Any]) -> None:
        """
        Set default values for AI analysis fields if not provided.

        Args:
            pool_data: Pool data dictionary to update
        """
        defaults = {
            "multi_timeframe": {
                "primary": pool_data.get("timeframe", "15m"),
                "secondary": "1h",
                "higher": "4h",
            },
            "strategy_type": "day_trading",
            "market_regime": "bullish_trend",
            "winrate": 0.72,
            "confidence": 0.85,
            "recommended_holding_period": "2-4 hours",
            "risk_level": "medium",
            "position_size_pct": 0.025,
            "timeframe_analysis": "",
        }

        for field, default_value in defaults.items():
            if not pool_data.get(field):
                pool_data[field] = default_value

    async def _update_analysis_with_new_timeframe(
        self, pool_address: str, ai_trade_result: Dict[str, Any],
        pool_data: Dict[str, Any], technical_result: Dict[str, Any],
        fundamental_result: Dict[str, Any]
    ) -> None:
        """
        Update analysis with AI-recommended timeframe.

        Args:
            pool_address: Pool address
            ai_trade_result: AI trading analysis results
            pool_data: Pool data dictionary
            technical_result: Technical analysis results
            fundamental_result: Fundamental analysis results
        """
        new_timeframe = ai_trade_result["timeframe"]

        new_ohlcv = await gecko_client.get_ohlcv(
            pool_address, new_timeframe, self.config.ohlcv_limit
        )

        if new_ohlcv and "data" in new_ohlcv:
            pool_data["ohlcv_data"] = new_ohlcv
            pool_data["timeframe"] = new_timeframe

            # Redo technical and ML analysis with new timeframe
            technical_result = await self._analyze_technicals(pool_data)
            ml_result = await self._analyze_ml(pool_data, technical_result, fundamental_result)


    def _calculate_market_caps_at_price_levels(
        self, pool_data: Dict[str, Any], risk_result: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Calculate market caps at entry, targets, and stop loss levels.

        Args:
            pool_data: Pool data dictionary
            risk_result: Risk analysis results

        Returns:
            Dictionary with market caps at different price levels
        """
        circulating_supply = pool_data.get("circulating_supply", 0.0)
        entry_price = risk_result.get("entry", 0.0)
        targets = risk_result.get("targets", [0.0, 0.0])
        stop_loss_price = risk_result.get("stop_loss", 0.0)

        if circulating_supply <= 0:
            return {
                "mc_at_entry": 0.0,
                "mc_at_targets": [0.0, 0.0],
                "mc_at_stop_loss": 0.0
            }

        return {
            "mc_at_entry": entry_price * circulating_supply,
            "mc_at_targets": [target * circulating_supply for target in targets],
            "mc_at_stop_loss": stop_loss_price * circulating_supply
        }

    async def analyze_pool(self, pool_address: str) -> AnalysisResult:
        """Phân tích một pool với tất cả modules"""
        # async with self.semaphore:  # Temporarily disable semaphore for debugging
        try:
            pool_data: Optional[Dict[str, Any]] = await self._fetch_pool_data(
                pool_address
            )
            if not pool_data:
                return {
                    "pool_address": pool_address,
                    "error": "Failed to fetch pool data",
                    "success": False,
                }

            technical_result: Dict[str, Any] = await self._analyze_technicals(
                pool_data
            )

            fundamental_result: Dict[str, Any] = await self._analyze_fundamentals(
                pool_data
            )

            ml_result: Dict[str, Any] = await self._analyze_ml(
                pool_data, technical_result, fundamental_result
            )

            market_data: Dict[str, Any] = {
                "market_cap": pool_data.get("market_cap", 0),
                "fdv": pool_data.get("fdv", 0),
                "liquidity": pool_data.get("liquidity", 0),
                "volume_24h": pool_data.get("volume_24h", 0),
                "price_change_24h": pool_data.get("price_change_24h", 0),
            }

            # Get AI trading recommendations
            ai_trade_result = await self._analyze_ai_trade(pool_data, market_data)
            pool_data.update(ai_trade_result or {})

            # Set default values for AI analysis fields
            self._set_default_ai_fields(pool_data)

            # Update timeframe if AI suggests different one
            initial_timeframe = pool_data.get("timeframe")
            if ai_trade_result.get("timeframe") and ai_trade_result["timeframe"] != initial_timeframe:
                await self._update_analysis_with_new_timeframe(
                    pool_address, ai_trade_result, pool_data,
                    technical_result, fundamental_result
                )

            # Perform risk analysis and calculate final score
            risk_result = await self._analyze_risk(pool_data)
            pool_data.update(risk_result or {})

            final_score = self._calculate_final_score(
                technical_result, fundamental_result, ml_result, ai_trade_result
            )

            # Calculate market cap at different price levels
            market_caps = self._calculate_market_caps_at_price_levels(pool_data, risk_result)

            # Create comprehensive analysis result
            result: AnalysisResult = {
                "pool_address": pool_address,
                "token_name": pool_data.get("token_name", "Unknown"),
                "current_price": pool_data.get("current_price", 0.0),
                "price_change_24h": pool_data.get("price_change_24h", 0.0),
                "volume_24h": pool_data.get("volume_24h", 0.0),
                "liquidity": pool_data.get("liquidity", 0.0),
                "market_cap": pool_data.get("market_cap", 0.0),
                "fdv": pool_data.get("fdv", 0.0),
                "circulating_supply": pool_data.get("circulating_supply", 0.0),
                "technical_dataframe": technical_result.get("technical_dataframe", {}),
                "signal_strength": technical_result.get("signal_strength", {}),
                "pump_dump_analysis": technical_result.get("pump_dump_analysis", {}),
                "fundamental_score": fundamental_result.get("fundamental_score", 0),
                "ml_prediction": ml_result.get("ml_prediction", {}),
                "entry": risk_result.get("entry", 0.0),
                "targets": risk_result.get("targets", [0.0, 0.0]),
                "stop_loss": risk_result.get("stop_loss", 0.0),
                "trade_validation": risk_result.get("trade_validation", {}),
                "position_info": risk_result.get("position_info", {}),
                "mc_at_entry": market_caps["mc_at_entry"],
                "mc_at_targets": market_caps["mc_at_targets"],
                "mc_at_stop_loss": market_caps["mc_at_stop_loss"],
                "final_score": final_score,
                "analysis_time": datetime.now().isoformat(),
                "success": True,
                "error": None,
                # Advanced AI features
                "timeframe": pool_data.get("timeframe", "15m"),
                "multi_timeframe": pool_data.get("multi_timeframe", {}),
                "strategy_type": pool_data.get("strategy_type", "day_trading"),
                "market_regime": pool_data.get("market_regime", "sideways_consolidation"),
                "winrate": pool_data.get("winrate", 0.0),
                "confidence": pool_data.get("confidence", 0.0),
                "position_size_pct": pool_data.get("position_size_pct", 0.025),
                "recommended_holding_period": pool_data.get("recommended_holding_period", "2-4 hours"),
                "risk_level": pool_data.get("risk_level", "medium"),
                "timeframe_analysis": pool_data.get("timeframe_analysis", ""),
                "timeframe_reasoning": pool_data.get("timeframe_reasoning", ""),
                "strategy_notes": pool_data.get("strategy_notes", ""),
                "ai_summary": pool_data.get("ai_summary", ""),
                "risk_adjustments": pool_data.get("risk_adjustments", {}),
                "pool_created_at": pool_data.get("pool_created_at", ""),
            }

            db_manager.save_analysis(result)
            return result

        except Exception as e:
            return {"pool_address": pool_address, "error": str(e), "success": False}


    async def _apply_pool_filters(self, pool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply comprehensive pool filtering based on quality criteria."""
        try:
            # Extract token address for on-chain analysis
            token_address = pool_data.get("token_0_address", "")
            if not token_address:
                return {
                    'filter_passed': False,
                    'filter_reasons': ['No token address available'],
                    'filter_score': 0.0
                }

            # Basic market filters
            market_cap = pool_data.get("market_cap", 0)
            volume_24h = pool_data.get("volume_24h", 0)
            liquidity = pool_data.get("liquidity", 0)
            price_change_24h = pool_data.get("price_change_24h", 0)

            filter_reasons = []
            filter_score = 100.0  # Start with perfect score

            # Market cap filter (> $50,000)
            if market_cap < 50000:
                filter_reasons.append(f'Market cap too low: ${market_cap:,.0f}')
                filter_score -= 30
            elif market_cap < 100000:
                filter_score -= 10  # Slight penalty for smaller caps

            # Volume filter (> $10,000 in 24h)
            if volume_24h < 10000:
                filter_reasons.append(f'Volume too low: ${volume_24h:,.0f}')
                filter_score -= 25
            elif volume_24h < 50000:
                filter_score -= 5  # Slight penalty for lower volume

            # Liquidity filter (> $10,000)
            if liquidity < 10000:
                filter_reasons.append(f'Liquidity too low: ${liquidity:,.0f}')
                filter_score -= 25
            elif liquidity < 50000:
                filter_score -= 5  # Slight penalty for lower liquidity

            # Price stability filter (avoid extreme volatility)
            if abs(price_change_24h) > 200:  # >200% change in 24h
                filter_reasons.append(f'Extreme volatility: {price_change_24h:.1f}%')
                filter_score -= 20
            elif abs(price_change_24h) > 100:  # >100% change in 24h
                filter_score -= 10  # Moderate penalty

            # Get comprehensive on-chain analysis
            try:
                comprehensive_analysis = await dexscreener_client.get_comprehensive_token_analysis(token_address)
                pool_data['comprehensive_analysis'] = comprehensive_analysis

                # Holder concentration filter (<35% for top 10 holders)
                holder_analysis = comprehensive_analysis.get('holder_analysis', {})
                if holder_analysis.get('holder_analysis_complete', False):
                    top_holder_concentration = holder_analysis.get('top_holder_concentration', 0)
                    if top_holder_concentration > 35:
                        filter_reasons.append(f'High holder concentration: {top_holder_concentration:.1f}%')
                        filter_score -= 40
                    elif top_holder_concentration > 25:
                        filter_score -= 15  # Moderate penalty
                    elif top_holder_concentration > 15:
                        filter_score -= 5   # Slight penalty

                    # Rug pull risk assessment
                    rug_pull_risk = holder_analysis.get('rug_pull_risk', 'unknown')
                    if rug_pull_risk == 'high':
                        filter_reasons.append('High rug pull risk')
                        filter_score -= 50
                    elif rug_pull_risk == 'medium':
                        filter_score -= 25

                # Liquidity analysis
                liquidity_analysis = comprehensive_analysis.get('liquidity_analysis', {})
                if liquidity_analysis.get('liquidity_analysis_complete', False):
                    total_liquidity = liquidity_analysis.get('total_liquidity_usd', 0)
                    pool_count = liquidity_analysis.get('pool_count', 0)

                    # Pool diversity check
                    if pool_count < 2:
                        filter_reasons.append('Limited pool diversity')
                        filter_score -= 15

                    # Enhanced liquidity scoring
                    if total_liquidity > 100000:
                        filter_score += 10  # Bonus for high liquidity
                    elif total_liquidity > 50000:
                        filter_score += 5   # Small bonus

                # Overall assessment
                overall_assessment = comprehensive_analysis.get('overall_assessment', {})
                risk_level = overall_assessment.get('risk_level', 'unknown')
                if risk_level == 'high':
                    filter_reasons.append('High overall risk level')
                    filter_score -= 30
                elif risk_level == 'medium':
                    filter_score -= 15

            except Exception as e:
                logger.warning(f"Error in comprehensive analysis for {token_address}: {e}")
                filter_reasons.append('On-chain analysis failed')
                filter_score -= 10

            # Pool age consideration (newer pools are riskier)
            pool_created_at = pool_data.get("pool_created_at", "")
            if pool_created_at:
                try:
                    from datetime import datetime, timezone
                    created_dt = datetime.fromisoformat(pool_created_at.replace('Z', '+00:00'))
                    age_hours = (datetime.now(timezone.utc) - created_dt).total_seconds() / 3600

                    if age_hours < 24:  # Less than 1 day old
                        filter_reasons.append('Very new pool (<24h)')
                        filter_score -= 20
                    elif age_hours < 72:  # Less than 3 days old
                        filter_score -= 10  # Moderate penalty
                    elif age_hours < 168:  # Less than 1 week old
                        filter_score -= 5   # Slight penalty

                    pool_data['pool_age_hours'] = age_hours
                except Exception as e:
                    pass

            # Final filter decision
            filter_passed = len(filter_reasons) == 0 or filter_score >= 40  # Pass if no major issues or score still decent

            return {
                'filter_passed': filter_passed,
                'filter_reasons': filter_reasons,
                'filter_score': max(0, filter_score),  # Ensure non-negative
                'market_cap_score': 30 if market_cap >= 50000 else max(0, market_cap / 50000 * 30),
                'volume_score': 25 if volume_24h >= 10000 else max(0, volume_24h / 10000 * 25),
                'liquidity_score': 25 if liquidity >= 10000 else max(0, liquidity / 10000 * 25),
                'holder_score': 20 if 'top_holder_concentration' not in locals() or top_holder_concentration <= 35 else max(0, (35 - top_holder_concentration) / 35 * 20)
            }

        except Exception as e:
            return {
                'filter_passed': False,
                'filter_reasons': [f'Filter error: {str(e)}'],
                'filter_score': 0.0
            }

    async def _fetch_ohlcv_multi_source(self, token_symbol: str, days_back: int = 30) -> Optional[Dict[str, Any]]:
        """Fetch OHLCV data from multiple free sources for better reliability."""
        try:
            # Try multi-source fetcher first
            multi_source_data = await multi_source_fetcher.get_historical_prices_multi_source(
                token_symbol, days_back
            )

            if multi_source_data.get('success', False):
                combined_data = multi_source_data.get('combined_data', {})
                if combined_data and 'ohlcv_list' in combined_data:
                    return {
                        "data": {
                            "attributes": {
                                "ohlcv_list": combined_data['ohlcv_list']
                            }
                        },
                        "multi_source_info": {
                            "sources_used": multi_source_data.get('sources_used', []),
                            "total_sources": multi_source_data.get('total_sources', 0),
                            "validation_method": combined_data.get('validation_method', 'unknown')
                        }
                    }

            return None

        except Exception as e:
            return None

    async def _fetch_pool_data(self, pool_address: str) -> Optional[Dict[str, Any]]:
        """Fetch all required data for a pool with enhanced filtering"""
        try:
            # Try DexScreener first for more reliable data
            token_data = await dexscreener_client.get_token_data(pool_address)
            pairs = token_data.get('pairs', []) if token_data else []
            pairs = pairs if pairs is not None else []

            if token_data and "pairs" in token_data and token_data["pairs"]:
                pair = token_data["pairs"][0]  # Use first pair
                # Convert DexScreener pair format to expected structure
                attributes = {
                    "name": pair.get("baseToken", {}).get("name", "Unknown"),
                    "base_token_price_usd": pair.get("priceUsd", "0"),
                    "fdv_usd": str(pair.get("fdv", 0)),
                    "reserve_in_usd": str(pair.get("liquidity", {}).get("usd", 0)),
                    "volume_usd": {"h24": pair.get("volume", {}).get("h24", 0)},
                    "price_change_percentage": {"h24": pair.get("priceChange", {}).get("h24", 0)},
                    "pool_created_at": pair.get("pairCreatedAt", ""),
                }

                # Add relationships for token addresses
                relationships = {
                    "base_token": {"data": {"id": pair.get("baseToken", {}).get("address", "")}},
                    "quote_token": {"data": {"id": pair.get("quoteToken", {}).get("address", "")}},
                }
                pool_info_data = {"data": {"attributes": attributes, "relationships": relationships}}
                # Using DexScreener data
            else:
                # Fallback to GeckoTerminal
                if (
                    not hasattr(gecko_client, "_session")
                    or gecko_client._session is None
                    or gecko_client._session.closed
                ):
                    await gecko_client.init_session()

                pool_info_data: Dict[str, Any] = await gecko_client.get_pool_info(
                    pool_address
                )
                if not pool_info_data or "data" not in pool_info_data:
                    print(f"Invalid pool info response for {pool_address}")
                    return None

            data: Dict[str, Any] = pool_info_data.get("data", {})
            attributes: Dict[str, Any] = data.get("attributes", {})
            relationships: Dict[str, Any] = data.get("relationships", {})

            base_token: Dict[str, Any] = relationships.get("base_token", {}).get(
                "data", {}
            )
            quote_token: Dict[str, Any] = relationships.get("quote_token", {}).get(
                "data", {}
            )

            token_0_address = (
                base_token.get("id", "").replace("solana_", "")
                if base_token
                else ""
            )

            raw_base_price: Optional[str] = attributes.get("base_token_price_usd")
            raw_fdv: Optional[str] = attributes.get("fdv_usd", "0")
            raw_liquidity: Optional[str] = attributes.get("reserve_in_usd", "0")
            volume_data: Dict[str, Any] = attributes.get("volume_usd", {})
            price_change_data: Dict[str, Any] = attributes.get(
                "price_change_percentage", {}
            )

            try:
                base_token_price: float = (
                    float(raw_base_price) if raw_base_price is not None else 0.0
                )
            except (ValueError, TypeError):
                base_token_price = 0.0

            try:
                fdv: float = float(raw_fdv) if raw_fdv is not None else 0.0
            except (ValueError, TypeError):
                fdv = 0.0

            try:
                liquidity: float = (
                    float(raw_liquidity) if raw_liquidity is not None else 0.0
                )
            except (ValueError, TypeError):
                liquidity = 0.0

            circulating_supply: float = (
                fdv / base_token_price if base_token_price > 0 else 0.0
            )
            market_cap: float = (
                base_token_price * circulating_supply if base_token_price > 0 else 0.0
            )

            pool_data: Dict[str, Any] = {
                "pool_address": pool_address,
                "token_0_address": token_0_address,
                "token_1_address": (
                    quote_token.get("id", "").replace("solana_", "")
                    if quote_token
                    else ""
                ),
                "token_name": attributes.get("name", "Unknown"),
                "current_price": base_token_price,
                "price_change_24h": (
                    float(price_change_data.get("h24", 0)) if price_change_data else 0.0
                ),
                "volume_24h": float(volume_data.get("h24", 0)) if volume_data else 0.0,
                "liquidity": liquidity,
                "market_cap": market_cap,
                "fdv": fdv,
                "circulating_supply": circulating_supply,
                "pool_created_at": attributes.get("pool_created_at", ""),
                "pool_info_raw": pool_info_data,
            }

            # Get pool creation date from API (prioritize over OHLCV data)
            pool_data["pool_created_at"] = await self._get_pool_creation_date_from_api(attributes, pool_address)

            # Apply comprehensive pool filtering
            filter_result = await self._apply_pool_filters(pool_data)
            pool_data['filter_result'] = filter_result

            if not filter_result['filter_passed']:
                return None

            # Try multi-source data first, fallback to GeckoTerminal
            token_symbol = pool_data.get("token_name", "UNKNOWN")
            if "$" in token_symbol:
                token_symbol = token_symbol.split("$")[1].split()[0]

            # Lấy timeframe do AI gợi ý, fallback về config mặc định
            # Nếu config là "auto", dùng 15m làm fallback cho initial fetch
            default_timeframe = "15m" if self.config.timeframe == "auto" else self.config.timeframe
            timeframe: str = pool_data.get("timeframe", default_timeframe)
            ohlcv_limit: int = self.config.ohlcv_limit

            # Try multi-source fetcher for better data quality
            ohlcv_data = await self._fetch_ohlcv_multi_source(token_symbol, days_back=30)

            if not ohlcv_data:
                # Fallback to GeckoTerminal
                ohlcv_data = await gecko_client.get_ohlcv(
                    pool_address, timeframe, ohlcv_limit
                )
                print(f"📊 Using GeckoTerminal data for {pool_address}")

            if ohlcv_data and "data" in ohlcv_data:
                pool_data["ohlcv_data"] = ohlcv_data
            else:
                pool_data["ohlcv_data"] = {"data": {"attributes": {"ohlcv_list": []}}}

            pool_data["timeframe"] = timeframe

            # Use OHLCV timestamp as final fallback if no API/blockchain date found
            if not pool_data.get("pool_created_at"):
                pool_data["pool_created_at"] = get_creation_date_from_ohlcv(ohlcv_data)

            return pool_data

        except Exception as e:
            return None

    async def _analyze_technicals(self, pool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform technical analysis"""
        try:
            ohlcv_list: List[List[Any]] = pool_data["ohlcv_data"]["data"]["attributes"][
                "ohlcv_list"
            ]

            if not ohlcv_list:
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
            return {"is_pump": False, "is_dump": False, "confidence": 0.0}

    async def _analyze_fundamentals(self, pool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform fundamental analysis"""
        try:
            fundamental_result: Dict[str, Any] = (
                await fundamental_analyzer.analyze_fundamentals(pool_data)
            )
            return fundamental_result

        except Exception as e:
            return {
                "fundamental_score": 0,
                "fundamental_error": str(e),
                "success": False,
            }

    async def _analyze_sentiment(self, pool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze social media sentiment for the token."""
        try:
            token_name = pool_data.get("token_name", "Unknown")
            token_address = pool_data.get("token_0_address", "")

            # Extract token symbol from name
            token_symbol = "UNKNOWN"
            if "$" in token_name:
                token_symbol = token_name.split("$")[1].split()[0]
            elif token_address:
                # Use token address as fallback for symbol extraction
                token_symbol = token_address[:8].upper()

            # Get sentiment analysis
            sentiment_data = await twitter_client.analyze_token_sentiment(token_symbol, token_name)

            if sentiment_data.get('sentiment_analysis_complete', False):
                return sentiment_data
            else:
                return {
                    'sentiment_analysis_complete': False,
                    'error': sentiment_data.get('error', 'Analysis failed'),
                    'token_symbol': token_symbol,
                    'sentiment_score': 0.0,
                    'confidence': 0.0
                }

        except Exception as e:
            print(f"❌ Error in sentiment analysis: {e}")
            return {
                'sentiment_analysis_complete': False,
                'error': str(e),
                'token_symbol': pool_data.get("token_name", "Unknown"),
                'sentiment_score': 0.0,
                'confidence': 0.0
            }

    async def _analyze_ml(
        self,
        pool_data: Dict[str, Any],
        technical_result: Dict[str, Any],
        fundamental_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Perform enhanced ML analysis with sentiment integration"""
        try:
            # Get sentiment analysis
            sentiment_result = await self._analyze_sentiment(pool_data)

            # Combine all data for ML analysis
            ml_input_data: Dict[str, Any] = {
                **pool_data,
                **technical_result,
                **fundamental_result,
                **sentiment_result,
            }

            # Try enhanced model first, fallback to original
            enhanced_prediction = enhanced_trainer.predict_with_enhanced_model(ml_input_data)

            if enhanced_prediction.get("model_type") == "enhanced_rf":
                return {
                    "ml_prediction": enhanced_prediction,
                    "sentiment_data": sentiment_result,
                    "ml_analysis_complete": True
                }
            else:
                # Fallback to original model
                original_prediction = ml_predictor.predict_pump_probability(ml_input_data)
                return {
                    "ml_prediction": original_prediction,
                    "sentiment_data": sentiment_result,
                    "ml_analysis_complete": True
                }

        except Exception as e:
            return {
                "ml_analysis_complete": False,
                "ml_error": str(e),
                "sentiment_data": {"sentiment_score": 0.0, "confidence": 0.0},
                "ml_prediction": {
                    "pump_probability": 0.5,
                    "is_pump": False,
                    "confidence": 0.0,
                    "model_type": "error",
                },
            }

    async def _analyze_risk(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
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
            return {}

    def _calculate_final_score(
        self,
        technical_result: Dict[str, Any],
        fundamental_result: Dict[str, Any],
        ml_result: Dict[str, Any],
        ai_trade_result: Dict[str, Any],
    ) -> float:
        """Calculate final composite score (0-10)"""
        try:
            technical_score: float = (
                technical_result.get("signal_strength", {}).get("strength", 0) * 2
            )
            fundamental_score: float = fundamental_result.get("fundamental_score", 0)
            ai_prediction: Dict[str, Any] = ml_result.get("ml_prediction", {})
            ai_confidence: float = ai_prediction.get("confidence", 0) * 10
            ai_pump_prob: float = ai_prediction.get("pump_probability", 0) * 10

            ai_summary: str = ai_trade_result.get("ai_summary", "")
            risk_factor: float = 1.0
            match = re.search(r"Risk/Reward[:\s]+([0-9\.]+)", ai_summary)
            if match:
                rr: float = float(match.group(1))
                if rr < 1.5:
                    risk_factor = 0.8
                elif rr >= 2.0:
                    risk_factor = 1.1

            weights: Dict[str, float] = {
                "technical": 0.35,
                "fundamental": 0.25,
                "ai_confidence": 0.2,
                "ai_pump_prob": 0.2,
            }
            final_score: float = (
                technical_score * weights["technical"]
                + fundamental_score * weights["fundamental"]
                + ai_confidence * weights["ai_confidence"]
                + ai_pump_prob * weights["ai_pump_prob"]
            ) * risk_factor

            return round(max(0, min(10, final_score)), 1)

        except Exception as e:
            return 0.0

    async def run_analysis(self) -> None:
        """Run analysis on all configured pools."""
        pool_addresses: List[str] = self.config.pool_addresses
        start_time = time.time()

        print(
            f"[INFO] Starting concurrent analysis for {len(pool_addresses)} pools (max_concurrent: {self.config.max_concurrent})"
        )

        tasks: List[asyncio.Task] = [self.analyze_pool(addr) for addr in pool_addresses]
        results: List[Any] = await asyncio.gather(*tasks, return_exceptions=True)

        analysis_time = time.time() - start_time

        successful: List[AnalysisResult] = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Task error: {result}")
                continue
            if result.get("success", False):
                successful.append(result)
                self.results.append(result)
                self._log_analysis_result(result)

        unique_successful = {r.get("pool_address"): r for r in successful}.values()
        if unique_successful:
            best = max(unique_successful, key=lambda x: x.get("final_score", 0))
            worst = min(unique_successful, key=lambda x: x.get("final_score", 0))
            print(
                f"{Fore.GREEN}🏆 BEST: {best.get('pool_address', 'N/A')} (Score: {best.get('final_score', 0)}){Style.RESET_ALL}"
            )
            print(
                f"{Fore.RED}📉 WORST: {worst.get('pool_address', 'N/A')} (Score: {worst.get('final_score', 0)}){Style.RESET_ALL}"
            )

            top_3 = sorted(
                unique_successful, key=lambda x: x.get("final_score", 0), reverse=True
            )[:3]
            print(f"\n{Fore.CYAN}{'═'*90}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}🏆 TOP 3 OPPORTUNITIES{Style.RESET_ALL}")
            print(f"{Fore.CYAN}{'═'*90}{Style.RESET_ALL}")
            for i, r in enumerate(top_3, 1):
                pool_addr = r.get("pool_address", "N/A")
                score = r.get("final_score", 0)
                timeframe = r.get("timeframe", "N/A")
                winrate = r.get("winrate", 0)
                confidence = r.get("confidence", 0)
                strategy = r.get("strategy_type", "")
                pos_size = r.get("position_size_pct", 0)

                # Color coding for score
                if score >= 8:
                    score_color = Fore.GREEN
                    medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
                elif score >= 6:
                    score_color = Fore.BLUE
                    medal = f"{i}️⃣"
                elif score >= 4:
                    score_color = Fore.YELLOW
                    medal = f"{i}️⃣"
                else:
                    score_color = Fore.RED
                    medal = f"{i}️⃣"

                timeframe_info = (
                    f" {Fore.WHITE}|{Fore.CYAN} TF: {timeframe}{Style.RESET_ALL}"
                    if timeframe != "N/A"
                    else ""
                )
                ai_info = (
                    f" {Fore.WHITE}|{Fore.GREEN} Win: {winrate*100:.0f}%{Style.RESET_ALL}"
                    if winrate > 0
                    else ""
                )
                conf_info = (
                    f" {Fore.WHITE}|{Fore.BLUE} Conf: {confidence*100:.0f}%{Style.RESET_ALL}"
                    if confidence > 0
                    else ""
                )
                strategy_info = (
                    f" {Fore.WHITE}|{Fore.MAGENTA} {strategy.replace('_', ' ').title()}{Style.RESET_ALL}"
                    if strategy
                    else ""
                )
                pos_info = (
                    f" {Fore.WHITE}|{Fore.YELLOW} Pos: {pos_size*100:.1f}%{Style.RESET_ALL}"
                    if pos_size > 0
                    else ""
                )

                print(
                    f"{Fore.WHITE}  {medal} {Fore.MAGENTA}{pool_addr[:20]}{Fore.WHITE} - Score: {score_color}{score}{timeframe_info}{strategy_info}{ai_info}{conf_info}{pos_info}{Style.RESET_ALL}"
                )
            print(f"{Fore.CYAN}{'═'*90}{Style.RESET_ALL}")

        print(
            f"[INFO] Analysis completed in {analysis_time:.2f}s for {len(successful)}/{len(pool_addresses)} pools"
        )

    def _log_analysis_result(self, result: AnalysisResult):
        """Print analysis summary with AI trade info in a beautifully formatted way"""
        if not result.get("success", False):
            print(
                f"{Fore.RED}ANALYSIS FAILED: {result.get('error', 'Unknown error')}{Style.RESET_ALL}"
            )
            return

        pool: str = result["pool_address"]
        token_name: str = result.get("token_name", "Unknown")
        price: float = result.get("current_price", 0)
        market_cap: float = result.get("market_cap", 0)
        score: float = result.get("final_score", 0)

        formatted_mc: str = format_crypto_value(market_cap)
        formatted_price: str = format_crypto_value(price, is_price=True)

        # Color coding cho score
        if score >= 8:
            score_color = Fore.GREEN
            score_emoji = "[EXCELLENT]"
        elif score >= 6:
            score_color = Fore.BLUE
            score_emoji = "[GOOD]"
        elif score >= 4:
            score_color = Fore.YELLOW
            score_emoji = "[FAIR]"
        else:
            score_color = Fore.RED
            score_emoji = "[POOR]"

        print(f"{Fore.CYAN}{'='*90}{Style.RESET_ALL}")
        print(f"{Fore.WHITE}🏦 Pool: {Fore.MAGENTA}{pool}{Style.RESET_ALL}")
        print(f"{Fore.WHITE}💎 Cặp giao dịch: {Fore.CYAN}{token_name}{Style.RESET_ALL}")
        print(
            f"{Fore.WHITE}💰 Giá hiện tại: {Fore.GREEN}{formatted_price}{Fore.WHITE} (Vốn hóa: {Fore.YELLOW}{formatted_mc}{Fore.WHITE}){Style.RESET_ALL}"
        )

        # Display pool age
        pool_age = calculate_pool_age(result.get("pool_created_at", ""))
        print(f"{Fore.WHITE}⏳ Age Pool: {Fore.CYAN}{pool_age}{Style.RESET_ALL}")

        volume_24h: float = result.get("volume_24h", 0.0)
        formatted_vol: str = format_crypto_value(volume_24h)
        print(f"{Fore.WHITE}📦 Khối lượng 24h: {Fore.CYAN}{formatted_vol}{Style.RESET_ALL}")
        print(
            f"{Fore.WHITE}📊 Điểm cuối cùng: {score_color}{score}/10 {score_emoji}{Style.RESET_ALL}"
        )

        # Đa khung thời gian
        if "multi_timeframe" in result:
            mtf = result["multi_timeframe"]
            if isinstance(mtf, dict) and "primary" in mtf:
                print(
                    f"{Fore.WHITE}⏰ Đa khung thời gian: {Fore.BLUE}Chính {mtf.get('primary','N/A')}{Fore.WHITE} | {Fore.BLUE}Phụ {mtf.get('secondary','N/A')}{Fore.WHITE} | {Fore.BLUE}Cao hơn {mtf.get('higher','N/A')}{Style.RESET_ALL}"
                )

        # Chiến lược
        if "strategy_type" in result and result["strategy_type"]:
            strategy = result["strategy_type"].replace("_", " ").title()
            print(f"{Fore.WHITE}🎯 Chiến lược: {Fore.MAGENTA}{strategy}{Style.RESET_ALL}")

        # Chế độ thị trường
        if "market_regime" in result and result["market_regime"]:
            regime = result["market_regime"].replace("_", " ").title()
            regime_color = (
                Fore.GREEN
                if "bull" in regime.lower()
                else Fore.RED if "bear" in regime.lower() else Fore.YELLOW
            )
            print(
                f"{Fore.WHITE}🌊 Chế độ thị trường: {regime_color}{regime}{Style.RESET_ALL}"
            )

        # Analysis
        analysis = result.get("timeframe_analysis", "")
        if not analysis and "multi_timeframe" in result:
            mtf = result["multi_timeframe"]
            analysis = f"{mtf.get('primary','15m')} primary for entries, {mtf.get('secondary','1h')} for confirmation, {mtf.get('higher','4h')} for trend context"

        # Lý do chọn Timeframe
        timeframe_reasoning = result.get("timeframe_reasoning", "")
        if timeframe_reasoning:
            print(f"{Fore.WHITE}🧠 Lý do chọn Timeframe: {Fore.BLUE}{timeframe_reasoning}{Style.RESET_ALL}")

        if analysis:
            print(f"{Fore.WHITE}🔍 Analysis: {Fore.CYAN}{analysis}{Style.RESET_ALL}")

        # Tỷ lệ thắng & Độ tin cậy AI
        if "winrate" in result:
            winrate_color = (
                Fore.GREEN
                if result["winrate"] >= 0.7
                else Fore.YELLOW if result["winrate"] >= 0.6 else Fore.RED
            )
            print(
                f"{Fore.WHITE}🎲 Tỷ lệ thắng AI: {winrate_color}{result['winrate']*100:.1f}%{Style.RESET_ALL}"
            )
        if "confidence" in result:
            conf_color = (
                Fore.GREEN
                if result["confidence"] >= 0.8
                else Fore.YELLOW if result["confidence"] >= 0.7 else Fore.RED
            )
            print(
                f"{Fore.WHITE}🤖 Độ tin cậy AI: {conf_color}{result['confidence']*100:.1f}%{Style.RESET_ALL}"
            )

        # Kích thước vị thế
        if (
            "position_info" in result
            and "final_position_pct" in result["position_info"]
        ):
            pos_info = result["position_info"]
            print(
                f"{Fore.WHITE}💼 Kích thước vị thế: {Fore.GREEN}{pos_info['final_position_pct']*100:.1f}%{Fore.WHITE} (${Fore.YELLOW}{pos_info.get('max_position_value',0):.2f}{Fore.WHITE}) | Rủi ro: ${Fore.RED}{pos_info.get('risk_amount',0):.2f}{Style.RESET_ALL}"
            )

        # Kỳ hạn nắm giữ & Mức độ rủi ro
        if "recommended_holding_period" in result:
            print(
                f"{Fore.WHITE}⏳ Kỳ hạn nắm giữ: {Fore.BLUE}{result['recommended_holding_period']}{Style.RESET_ALL}"
            )
        if "risk_level" in result:
            risk_color = (
                Fore.GREEN
                if result["risk_level"].lower() == "low"
                else (
                    Fore.YELLOW
                    if result["risk_level"].lower() == "medium"
                    else Fore.RED
                )
            )
            print(
                f"{Fore.WHITE}[INFO] Muc do rui ro: {risk_color}{result['risk_level'].title()}{Style.RESET_ALL}"
            )

        # Giữ tối đa & Dừng trượt
        if "risk_adjustments" in result:
            adj = result["risk_adjustments"]
            if "max_holding_time" in adj:
                print(
                    f"{Fore.WHITE}🕐 Giữ tối đa: {Fore.BLUE}{adj['max_holding_time']}{Style.RESET_ALL}"
                )
            if "trailing_stop" in adj:
                print(
                    f"{Fore.WHITE}🎣 Dừng trượt: {Fore.YELLOW}{adj['trailing_stop']*100:.1f}%{Style.RESET_ALL}"
                )

        # --- ✅ TÍNH MC TẠI ENTRY/TP/SL ---
        entry_val = result.get("entry", 0.0)
        targs = result.get("targets", [0.0, 0.0])
        stop_val = result.get("stop_loss", 0.0)
        mc_entry = result.get("mc_at_entry", 0.0)
        mc_targets = result.get("mc_at_targets", [0.0, 0.0])
        mc_stop = result.get("mc_at_stop_loss", 0.0)

        # Điểm vào
        entry_note = " (thêm buffer để tránh slippage)" if abs(entry_val - result.get("current_price", 0)) > 0.000001 else ""
        print(
            f"{Fore.WHITE}🎯 Điểm vào AI: {Fore.GREEN}{format_crypto_value(entry_val, True)}{Fore.WHITE} (Vốn hóa: {Fore.YELLOW}{format_crypto_value(mc_entry)}{Fore.WHITE}){entry_note}{Style.RESET_ALL}"
        )
        # Mục tiêu
        if len(targs) >= 2:
            print(
                f"{Fore.WHITE}🎯 Mục tiêu: {Fore.GREEN}{format_crypto_value(targs[0], True)}{Fore.WHITE} (Vốn hóa: {Fore.YELLOW}{format_crypto_value(mc_targets[0])}{Fore.WHITE})"
                f" | {Fore.GREEN}{format_crypto_value(targs[1], True)}{Fore.WHITE} (Vốn hóa: {Fore.YELLOW}{format_crypto_value(mc_targets[1])}{Fore.WHITE}){Style.RESET_ALL}"
            )
        # Cắt lỗ
        print(
            f"{Fore.WHITE}🛑 Cắt lỗ: {Fore.RED}{format_crypto_value(stop_val, True)}{Fore.WHITE} (Vốn hóa: {Fore.YELLOW}{format_crypto_value(mc_stop)}{Fore.WHITE}){Style.RESET_ALL}"
        )

        # Khuyến nghị
        if score >= 8:
            rec, rec_color, rec_emoji = "MUA MANH", Fore.GREEN, "[BUY STRONG]"
        elif score >= 6:
            rec, rec_color, rec_emoji = "MUA", Fore.BLUE, "[BUY]"
        elif score >= 4:
            rec, rec_color, rec_emoji = "TRUNG LAP", Fore.YELLOW, "[NEUTRAL]"
        else:
            rec, rec_color, rec_emoji = "TRA NH", Fore.RED, "[AVOID]"
        print(
            f"{Fore.WHITE}[TIP] KHUYEN NGHI: {rec_color}{rec} {rec_emoji}{Style.RESET_ALL}"
        )
        print(f"{Fore.CYAN}{'='*90}{Style.RESET_ALL}\n")


async def main() -> None:
    # Check for performance test mode
    test_mode = "--test" in sys.argv
    single_pool_test = "--single" in sys.argv

    logger = setup_logging()
    print("[INFO] Khoi dong Crypto Analyzer Pro")

    os.makedirs("models", exist_ok=True)

    # Kiểm tra và train model nếu cần
    model_file: str = "app/models/pump_dump_model.pkl"
    scaler_file: str = "app/models/scaler.pkl"
    if not (os.path.exists(model_file) and os.path.exists(scaler_file)):
        print("⚠️ Model hoặc Scaler chưa có → tiến hành train tự động...")
        try:
            from app.analysis.train_model import train

            print("🧠 Đang train mô hình ML...")
            train()
            print("[SUCCESS] Training hoan thanh. Model & Scaler da luu trong /models/")
        except ImportError as e:
            print(f"❌ Cannot import train function: {e} → Skip train.")
        except Exception as e:
            print(f"❌ Error during training: {e} → Skip train.")

    start_monitoring_server(port=8000)
    print("[INFO] May chu giam sat da khoi dong tren port 8000")

    analyzer: CryptoAnalyzerPro = CryptoAnalyzerPro()

    # Khởi tạo global session
    await gecko_client.init_session()
    print("[INFO] Phien lam viec GeckoTerminal toan cuc da khoi tao")

    try:
        if test_mode or single_pool_test:
            # Performance test mode
            print(f"\n{'='*60}")
            print("TEST MODE - Performance Testing")
            print(f"{'='*60}")

            if single_pool_test:
                # Test with just first pool
                test_pools = analyzer.config.pool_addresses[:1]
                print(f"Testing single pool: {test_pools[0] if test_pools else 'None'}")
            else:
                # Test all pools
                test_pools = analyzer.config.pool_addresses
                print(f"Testing all {len(test_pools)} pools")

            print(f"Max concurrent: {analyzer.config.max_concurrent}")
            print(f"OHLCV limit: {analyzer.config.ohlcv_limit}")
            print(f"{'='*60}\n")

            test_start = time.time()
            tasks = [analyzer.analyze_pool(addr) for addr in test_pools]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            test_time = time.time() - test_start

            successful = [
                r
                for r in results
                if not isinstance(r, Exception) and r.get("success", False)
            ]
            failed = len(results) - len(successful)

            print(f"\n{'='*60}")
            print("PERFORMANCE RESULTS")
            print(f"{'='*60}")
            print(f"Total time: {test_time:.2f} seconds")
            print(f"Pools processed: {len(successful)}/{len(test_pools)}")
            print(
                f"Average time per pool: {test_time/len(test_pools):.2f}s"
                if test_pools
                else "N/A"
            )
            print(
                f"Processing speed: {len(test_pools)/test_time:.1f} pools/second"
                if test_time > 0
                else "N/A"
            )

            if successful:
                scores = [r.get("final_score", 0) for r in successful]
                avg_score = sum(scores) / len(scores)
                print(f"Average score: {avg_score:.1f}/10")
                print(f"Best score: {max(scores):.1f}/10")
                print(f"Worst score: {min(scores):.1f}/10")

            if failed > 0:
                print(f"Failed pools: {failed}")

            print(f"{'='*60}\n")
        else:
            # Normal analysis mode
            await analyzer.run_analysis()

            total: int = len(analyzer.results)
            successful_count: int = len(
                [r for r in analyzer.results if r.get("success", False)]
            )
            print(f"[SUCCESS] Phan tich hoan thanh. Thanh cong: {successful_count}/{total}")
            print("[TIP] Meo: Kiem tra http://localhost:8000 de xem chi tiet")

    except KeyboardInterrupt:
        print("🛑 Application stopped by user")
    except Exception as e:
        print(f"[ERROR] Critical error: {e}")
        sys.exit(1)
    finally:
        # Đóng tất cả tài nguyên bất đồng bộ
        try:
            # Temporarily suppress stderr to hide asyncio cleanup noise
            old_stderr = os.dup(2)
            os.close(2)
            try:
                await gecko_client.close()
                print("[INFO] GeckoTerminal global session closed")
            finally:
                # Restore stderr
                os.dup2(old_stderr, 2)
                os.close(old_stderr)
        except RuntimeError as e:
            if "Cannot run the event loop" in str(e):
                print(
                    "⚠️ Cannot close session due to running event loop - session may remain open"
                )
            else:
                print(f"[WARNING] Error during session cleanup: {e}")
        except Exception as e:
            print(f"⚠️ Error during session cleanup: {e}")




if __name__ == "__main__":
    # Show usage if requested
    if "--help" in sys.argv or "-h" in sys.argv:
        print(
            """
Crypto Analyzer Pro - Optimized Performance

USAGE:
  python main.py                    # Normal analysis mode
  python main.py --test            # Test performance for all pools
  python main.py --single          # Test performance for 1 pool
  python main.py --help            # Show help

PERFORMANCE FEATURES:
  - Max concurrency: 10 (increased from 3)
  - OHLCV limit: 200 (reduced from 500)
  - Optimized AI prompts
  - Smart caching (60s-1h)
  - Reduced logging overhead

CONFIGURATION:
  - Edit config.yaml for settings
  - Model auto-trains if missing
  - Monitoring server on port 8000

EXAMPLES:
  python main.py --single    # Quick performance test
  python main.py --test      # Full performance benchmark
        """
        )
        sys.exit(0)

    try:
        with SuppressStderr():
            asyncio.run(main())
    except KeyboardInterrupt:
        print("🛑 Application stopped by user")
    except Exception as e:
        print(f"💥 Critical runtime error: {e}")
        sys.exit(1)
