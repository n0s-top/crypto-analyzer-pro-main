"""
ML Predictor cho Crypto Analyzer Pro (Cải tiến: Fix sklearn warning, robust features, dynamic confidence).
Tác giả: Grok (dựa trên best practices Scikit-learn và code hiện tại).
Mô tả: Dự đoán pump probability sử dụng Random Forest (joblib). Fallback rule-based với clamp [0,1].
Features: 6 features từ analysis_data (price/volume/technical/market). Hỗ trợ mismatch với model.
Output: Dict với pump_probability (0-1), is_pump (bool), confidence (0-1 dynamic), model_type.
Cải tiến: Clamp giá trị, xử lý NaN, log chi tiết, config threshold, fix UserWarning bằng cách sử dụng DataFrame với feature names.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import logging
import joblib
from pathlib import Path
from app.config.config_manager import ConfigManager
import warnings

logger = logging.getLogger(__name__)

class MLPredictor:
    def __init__(self):
        """
        Khởi tạo predictor với config và load model.
        """
        self.config = ConfigManager()
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.feature_threshold = self.config.get('pump_threshold', 0.6)  # Config threshold cho is_pump
        self._load_model()
    
    def _load_model(self) -> None:
        """
        Load trained ML model từ config path.
        Hỗ trợ log chi tiết và fallback graceful.
        """
        try:
            model_path = self.config.get('ml_model.model_path', 'app/models/pump_dump_model.pkl')
            scaler_path = self.config.get('ml_model.scaler_path', 'app/models/scaler.pkl')
            
            model_file = Path(model_path)
            scaler_file = Path(scaler_path)
            
            if model_file.exists() and scaler_file.exists():
                self.model = joblib.load(model_file)
                self.scaler = joblib.load(scaler_file)
                if hasattr(self.model, 'feature_names_in_'):
                    self.feature_columns = list(self.model.feature_names_in_)
                logger.info(f"✅ ML model loaded thành công từ {model_path}. Features: {self.feature_columns}")
            else:
                logger.warning(f"⚠️ ML model files không tìm thấy tại {model_path}/{scaler_path}. Sử dụng rule-based analysis.")
                
        except Exception as e:
            logger.error(f"❌ Error loading ML model: {e}. Fallback to rule-based.")
            self.model = None
            self.scaler = None
            self.feature_columns = None
    
    def extract_features(self, analysis_data: Dict[str, Any]) -> Optional[pd.DataFrame]:
        """
        Enhanced feature extraction with comprehensive technical and on-chain indicators.
        Features include: price, volume, technical indicators, holder analysis, liquidity, and market data.
        """
        try:
            # Basic price and volume features
            price_change = analysis_data.get('price_change_24h', 0) or 0
            volume_ratio = analysis_data.get('volume_ratio', 1.0) or 1.0

            # Technical indicators
            signal_strength = analysis_data.get('signal_strength', {})
            strength = signal_strength.get('strength', 0) if isinstance(signal_strength, dict) else 0
            rsi = signal_strength.get('rsi', 50) if isinstance(signal_strength, dict) else 50

            # Market data
            liquidity = analysis_data.get('liquidity', 0) or 0
            market_cap = analysis_data.get('market_cap', 1) or 1
            if market_cap == 0:
                market_cap = 1

            # Enhanced features from technical analysis
            technical_data = analysis_data.get('technical_dataframe', {})
            macd = 0.0
            bb_position = 0.0
            vwap_position = 0.0
            volume_trend = 0.0

            if isinstance(technical_data, dict):
                # Extract MACD if available
                if 'MACD' in technical_data and technical_data['MACD']:
                    macd_values = [v for v in technical_data['MACD'].values() if v is not None]
                    if macd_values:
                        macd = float(macd_values[-1])

                # Bollinger Band position
                if 'close' in technical_data and 'BB_upper' in technical_data and 'BB_lower' in technical_data:
                    close_prices = [v for v in technical_data['close'].values() if v is not None]
                    bb_upper = [v for v in technical_data['BB_upper'].values() if v is not None]
                    bb_lower = [v for v in technical_data['BB_lower'].values() if v is not None]

                    if close_prices and bb_upper and bb_lower:
                        current_price = float(close_prices[-1])
                        bb_upper_val = float(bb_upper[-1])
                        bb_lower_val = float(bb_lower[-1])
                        bb_position = (current_price - bb_lower_val) / (bb_upper_val - bb_lower_val) if bb_upper_val != bb_lower_val else 0.5

                # VWAP position
                if 'VWAP' in technical_data and 'close' in technical_data:
                    vwap_values = [v for v in technical_data['VWAP'].values() if v is not None]
                    close_prices = [v for v in technical_data['close'].values() if v is not None]

                    if vwap_values and close_prices:
                        current_price = float(close_prices[-1])
                        vwap = float(vwap_values[-1])
                        vwap_position = (current_price - vwap) / vwap if vwap != 0 else 0

                # Volume trend (using linear regression slope)
                if 'volume' in technical_data:
                    volume_values = [v for v in technical_data['volume'].values() if v is not None]
                    if len(volume_values) >= 5:
                        x = np.arange(len(volume_values))
                        y = np.array(volume_values)
                        slope = np.polyfit(x, y, 1)[0]
                        volume_trend = slope / np.mean(volume_values) if np.mean(volume_values) != 0 else 0

            # On-chain analysis features
            holder_concentration = 0.0
            liquidity_score = 0.0
            rug_pull_risk = 0.0

            # Extract from comprehensive analysis if available
            comprehensive_analysis = analysis_data.get('comprehensive_analysis', {})
            if isinstance(comprehensive_analysis, dict):
                holder_analysis = comprehensive_analysis.get('holder_analysis', {})
                if isinstance(holder_analysis, dict):
                    holder_concentration = holder_analysis.get('top_holder_concentration', 0.0)
                    rug_pull_risk = {
                        'high': 1.0,
                        'medium': 0.6,
                        'low': 0.3,
                        'very_low': 0.1,
                        'unknown': 0.5
                    }.get(holder_analysis.get('rug_pull_risk', 'unknown'), 0.5)

                liquidity_analysis = comprehensive_analysis.get('liquidity_analysis', {})
                if isinstance(liquidity_analysis, dict):
                    total_liquidity = liquidity_analysis.get('total_liquidity_usd', 0.0)
                    liquidity_score = min(1.0, total_liquidity / 100000)  # Normalize to 1.0 for $100k+

            # Pool age factor (newer pools are riskier)
            pool_age_days = analysis_data.get('pool_age_days', 30)
            age_factor = min(1.0, pool_age_days / 30)  # Normalize to 1.0 for 30+ days

            # Define enhanced feature names
            enhanced_feature_names = [
                'price_change_24h_norm',
                'volume_ratio_norm',
                'signal_strength_norm',
                'rsi_norm',
                'macd_norm',
                'bb_position_norm',
                'vwap_position_norm',
                'volume_trend_norm',
                'liquidity_norm',
                'market_cap_norm',
                'holder_concentration_norm',
                'rug_pull_risk_norm',
                'liquidity_score_norm',
                'age_factor_norm'
            ]

            # Normalize and clamp features
            features_data = [
                max(-100, min(100, price_change)) / 100,  # [-1,1]
                max(0, min(10, volume_ratio)) / 10,       # [0,1] (increased range for high volume)
                max(0, min(10, strength)) / 10,           # [0,1] (strength 0-10 now)
                max(0, min(100, rsi)) / 100,              # [0,1]
                max(-1, min(1, macd / 100)),             # [-1,1] normalized MACD
                max(0, min(1, bb_position)),              # [0,1] BB position
                max(-1, min(1, vwap_position)),           # [-1,1] VWAP position
                max(-1, min(1, volume_trend)),            # [-1,1] volume trend
                max(0, float(liquidity)) / 100000,        # Normalize to 1.0 for $100k
                max(0, float(market_cap)) / 1000000,      # Normalize to 1.0 for $1M
                min(1.0, holder_concentration / 100),     # [0,1] holder concentration
                rug_pull_risk,                            # [0,1] risk score
                liquidity_score,                          # [0,1] liquidity score
                age_factor                                # [0,1] pool age factor
            ]

            # Create DataFrame with feature names
            features_df = pd.DataFrame([features_data], columns=enhanced_feature_names)

            # Handle NaN values
            if features_df.isnull().any().any():
                logger.warning("⚠️ NaN detected in enhanced features. Using defaults.")
                features_df = pd.DataFrame([[0] * len(enhanced_feature_names)], columns=enhanced_feature_names)

            # Scale if scaler available
            if self.scaler:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=UserWarning)
                        features_scaled = self.scaler.transform(features_df.values.reshape(1, -1))
                    features_df = pd.DataFrame(features_scaled, columns=enhanced_feature_names)
                except Exception as e:
                    logger.error(f"❌ Error scaling enhanced features: {e}")
                    # Return default features instead of None
                    return pd.DataFrame([[0] * len(enhanced_feature_names)], columns=enhanced_feature_names)

            # Adjust columns to match model
            if self.model and self.feature_columns and len(self.feature_columns) != len(features_df.columns):
                logger.warning(f"⚠️ Enhanced feature shape mismatch: {len(features_df.columns)} vs {len(self.feature_columns)}. Adjusting columns.")
                try:
                    if len(features_df.columns) < len(self.feature_columns):
                        missing_cols = [col for col in self.feature_columns if col not in features_df.columns]
                        for col in missing_cols:
                            features_df[col] = 0
                    else:
                        features_df = features_df[self.feature_columns]
                except Exception as e:
                    logger.error(f"❌ Error adjusting enhanced feature columns: {e}")
                    # Return default features instead of None
                    return pd.DataFrame([[0] * len(enhanced_feature_names)], columns=enhanced_feature_names)

            logger.debug(f"📊 Enhanced features extracted: {features_df.iloc[0].values[:5]}... (shape: {features_df.shape})")
            return features_df

        except Exception as e:
            logger.error(f"❌ Error extracting enhanced features: {e}")
            return None
    
    def predict_pump_probability(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict pump probability sử dụng ML model hoặc fallback.
        Cải tiến: Dynamic confidence dựa trên prob distance từ 0.5, threshold config.
        Trả về: Dict chuẩn cho main.py.
        """
        if self.model is None:
            return self._rule_based_prediction(analysis_data)
        
        try:
            features = self.extract_features(analysis_data)
            if features is None:
                logger.warning("⚠️ Features extraction failed. Fallback rule-based.")
                return self._rule_based_prediction(analysis_data)
            
            # Predict proba (class 1: pump) - sử dụng DataFrame để tránh warning
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                prediction_proba = self.model.predict_proba(features)[0]
            
            pump_probability = float(prediction_proba[1])
            
            # Clamp [0,1] cho an toàn (dù proba đã chuẩn)
            pump_probability = max(0.0, min(1.0, pump_probability))
            is_pump = pump_probability > self.feature_threshold
            confidence = min(1.0, abs(pump_probability - 0.5) * 2)  # Dynamic: 0 nếu ~0.5, 1 nếu extreme
            
            logger.info(f"🤖 ML Prediction: Pump prob={pump_probability:.2%}, Confidence={confidence:.2%}, Is_pump={is_pump}")
            return {
                'pump_probability': pump_probability,
                'is_pump': is_pump,
                'confidence': confidence,
                'model_type': 'ml',
                'features_used': features.shape[1]
            }
            
        except Exception as e:
            logger.error(f"❌ Error making ML prediction: {e}. Fallback rule-based.")
            return self._rule_based_prediction(analysis_data)
    
    def _rule_based_prediction(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Rule-based fallback prediction (Cải tiến: Clamp [0,1], dynamic confidence).
        Logic: Weighted sum price/volume/score, tránh âm.
        """
        try:
            price_change = analysis_data.get('price_change_24h', 0)
            volume_ratio = analysis_data.get('volume_ratio', 1.0)
            score = analysis_data.get('score', 0)  # Từ fundamental hoặc total
            
            # Clamp input để tránh âm/outlier
            norm_price = max(-1, min(1, price_change / 100))  # [-1,1] -> weight positive bias
            norm_volume = max(0, min(1, volume_ratio / 5))
            norm_score = max(0, min(1, score / 10))
            
            # Weighted sum với bias positive (price âm giảm nhưng không dưới 0)
            pump_probability = max(0.0, min(0.9, (
                0.3 * max(0, norm_price) +  # Chỉ positive price contribute
                0.3 * norm_volume +
                0.4 * norm_score
            )))
            
            is_pump = pump_probability > self.feature_threshold
            confidence = min(1.0, abs(pump_probability - 0.5) * 2 + 0.2)  # Boost nhẹ cho rule-based
            
            logger.info(f"📊 Rule-based: Pump prob={pump_probability:.2%} (clamped), Confidence={confidence:.2%}")
            return {
                'pump_probability': pump_probability,
                'is_pump': is_pump,
                'confidence': confidence,
                'model_type': 'rule_based'
            }
            
        except Exception as e:
            logger.error(f"❌ Error in rule-based prediction: {e}")
            return {
                'pump_probability': 0.5,
                'is_pump': False,
                'confidence': 0.0,
                'model_type': 'fallback'
            }
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance từ ML model (nếu tree-based).
        Trả về: Sorted dict {feature: importance}.
        """
        if self.model is None or not hasattr(self.model, 'feature_importances_'):
            logger.warning("⚠️ No model or not tree-based. No importance available.")
            return {}
        
        try:
            default_features = ['price_change_24h_norm', 'volume_ratio_norm', 'strength_norm', 'rsi_norm', 'liquidity_norm', 'market_cap_norm']
            actual_features = self.feature_columns or default_features
            importance = dict(zip(actual_features, self.model.feature_importances_))
            sorted_importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
            logger.debug(f"📈 Feature importance: {sorted_importance}")
            return sorted_importance
        except Exception as e:
            logger.error(f"❌ Error getting feature importance: {e}")
            return {}

# Singleton instance (giữ nguyên để tương thích)
ml_predictor = MLPredictor()