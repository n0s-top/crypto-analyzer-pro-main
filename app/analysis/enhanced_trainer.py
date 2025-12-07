"""
Enhanced ML Trainer - Historical Data Training for Random Forest
Trains improved Random Forest models using comprehensive historical data.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import logging
import joblib
from pathlib import Path
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
import asyncio
from dataclasses import dataclass

from app.config.config_manager import ConfigManager
from app.utils.cache import cached
from app.api.geckoterminal import gecko_client
from app.api.dexscreener import dexscreener_client
from app.api.twitter_api import twitter_client

logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """Configuration for model training."""
    test_size: float = 0.2
    validation_size: float = 0.2
    random_state: int = 42
    n_estimators_range: List[int] = None
    max_depth_range: List[int] = None
    min_samples_split_range: List[int] = None
    min_samples_leaf_range: List[int] = None
    target_pump_threshold: float = 0.6
    min_training_samples: int = 1000
    max_training_samples: int = 10000

    def __post_init__(self):
        if self.n_estimators_range is None:
            self.n_estimators_range = [100, 200, 300]
        if self.max_depth_range is None:
            self.max_depth_range = [10, 15, 20, None]
        if self.min_samples_split_range is None:
            self.min_samples_split_range = [2, 5, 10]
        if self.min_samples_leaf_range is None:
            self.min_samples_leaf_range = [1, 2, 4]

class EnhancedModelTrainer:
    """Enhanced trainer for Random Forest models with historical data."""

    def __init__(self):
        self.config = ConfigManager()
        self.training_config = TrainingConfig()
        self.model = None
        self.scaler = None
        self.feature_columns = None

    async def collect_historical_data(self, pool_addresses: List[str], days_back: int = 30) -> pd.DataFrame:
        """
        Collect comprehensive historical data for training.
        """
        logger.info(f"📊 Collecting historical data for {len(pool_addresses)} pools over {days_back} days")

        all_training_data = []

        for i, pool_address in enumerate(pool_addresses):
            try:
                logger.info(f"Processing pool {i+1}/{len(pool_addresses)}: {pool_address}")

                # Get historical OHLCV data
                ohlcv_data = await gecko_client.get_ohlcv(pool_address, "1h", limit=24 * days_back)
                if not ohlcv_data or "data" not in ohlcv_data:
                    logger.warning(f"No OHLCV data for {pool_address}")
                    continue

                # Get pool info
                pool_info = await gecko_client.get_pool_info(pool_address)
                if not pool_info or "data" not in pool_info:
                    logger.warning(f"No pool info for {pool_address}")
                    continue

                # Extract token address for additional data
                data = pool_info.get("data", {})
                attributes = data.get("attributes", {})
                relationships = data.get("relationships", {})
                base_token = relationships.get("base_token", {}).get("data", {})
                token_address = base_token.get("id", "").replace("solana_", "")

                # Get comprehensive analysis
                comprehensive_analysis = {}
                if token_address:
                    try:
                        comprehensive_analysis = await dexscreener_client.get_comprehensive_token_analysis(token_address)
                    except Exception as e:
                        logger.warning(f"Error getting comprehensive analysis for {token_address}: {e}")

                # Process OHLCV data into training samples
                ohlcv_list = ohlcv_data["data"]["attributes"]["ohlcv_list"]
                if len(ohlcv_list) < 50:  # Need minimum data points
                    logger.warning(f"Insufficient data points for {pool_address}")
                    continue

                df = pd.DataFrame(ohlcv_list, columns=["timestamp", "open", "high", "low", "close", "volume"])

                # Create training samples with lookback periods
                training_samples = self._create_training_samples(df, pool_info, comprehensive_analysis)

                if training_samples:
                    all_training_data.extend(training_samples)

                # Progress logging
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(pool_addresses)} pools. Total samples: {len(all_training_data)}")

            except Exception as e:
                logger.error(f"Error processing pool {pool_address}: {e}")
                continue

        if not all_training_data:
            logger.error("No training data collected")
            return pd.DataFrame()

        # Convert to DataFrame
        training_df = pd.DataFrame(all_training_data)
        logger.info(f"✅ Collected {len(training_df)} training samples from {len(pool_addresses)} pools")

        return training_df

    def _create_training_samples(self, df: pd.DataFrame, pool_info: Dict, comprehensive_analysis: Dict) -> List[Dict]:
        """Create training samples from OHLCV data with various lookback periods."""
        samples = []

        try:
            # Calculate technical indicators
            df = self._calculate_training_indicators(df)

            # Get token symbol for sentiment analysis
            token_symbol = pool_info.get("data", {}).get("attributes", {}).get("name", "UNKNOWN")
            if "$" in token_symbol:
                token_symbol = token_symbol.split("$")[1].split()[0]

            # Get sentiment data (with caching)
            sentiment_data = self._get_cached_sentiment(token_symbol)

            # Create samples with different prediction horizons
            for horizon in [1, 3, 6, 12, 24]:  # 1h, 3h, 6h, 12h, 24h predictions
                for i in range(len(df) - horizon - 50):  # Need 50 periods of history
                    try:
                        current_idx = i + 50  # Start after lookback period
                        future_idx = current_idx + horizon

                        if future_idx >= len(df):
                            break

                        # Get current state (features)
                        current_data = df.iloc[current_idx]
                        historical_data = df.iloc[i:current_idx]

                        # Calculate if this is a pump (future price > current price + threshold)
                        current_price = current_data['close']
                        future_price = df.iloc[future_idx]['close']
                        price_change_pct = (future_price - current_price) / current_price * 100

                        # Label as pump if price increases significantly
                        is_pump = 1 if price_change_pct > 10 else 0  # 10%+ increase = pump

                        # Extract features
                        features = self._extract_training_features(
                            current_data, historical_data, pool_info,
                            comprehensive_analysis, sentiment_data
                        )

                        if features:
                            features['is_pump'] = is_pump
                            features['price_change_pct'] = price_change_pct
                            features['prediction_horizon'] = horizon
                            features['timestamp'] = df.iloc[current_idx]['timestamp']

                            samples.append(features)

                    except Exception as e:
                        logger.warning(f"Error creating sample at index {i}: {e}")
                        continue

        except Exception as e:
            logger.error(f"Error creating training samples: {e}")

        return samples

    def _calculate_training_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate comprehensive technical indicators for training."""
        try:
            # Price-based indicators
            df['price_change'] = df['close'].pct_change()
            df['price_volatility'] = df['price_change'].rolling(20).std()

            # Moving averages
            for period in [5, 10, 20, 50]:
                df[f'sma_{period}'] = df['close'].rolling(period).mean()
                df[f'ema_{period}'] = df['close'].ewm(span=period).mean()

            # RSI
            df['rsi'] = self._calculate_rsi(df['close'], 14)

            # MACD
            df['macd'], df['macd_signal'], df['macd_hist'] = self._calculate_macd(df['close'])

            # Bollinger Bands
            df['bb_upper'], df['bb_middle'], df['bb_lower'] = self._calculate_bollinger_bands(df['close'])

            # Volume indicators
            df['volume_change'] = df['volume'].pct_change()
            df['volume_ma_20'] = df['volume'].rolling(20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_ma_20']

            # Price position indicators
            df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']

            # Trend indicators
            df['trend_strength'] = (df['close'] - df['close'].shift(20)) / df['close'].shift(20)

            # Fill NaN values
            df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)

            return df

        except Exception as e:
            logger.error(f"Error calculating training indicators: {e}")
            return df

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        try:
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            return rsi.fillna(50)  # Neutral RSI for NaN values
        except:
            return pd.Series([50] * len(prices))

    def _calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD indicator."""
        try:
            ema_fast = prices.ewm(span=fast).mean()
            ema_slow = prices.ewm(span=slow).mean()
            macd = ema_fast - ema_slow
            signal_line = macd.ewm(span=signal).mean()
            histogram = macd - signal_line
            return macd, signal_line, histogram
        except:
            return pd.Series([0] * len(prices)), pd.Series([0] * len(prices)), pd.Series([0] * len(prices))

    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate Bollinger Bands."""
        try:
            middle = prices.rolling(period).mean()
            std = prices.rolling(period).std()
            upper = middle + (std * std_dev)
            lower = middle - (std * std_dev)
            return upper, middle, lower
        except:
            return pd.Series([0] * len(prices)), pd.Series([0] * len(prices)), pd.Series([0] * len(prices))

    @cached(ttl=1800)  # Cache sentiment for 30 minutes
    def _get_cached_sentiment(self, token_symbol: str) -> Dict[str, Any]:
        """Get cached sentiment data for a token."""
        try:
            # This would be called asynchronously in real implementation
            return {"sentiment_score": 0.0, "confidence": 0.0}
        except:
            return {"sentiment_score": 0.0, "confidence": 0.0}

    def _extract_training_features(self, current_data: pd.Series, historical_data: pd.DataFrame,
                                 pool_info: Dict, comprehensive_analysis: Dict, sentiment_data: Dict) -> Optional[Dict]:
        """Extract comprehensive features for training."""
        try:
            features = {}

            # Price and volume features
            features['current_price'] = float(current_data['close'])
            features['price_change_24h'] = float(current_data['price_change'] * 100) if 'price_change' in current_data else 0.0
            features['volume_ratio'] = float(current_data['volume_ratio']) if 'volume_ratio' in current_data else 1.0

            # Technical indicators
            features['rsi'] = float(current_data['rsi']) if 'rsi' in current_data else 50.0
            features['macd'] = float(current_data['macd']) if 'macd' in current_data else 0.0
            features['bb_position'] = float(current_data['bb_position']) if 'bb_position' in current_data else 0.5
            features['bb_width'] = float(current_data['bb_width']) if 'bb_width' in current_data else 0.1
            features['trend_strength'] = float(current_data['trend_strength']) if 'trend_strength' in current_data else 0.0

            # Historical volatility
            features['price_volatility'] = float(historical_data['price_change'].std()) if len(historical_data) > 0 else 0.0
            features['volume_volatility'] = float(historical_data['volume_change'].std()) if len(historical_data) > 0 else 0.0

            # Pool information
            attributes = pool_info.get("data", {}).get("attributes", {})
            features['market_cap'] = float(attributes.get("market_cap_usd", 0)) if attributes.get("market_cap_usd") else 0.0
            features['fdv'] = float(attributes.get("fdv_usd", 0)) if attributes.get("fdv_usd") else 0.0
            features['liquidity'] = float(attributes.get("reserve_in_usd", 0)) if attributes.get("reserve_in_usd") else 0.0

            # Comprehensive analysis features
            if comprehensive_analysis:
                holder_analysis = comprehensive_analysis.get('holder_analysis', {})
                if holder_analysis:
                    features['holder_concentration'] = holder_analysis.get('top_holder_concentration', 0.0)
                    features['rug_pull_risk'] = {
                        'high': 1.0, 'medium': 0.6, 'low': 0.3, 'very_low': 0.1
                    }.get(holder_analysis.get('rug_pull_risk', 'unknown'), 0.5)

                liquidity_analysis = comprehensive_analysis.get('liquidity_analysis', {})
                if liquidity_analysis:
                    features['total_liquidity'] = liquidity_analysis.get('total_liquidity_usd', 0.0)
                    features['pool_count'] = liquidity_analysis.get('pool_count', 0)

            # Sentiment features
            features['sentiment_score'] = sentiment_data.get('sentiment_score', 0.0)
            features['sentiment_confidence'] = sentiment_data.get('confidence', 0.0)

            # Time-based features
            features['hour_of_day'] = pd.to_datetime(current_data['timestamp']).hour if 'timestamp' in current_data else 0
            features['day_of_week'] = pd.to_datetime(current_data['timestamp']).dayofweek if 'timestamp' in current_data else 0

            return features

        except Exception as e:
            logger.error(f"Error extracting training features: {e}")
            return None

    async def train_enhanced_model(self, pool_addresses: List[str] = None, force_retrain: bool = False) -> Dict[str, Any]:
        """Train enhanced Random Forest model with comprehensive features."""
        try:
            # Load existing model if available and not forcing retrain
            model_path = self.config.get('ml_model.model_path', 'app/models/enhanced_pump_model.pkl')
            scaler_path = self.config.get('ml_model.scaler_path', 'app/models/enhanced_scaler.pkl')

            if not force_retrain and Path(model_path).exists() and Path(scaler_path).exists():
                try:
                    self.model = joblib.load(model_path)
                    self.scaler = joblib.load(scaler_path)
                    logger.info("✅ Loaded existing enhanced model")
                    return {"status": "loaded", "message": "Model loaded from disk"}
                except Exception as e:
                    logger.warning(f"Error loading existing model: {e}")

            # Get pool addresses if not provided
            if pool_addresses is None:
                pool_addresses = self.config.get('pool_addresses', [])

            if not pool_addresses:
                return {"status": "error", "message": "No pool addresses available for training"}

            # Collect historical data
            logger.info("📊 Starting data collection for enhanced model training...")
            training_df = await self.collect_historical_data(pool_addresses, days_back=30)

            if len(training_df) < self.training_config.min_training_samples:
                return {
                    "status": "error",
                    "message": f"Insufficient training data: {len(training_df)} samples (minimum {self.training_config.min_training_samples})"
                }

            # Prepare features and labels
            feature_columns = [
                'price_change_24h', 'volume_ratio', 'rsi', 'macd', 'bb_position', 'bb_width',
                'trend_strength', 'price_volatility', 'volume_volatility', 'market_cap',
                'fdv', 'liquidity', 'holder_concentration', 'rug_pull_risk', 'total_liquidity',
                'pool_count', 'sentiment_score', 'sentiment_confidence', 'hour_of_day', 'day_of_week'
            ]

            # Filter out rows with missing critical features
            training_df = training_df.dropna(subset=feature_columns + ['is_pump'])

            if len(training_df) < 100:
                return {"status": "error", "message": "Insufficient valid training samples after filtering"}

            X = training_df[feature_columns]
            y = training_df['is_pump']

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.training_config.test_size,
                random_state=self.training_config.random_state, stratify=y
            )

            # Scale features
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

            # Hyperparameter tuning
            logger.info("🔍 Performing hyperparameter tuning...")
            param_grid = {
                'n_estimators': self.training_config.n_estimators_range,
                'max_depth': self.training_config.max_depth_range,
                'min_samples_split': self.training_config.min_samples_split_range,
                'min_samples_leaf': self.training_config.min_samples_leaf_range,
                'class_weight': ['balanced', None]
            }

            rf = RandomForestClassifier(random_state=self.training_config.random_state, n_jobs=-1)

            # Use smaller grid for faster training
            grid_search = GridSearchCV(
                rf, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, verbose=1
            )

            grid_search.fit(X_train_scaled, y_train)

            # Train final model with best parameters
            self.model = grid_search.best_estimator_
            best_params = grid_search.best_params_

            logger.info(f"🏆 Best parameters: {best_params}")

            # Evaluate model
            y_pred = self.model.predict(X_test_scaled)
            y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]

            # Calculate metrics
            auc_score = roc_auc_score(y_test, y_pred_proba)
            cross_val_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5, scoring='roc_auc')

            # Feature importance
            feature_importance = dict(zip(feature_columns, self.model.feature_importances_))
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

            # Save model and scaler
            Path("app/models").mkdir(exist_ok=True)
            joblib.dump(self.model, model_path)
            joblib.dump(self.scaler, scaler_path)

            # Save feature columns for inference
            self.feature_columns = feature_columns
            joblib.dump(feature_columns, "app/models/enhanced_features.pkl")

            training_results = {
                "status": "success",
                "message": "Enhanced model trained successfully",
                "training_samples": len(training_df),
                "test_samples": len(X_test),
                "best_parameters": best_params,
                "cross_validation_auc": round(cross_val_scores.mean(), 4),
                "test_auc": round(auc_score, 4),
                "feature_importance": sorted_features[:10],  # Top 10 features
                "pump_ratio": round(y_train.mean(), 3),
                "training_timestamp": datetime.now(timezone.utc).isoformat()
            }

            logger.info(f"✅ Enhanced model training completed: {training_results}")
            return training_results

        except Exception as e:
            logger.error(f"❌ Error training enhanced model: {e}")
            return {"status": "error", "message": str(e)}

    def predict_with_enhanced_model(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Make predictions using the enhanced trained model."""
        if not self.model or not self.scaler:
            return {
                "pump_probability": 0.5,
                "is_pump": False,
                "confidence": 0.0,
                "model_type": "untrained"
            }

        try:
            # Extract features in the same format as training
            features = self._extract_training_features(
                pd.Series(analysis_data), pd.DataFrame(), {}, {}, {}
            )

            if not features:
                return {
                    "pump_probability": 0.5,
                    "is_pump": False,
                    "confidence": 0.0,
                    "model_type": "feature_error"
                }

            # Convert to DataFrame and scale
            feature_df = pd.DataFrame([features])
            feature_df_scaled = self.scaler.transform(feature_df)

            # Make prediction
            prediction_proba = self.model.predict_proba(feature_df_scaled)[0]
            pump_probability = float(prediction_proba[1])

            # Dynamic confidence based on prediction distance from 0.5
            confidence = min(1.0, abs(pump_probability - 0.5) * 2)

            return {
                "pump_probability": pump_probability,
                "is_pump": pump_probability > self.training_config.target_pump_threshold,
                "confidence": confidence,
                "model_type": "enhanced_rf",
                "feature_count": len(features)
            }

        except Exception as e:
            logger.error(f"Error making enhanced prediction: {e}")
            return {
                "pump_probability": 0.5,
                "is_pump": False,
                "confidence": 0.0,
                "model_type": "prediction_error"
            }


# Singleton instance
enhanced_trainer = EnhancedModelTrainer()