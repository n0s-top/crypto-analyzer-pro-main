import yaml
import os
from typing import Dict, Any, Optional
from dotenv import load_dotenv
import logging

logger = logging.getLogger(__name__)

class ConfigManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Khởi tạo configuration"""
        load_dotenv()
        self.config = self._load_config_file()
        self._set_defaults()
        logger.info("Configuration manager initialized")
    
    def _load_config_file(self) -> Dict[str, Any]:
        """Load config từ file YAML"""
        config_path = os.getenv('CONFIG_PATH', 'config.yaml')
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}
                logger.info(f"Loaded config from {config_path}")
                return config
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found, using defaults")
            return {}
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}
    
    def _set_defaults(self):
        """Set default values"""
        defaults = {
            'rpc_urls': [
                "https://api.mainnet-beta.solana.com",
                "https://solana-rpc.publicnode.com",
                "https://solana-mainnet.rpc.extrnode.com"
            ],
            'ohlcv_limit': 1000,
            'timeframe': '15m',
            'pool_addresses': [],
            'indicators': {
                'rsi_period': 14,
                'ema_short': 9,
                'ema_long': 21,
                'macd_fast': 12,
                'macd_slow': 26,
                'macd_signal': 9,
                'bollinger_period': 20,
                'bollinger_std': 2,
                'vwap_period': 14,
                'stoch_period': 14,
                'atr_period': 14,
                'sma_period': 50,
            },
            'pump_dump_thresholds': {
                'fdv_mc_zscore': 2.0,
                'volume_spike_zscore': 2.0,
            },
            'risk_management': {
                'account_balance': 10000,
                'max_risk_per_trade': 0.02,
                'min_rr_ratio': 2.0,
                'trailing_stop_factor': 0.5,
                'rr_ratio_min': 2.0
            },
            'monitoring': {
                'prometheus_port': 8000,
                'enable_telegram_alerts': False,
                'enable_discord_alerts': False,
                'min_score_alert': 8
            }
        }
        
        for key, value in defaults.items():
            if key not in self.config:
                self.config[key] = value
            elif isinstance(value, dict) and isinstance(self.config[key], dict):
                # Merge nested dictionaries
                for sub_key, sub_value in value.items():
                    if sub_key not in self.config[key]:
                        self.config[key][sub_key] = sub_value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get config value by key"""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def get_indicators(self) -> Dict[str, Any]:
        """Get indicators configuration"""
        return self.get('indicators', {})
    
    def get_risk_management(self) -> Dict[str, Any]:
        """Get risk management configuration"""
        return self.get('risk_management', {})
    
    def get_pool_addresses(self) -> list:
        """Get pool addresses to analyze"""
        return self.get('pool_addresses', [])
    
    def update_config(self, new_config: Dict[str, Any]):
        """Update configuration dynamically"""
        self.config.update(new_config)
        logger.info("Configuration updated dynamically")