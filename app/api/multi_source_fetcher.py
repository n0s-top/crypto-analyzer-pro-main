"""
Multi-Source Data Fetcher - Historical Price Data from Multiple Free APIs
Combines data from CoinGecko, CryptoCompare, Binance, KuCoin, and Gate.io for maximum reliability.
"""

import asyncio
from typing import Dict, Any, Optional, List, Tuple
import aiohttp
from aiohttp import ClientSession, ClientTimeout, ClientError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging
import time
from datetime import datetime, timezone, timedelta
import hashlib
import hmac
import json

from app.utils.cache import cached
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class MultiSourceDataFetcher:
    """Fetches historical price data from multiple free sources for reliability."""

    def __init__(self):
        self.config = ConfigManager()
        self.session: Optional[ClientSession] = None

        # Free API endpoints (no API key required)
        self.free_endpoints = {
            'coingecko': {
                'base_url': 'https://api.coingecko.com/api/v3/',
                'rate_limit': 50,  # requests per minute
                'timeout': 30
            },
            'cryptocompare': {
                'base_url': 'https://min-api.cryptocompare.com/data/',
                'rate_limit': 100,
                'timeout': 15
            },
            'binance': {
                'base_url': 'https://api.binance.com/api/v3/',
                'rate_limit': 1200,
                'timeout': 10
            },
            'kucoin': {
                'base_url': 'https://api.kucoin.com/api/v1/',
                'rate_limit': 200,
                'timeout': 15
            },
            'gateio': {
                'base_url': 'https://api.gateio.ws/api/v4/',
                'rate_limit': 300,
                'timeout': 15
            }
        }

        # Request tracking for rate limiting
        self.request_counts = {source: 0 for source in self.free_endpoints}
        self.last_reset = {source: time.time() for source in self.free_endpoints}

    async def init_session(self):
        """Initialize HTTP session."""
        if self.session is None or self.session.closed:
            timeout = ClientTimeout(total=30, connect=10, sock_read=20)
            self.session = ClientSession(timeout=timeout)
            logger.info("🔗 Multi-source data fetcher session initialized")

    async def close(self):
        """Close HTTP session."""
        if self.session and not self.session.closed:
            await self.session.close()
            logger.info("🔒 Multi-source data fetcher session closed")

    def _check_rate_limit(self, source: str) -> bool:
        """Check if we're within rate limits for a source."""
        current_time = time.time()
        if current_time - self.last_reset[source] >= 60:  # Reset every minute
            self.request_counts[source] = 0
            self.last_reset[source] = current_time

        limit = self.free_endpoints[source]['rate_limit']
        return self.request_counts[source] < limit

    def _increment_request_count(self, source: str):
        """Increment request count for rate limiting."""
        self.request_counts[source] += 1

    async def get_historical_prices_multi_source(self, token_symbol: str, days_back: int = 30) -> Dict[str, Any]:
        """
        Get historical price data from multiple sources and combine for best accuracy.
        """
        try:
            await self.init_session()

            # Try to get token address mapping first
            token_address = await self._get_token_address_mapping(token_symbol)

            # Fetch from multiple sources concurrently
            tasks = []
            sources_to_try = []

            for source in self.free_endpoints:
                if self._check_rate_limit(source):
                    tasks.append(self._fetch_from_source(source, token_symbol, token_address, days_back))
                    sources_to_try.append(source)

            if not tasks:
                logger.warning("All sources rate limited, trying anyway...")
                for source in self.free_endpoints:
                    tasks.append(self._fetch_from_source(source, token_symbol, token_address, days_back))
                    sources_to_try.append(source)

            # Execute all requests
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results
            valid_data = []
            source_errors = {}

            for i, result in enumerate(results):
                source = sources_to_try[i]
                if isinstance(result, Exception):
                    source_errors[source] = str(result)
                    logger.warning(f"Error from {source}: {result}")
                elif result:
                    valid_data.append((source, result))
                    logger.info(f"✅ Got data from {source} for {token_symbol}")

            if not valid_data:
                return {
                    'success': False,
                    'error': 'No data from any source',
                    'sources_tried': sources_to_try,
                    'source_errors': source_errors
                }

            # Combine and validate data
            combined_data = self._combine_and_validate_data(valid_data, token_symbol)

            return {
                'success': True,
                'token_symbol': token_symbol,
                'data_sources': [source for source, _ in valid_data],
                'combined_data': combined_data,
                'sources_tried': sources_to_try,
                'source_errors': source_errors,
                'timestamp': datetime.now(timezone.utc).isoformat()
            }

        except Exception as e:
            logger.error(f"Error in multi-source fetch for {token_symbol}: {e}")
            return {
                'success': False,
                'error': str(e),
                'token_symbol': token_symbol
            }

    async def _get_token_address_mapping(self, token_symbol: str) -> Optional[str]:
        """Get token address mapping for better API queries."""
        try:
            # Try CoinGecko first for token info
            if self._check_rate_limit('coingecko'):
                async with self.session.get(
                    f"https://api.coingecko.com/api/v3/coins/{token_symbol.lower()}"
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        if 'id' in data:
                            return data['id']
        except:
            pass
        return None

    async def _fetch_from_source(self, source: str, token_symbol: str, token_address: str, days_back: int) -> Optional[Dict]:
        """Fetch data from a specific source."""
        try:
            self._increment_request_count(source)

            if source == 'coingecko':
                return await self._fetch_coingecko(token_symbol, days_back)
            elif source == 'cryptocompare':
                return await self._fetch_cryptocompare(token_symbol, days_back)
            elif source == 'binance':
                return await self._fetch_binance(token_symbol, days_back)
            elif source == 'kucoin':
                return await self._fetch_kucoin(token_symbol, days_back)
            elif source == 'gateio':
                return await self._fetch_gateio(token_symbol, days_back)

        except Exception as e:
            logger.error(f"Error fetching from {source}: {e}")
            return None

    async def _fetch_coingecko(self, token_symbol: str, days_back: int) -> Optional[Dict]:
        """Fetch from CoinGecko free API."""
        try:
            # Get coin ID first
            async with self.session.get(
                f"https://api.coingecko.com/api/v3/coins/{token_symbol.lower()}"
            ) as response:
                if response.status != 200:
                    return None
                coin_data = await response.json()

            coin_id = coin_data.get('id')
            if not coin_id:
                return None

            # Get historical data
            end_time = int(datetime.now(timezone.utc).timestamp())
            start_time = int((datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp())

            async with self.session.get(
                f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart/range",
                params={'vs_currency': 'usd', 'from': start_time, 'to': end_time}
            ) as response:
                if response.status != 200:
                    return None
                data = await response.json()

            prices = data.get('prices', [])
            volumes = data.get('market_caps', [])

            if not prices:
                return None

            # Convert to OHLCV format
            ohlcv_data = []
            for i, (timestamp, price) in enumerate(prices):
                volume = volumes[i][1] if i < len(volumes) else 0
                # Since CoinGecko doesn't provide OHLC, we'll use price for all
                ohlcv_data.append([timestamp, price, price, price, price, volume])

            return {
                'source': 'coingecko',
                'data': ohlcv_data,
                'token_symbol': token_symbol,
                'total_points': len(ohlcv_data)
            }

        except Exception as e:
            logger.error(f"CoinGecko fetch error: {e}")
            return None

    async def _fetch_cryptocompare(self, token_symbol: str, days_back: int) -> Optional[Dict]:
        """Fetch from CryptoCompare free API."""
        try:
            # Map symbol to CryptoCompare format
            symbol_mapping = {
                'SOL': 'SOL', 'ETH': 'ETH', 'BTC': 'BTC', 'ADA': 'ADA',
                'DOT': 'DOT', 'AVAX': 'AVAX', 'MATIC': 'MATIC', 'LINK': 'LINK'
            }

            cc_symbol = symbol_mapping.get(token_symbol.upper(), token_symbol.upper())

            # Get historical daily data
            async with self.session.get(
                f"https://min-api.cryptocompare.com/data/v2/histoday",
                params={
                    'fsym': cc_symbol,
                    'tsym': 'USD',
                    'limit': days_back,
                    'aggregate': 1
                }
            ) as response:
                if response.status != 200:
                    return None
                data = await response.json()

            if data.get('Response') != 'Success':
                return None

            hist_data = data.get('Data', {}).get('Data', [])
            if not hist_data:
                return None

            # Convert to OHLCV format
            ohlcv_data = []
            for entry in hist_data:
                timestamp = entry['time'] * 1000  # Convert to milliseconds
                price = entry['close']
                volume = entry.get('volumeto', 0)
                ohlcv_data.append([timestamp, price, price, price, price, volume])

            return {
                'source': 'cryptocompare',
                'data': ohlcv_data,
                'token_symbol': token_symbol,
                'total_points': len(ohlcv_data)
            }

        except Exception as e:
            logger.error(f"CryptoCompare fetch error: {e}")
            return None

    async def _fetch_binance(self, token_symbol: str, days_back: int) -> Optional[Dict]:
        """Fetch from Binance free API."""
        try:
            # Map to Binance symbol format
            symbol_mapping = {
                'SOL': 'SOLUSDT', 'ETH': 'ETHUSDT', 'BTC': 'BTCUSDT',
                'ADA': 'ADAUSDT', 'DOT': 'DOTUSDT', 'AVAX': 'AVAXUSDT'
            }

            binance_symbol = symbol_mapping.get(token_symbol.upper(), f"{token_symbol.upper()}USDT")

            # Get klines data (candlestick)
            end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
            start_time = int((datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp() * 1000)

            async with self.session.get(
                "https://api.binance.com/api/v3/klines",
                params={
                    'symbol': binance_symbol,
                    'interval': '1d',
                    'startTime': start_time,
                    'endTime': end_time,
                    'limit': 1000
                }
            ) as response:
                if response.status != 200:
                    return None
                klines = await response.json()

            if not klines:
                return None

            # Convert klines to OHLCV format
            ohlcv_data = []
            for kline in klines:
                # kline format: [open_time, open, high, low, close, volume, ...]
                timestamp = kline[0]
                open_price = float(kline[1])
                high_price = float(kline[2])
                low_price = float(kline[3])
                close_price = float(kline[4])
                volume = float(kline[5])

                ohlcv_data.append([timestamp, open_price, high_price, low_price, close_price, volume])

            return {
                'source': 'binance',
                'data': ohlcv_data,
                'token_symbol': token_symbol,
                'total_points': len(ohlcv_data)
            }

        except Exception as e:
            logger.error(f"Binance fetch error: {e}")
            return None

    async def _fetch_kucoin(self, token_symbol: str, days_back: int) -> Optional[Dict]:
        """Fetch from KuCoin free API."""
        try:
            # Map to KuCoin symbol format
            symbol_mapping = {
                'SOL': 'SOL-USDT', 'ETH': 'ETH-USDT', 'BTC': 'BTC-USDT',
                'ADA': 'ADA-USDT', 'DOT': 'DOT-USDT', 'AVAX': 'AVAX-USDT'
            }

            kucoin_symbol = symbol_mapping.get(token_symbol.upper(), f"{token_symbol.upper()}-USDT")

            # Get klines data
            end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
            start_time = int((datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp() * 1000)

            async with self.session.get(
                "https://api.kucoin.com/api/v1/market/candles",
                params={
                    'type': '1day',
                    'symbol': kucoin_symbol,
                    'startAt': int(start_time / 1000),
                    'endAt': int(end_time / 1000)
                }
            ) as response:
                if response.status != 200:
                    return None
                data = await response.json()

            if not data.get('success', False):
                return None

            candles = data.get('data', [])
            if not candles:
                return None

            # Convert candles to OHLCV format
            ohlcv_data = []
            for candle in candles:
                # candle format: [time, open, close, high, low, volume, turnover]
                timestamp = int(candle[0]) * 1000
                open_price = float(candle[1])
                close_price = float(candle[2])
                high_price = float(candle[3])
                low_price = float(candle[4])
                volume = float(candle[5])

                ohlcv_data.append([timestamp, open_price, high_price, low_price, close_price, volume])

            return {
                'source': 'kucoin',
                'data': ohlcv_data,
                'token_symbol': token_symbol,
                'total_points': len(ohlcv_data)
            }

        except Exception as e:
            logger.error(f"KuCoin fetch error: {e}")
            return None

    async def _fetch_gateio(self, token_symbol: str, days_back: int) -> Optional[Dict]:
        """Fetch from Gate.io free API."""
        try:
            # Map to Gate.io symbol format
            symbol_mapping = {
                'SOL': 'SOL_USDT', 'ETH': 'ETH_USDT', 'BTC': 'BTC_USDT',
                'ADA': 'ADA_USDT', 'DOT': 'DOT_USDT', 'AVAX': 'AVAX_USDT'
            }

            gate_symbol = symbol_mapping.get(token_symbol.upper(), f"{token_symbol.upper()}_USDT")

            # Get candlestick data
            end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
            start_time = int((datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp() * 1000)

            async with self.session.get(
                "https://api.gateio.ws/api/v4/spot/candlesticks",
                params={
                    'currency_pair': gate_symbol,
                    'interval': '1d',
                    'from': int(start_time / 1000),
                    'to': int(end_time / 1000),
                    'limit': 1000
                }
            ) as response:
                if response.status != 200:
                    return None
                candles = await response.json()

            if not candles:
                return None

            # Convert candles to OHLCV format
            ohlcv_data = []
            for candle in candles:
                # candle format: [timestamp, volume, close, high, low, open]
                timestamp = int(candle[0]) * 1000
                open_price = float(candle[5])
                high_price = float(candle[3])
                low_price = float(candle[4])
                close_price = float(candle[2])
                volume = float(candle[1])

                ohlcv_data.append([timestamp, open_price, high_price, low_price, close_price, volume])

            return {
                'source': 'gateio',
                'data': ohlcv_data,
                'token_symbol': token_symbol,
                'total_points': len(ohlcv_data)
            }

        except Exception as e:
            logger.error(f"Gate.io fetch error: {e}")
            return None

    def _combine_and_validate_data(self, valid_data: List[Tuple[str, Dict]], token_symbol: str) -> Dict[str, Any]:
        """Combine data from multiple sources and validate for accuracy."""
        try:
            if not valid_data:
                return {'error': 'No valid data to combine'}

            # Group data by timestamp (rounded to nearest hour)
            combined_prices = {}
            source_weights = {
                'coingecko': 0.3,      # High quality but rate limited
                'binance': 0.25,       # Very reliable exchange data
                'kucoin': 0.15,        # Good exchange data
                'gateio': 0.15,        # Good exchange data
                'cryptocompare': 0.15  # Aggregated data
            }

            for source, data in valid_data:
                weight = source_weights.get(source, 0.1)
                ohlcv_list = data.get('data', [])

                for entry in ohlcv_list:
                    timestamp = entry[0]
                    # Round to nearest hour for combining
                    rounded_timestamp = (timestamp // (1000 * 3600)) * (1000 * 3600)

                    if rounded_timestamp not in combined_prices:
                        combined_prices[rounded_timestamp] = {
                            'timestamp': rounded_timestamp,
                            'prices': [],
                            'volumes': [],
                            'sources': []
                        }

                    combined_prices[rounded_timestamp]['prices'].append((entry[4], weight))  # Close price
                    combined_prices[rounded_timestamp]['volumes'].append((entry[5], weight))  # Volume
                    combined_prices[rounded_timestamp]['sources'].append(source)

            # Calculate weighted average prices
            final_data = []
            for timestamp, data in combined_prices.items():
                if len(data['prices']) >= 2:  # At least 2 sources for validation
                    # Weighted average price
                    total_weight = sum(weight for _, weight in data['prices'])
                    weighted_price = sum(price * weight for price, weight in data['prices']) / total_weight

                    # Weighted average volume
                    total_vol_weight = sum(weight for _, weight in data['volumes'])
                    weighted_volume = sum(vol * weight for vol, weight in data['volumes']) / total_vol_weight

                    # Use weighted price for OHLC (since we don't have separate OHLC from all sources)
                    final_data.append([
                        timestamp,
                        weighted_price,  # open
                        weighted_price,  # high
                        weighted_price,  # low
                        weighted_price,  # close
                        weighted_volume  # volume
                    ])

            # Sort by timestamp
            final_data.sort(key=lambda x: x[0])

            return {
                'ohlcv_list': final_data,
                'total_sources': len(valid_data),
                'total_points': len(final_data),
                'sources_used': list(set(source for source, _ in valid_data)),
                'validation_method': 'weighted_average'
            }

        except Exception as e:
            logger.error(f"Error combining data: {e}")
            # Return data from the most reliable source as fallback
            for source, data in valid_data:
                if source in ['binance', 'coingecko']:
                    return data.get('data', {'error': 'No data available'})

            # Last resort: return first available data
            if valid_data:
                return valid_data[0][1].get('data', {'error': 'No data available'})

            return {'error': 'No data to combine'}


# Singleton instance
multi_source_fetcher = MultiSourceDataFetcher()