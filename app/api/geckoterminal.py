#!/usr/bin/env python3
"""
GeckoTerminal API Client - Global session version
Fix 'session closed' bằng global session duy nhất (re-use cho mọi request).
Ưu điểm: không bị connector closed, cho phép caching, retry.
Best practices: TTL cache, granular timeout, exponential backoff, validate address.
"""

import asyncio
from typing import Dict, Any, Optional
import aiohttp
from aiohttp import ClientSession, ClientTimeout, ClientError, ClientResponseError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging
import re

from app.utils.cache import cached
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class GeckoTerminalClient:
    _instance = None
    _session: Optional[ClientSession] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    async def init_session(self):
        """Khởi tạo session global (gọi 1 lần khi app start)."""
        if self._session is None or self._session.closed:
            timeout = ClientTimeout(total=30, connect=10, sock_read=20)
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json"
            }
            api_key = ConfigManager().get("gecko_api_key")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            self._session = ClientSession(
                base_url="https://api.geckoterminal.com/api/v2/",
                timeout=timeout,
                headers=headers,
                connector=aiohttp.TCPConnector(limit=50, limit_per_host=10, ttl_dns_cache=300)
            )
            logger.info("🔗 Global GeckoTerminal session created")

    async def close(self):
        """Đóng session khi app shutdown."""
        if self._session and not self._session.closed:
            await self._session.close()
            logger.info("🔒 Global GeckoTerminal session closed")

    def _validate_pool_address(self, pool_address: str) -> bool:
        """Validate Solana address (base58, 32-44 chars)."""
        if not pool_address or not 32 <= len(pool_address) <= 44:
            return False
        if re.match(r'^[1-9A-HJ-NP-Za-km-z]{32,44}$', pool_address):
            return True
        logger.warning(f"Invalid pool address: {pool_address}")
        return False

    @cached(ttl=60)
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ClientError, asyncio.TimeoutError))
    )
    async def get_pool_info(self, pool_address: str) -> Optional[Dict[str, Any]]:
        """Get pool info."""
        if not self._validate_pool_address(pool_address):
            return None
        if not self._session or self._session.closed:
            await self.init_session()

        endpoint = f"networks/solana/pools/{pool_address}"
        try:
            async with self._session.get(endpoint) as response:
                if response.status == 429:
                    logger.warning(f"Rate limit for {pool_address}")
                    raise ClientResponseError(response.request_info, response.history, status=429)

                response.raise_for_status()
                data = await response.json()
                if "data" not in data or not data["data"].get("attributes"):
                    logger.error(f"Invalid structure for {pool_address}")
                    return None
                logger.info(f"📊 Fetched pool info for {pool_address}")
                return data
        except ClientResponseError as e:
            logger.error(f"HTTP {e.status} for pool info: {e}")
            return None
        except (ClientError, asyncio.TimeoutError) as e:
            logger.error(f"Client/Timeout for pool info: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected pool info error: {e}")
            return None

    @cached(ttl=300)
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ClientError, asyncio.TimeoutError))
    )
    async def get_ohlcv(self, pool_address: str, timeframe: str = "15m", limit: int = 1000) -> Optional[Dict[str, Any]]:
        """Get OHLCV data."""
        if not self._validate_pool_address(pool_address):
            return None
        if not self._session or self._session.closed:
            await self.init_session()

        limit = min(limit, 10000)
        granularity_map = {"1m": "minute", "5m": "minute", "15m": "minute", "1h": "hour", "4h": "hour", "1d": "day"}
        aggregate_map = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
        granularity = granularity_map.get(timeframe, "minute")
        aggregate = aggregate_map.get(timeframe, 15)

        endpoint = f"networks/solana/pools/{pool_address}/ohlcv/{granularity}"
        params = {"aggregate": aggregate, "limit": limit}

        try:
            async with self._session.get(endpoint, params=params) as response:
                if response.status == 429:
                    logger.warning(f"Rate limit for OHLCV {pool_address}")
                    raise ClientResponseError(response.request_info, response.history, status=429)

                response.raise_for_status()
                data = await response.json()
                logger.info(f"📈 Fetched {limit} OHLCV for {pool_address} ({timeframe})")
                return data
        except ClientResponseError as e:
            logger.error(f"HTTP {e.status} for OHLCV: {e}")
            return None
        except (ClientError, asyncio.TimeoutError) as e:
            logger.error(f"Client/Timeout for OHLCV: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected OHLCV error: {e}")
            return None


# Singleton instance
gecko_client = GeckoTerminalClient()
