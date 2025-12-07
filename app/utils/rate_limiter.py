"""
Rate Limiting System for Crypto Analyzer Pro
Implements API quotas and rate limiting for external services
"""
import asyncio
import time
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, Tuple
import logging
from collections import defaultdict, deque
import json
from pathlib import Path

logger = logging.getLogger(__name__)

class RateLimitExceeded(Exception):
    """Exception raised when rate limit is exceeded"""
    pass

class APIRateLimiter:
    def __init__(self):
        self.limits = {
            'coingecko': {'requests_per_minute': 50, 'requests_per_hour': 1000},
            'binance': {'requests_per_minute': 1200, 'requests_per_second': 10},
            'kucoin': {'requests_per_minute': 200, 'requests_per_second': 5},
            'dexscreener': {'requests_per_minute': 100, 'requests_per_second': 2},
            'cryptocompare': {'requests_per_minute': 100, 'requests_per_second': 2},
            'gateio': {'requests_per_minute': 100, 'requests_per_second': 2},
            'twitter': {'requests_per_minute': 75, 'requests_per_hour': 300},
            'telegram': {'requests_per_minute': 30, 'requests_per_hour': 100},
        }

        # In-memory storage for rate limiting
        self.request_history: Dict[str, deque] = defaultdict(deque)
        self.quota_usage: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        # Persistent storage
        self.quota_file = Path('api_quotas.json')
        self._load_quotas()

        # Cleanup interval
        self.cleanup_interval = 300  # 5 minutes
        self.last_cleanup = time.time()

    def _load_quotas(self):
        """Load quota usage from file"""
        if self.quota_file.exists():
            try:
                with open(self.quota_file, 'r') as f:
                    data = json.load(f)
                    self.quota_usage.update(data)
            except Exception as e:
                logger.error(f"Error loading quotas: {e}")

    def _save_quotas(self):
        """Save quota usage to file"""
        try:
            with open(self.quota_file, 'w') as f:
                json.dump(dict(self.quota_usage), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving quotas: {e}")

    def _cleanup_old_requests(self):
        """Clean up old request history"""
        current_time = time.time()
        cutoff_time = current_time - 3600  # Keep last hour

        for api_name in self.request_history:
            while self.request_history[api_name] and self.request_history[api_name][0] < cutoff_time:
                self.request_history[api_name].popleft()

        # Update quota usage
        for api_name in self.quota_usage:
            for period in self.quota_usage[api_name]:
                if current_time - self.quota_usage[api_name][period] > 3600:
                    self.quota_usage[api_name][period] = 0

        self.last_cleanup = current_time
        self._save_quotas()

    async def check_rate_limit(self, api_name: str, endpoint: str = "") -> bool:
        """
        Check if request is within rate limits
        Returns True if request can proceed, False if rate limited
        """
        if api_name not in self.limits:
            logger.warning(f"Unknown API: {api_name}")
            return True

        current_time = time.time()

        # Cleanup old requests if needed
        if current_time - self.last_cleanup > self.cleanup_interval:
            self._cleanup_old_requests()

        limits = self.limits[api_name]

        # Check per-second limits
        if 'requests_per_second' in limits:
            recent_requests = [req for req in self.request_history[api_name]
                             if current_time - req < 1]
            if len(recent_requests) >= limits['requests_per_second']:
                logger.warning(f"Rate limit exceeded for {api_name}: {len(recent_requests)}/sec")
                return False

        # Check per-minute limits
        if 'requests_per_minute' in limits:
            recent_requests = [req for req in self.request_history[api_name]
                             if current_time - req < 60]
            if len(recent_requests) >= limits['requests_per_minute']:
                logger.warning(f"Rate limit exceeded for {api_name}: {len(recent_requests)}/min")
                return False

        # Check per-hour limits
        if 'requests_per_hour' in limits:
            recent_requests = [req for req in self.request_history[api_name]
                             if current_time - req < 3600]
            if len(recent_requests) >= limits['requests_per_hour']:
                logger.warning(f"Rate limit exceeded for {api_name}: {len(recent_requests)}/hour")
                return False

        return True

    async def record_request(self, api_name: str, endpoint: str = "", success: bool = True):
        """Record a request for rate limiting"""
        current_time = time.time()

        # Record request timestamp
        self.request_history[api_name].append(current_time)

        # Update quota usage
        if api_name not in self.quota_usage:
            self.quota_usage[api_name] = defaultdict(int)

        # Update daily quota
        today = datetime.now().strftime('%Y-%m-%d')
        self.quota_usage[api_name][today] += 1

        # Log request
        status = "SUCCESS" if success else "FAILED"
        logger.debug(f"API Request: {api_name}/{endpoint} - {status}")

        # Save quotas periodically
        if len(self.quota_usage) % 10 == 0:
            self._save_quotas()

    async def get_quota_status(self, api_name: str) -> Dict[str, Any]:
        """Get quota status for an API"""
        if api_name not in self.limits:
            return {'error': 'Unknown API'}

        current_time = time.time()
        limits = self.limits[api_name]

        # Calculate current usage
        recent_requests = {
            'per_second': len([req for req in self.request_history[api_name]
                             if current_time - req < 1]),
            'per_minute': len([req for req in self.request_history[api_name]
                             if current_time - req < 60]),
            'per_hour': len([req for req in self.request_history[api_name]
                           if current_time - req < 3600])
        }

        # Get daily quota
        today = datetime.now().strftime('%Y-%m-%d')
        daily_usage = self.quota_usage[api_name].get(today, 0)

        return {
            'api_name': api_name,
            'limits': limits,
            'current_usage': recent_requests,
            'daily_usage': daily_usage,
            'daily_limit': limits.get('requests_per_day', 'unlimited'),
            'can_make_request': await self.check_rate_limit(api_name)
        }

    async def get_all_quotas(self) -> Dict[str, Any]:
        """Get quota status for all APIs"""
        current_time = time.time()

        quotas = {}
        for api_name in self.limits:
            quotas[api_name] = await self.get_quota_status(api_name)

        # Add summary
        total_requests_today = sum(
            usage.get(datetime.now().strftime('%Y-%m-%d'), 0)
            for usage in self.quota_usage.values()
        )

        return {
            'quotas': quotas,
            'summary': {
                'total_apis': len(self.limits),
                'total_requests_today': total_requests_today,
                'last_updated': datetime.now().isoformat()
            }
        }

    async def reset_quota(self, api_name: str):
        """Reset quota for a specific API (admin function)"""
        if api_name in self.request_history:
            self.request_history[api_name].clear()

        if api_name in self.quota_usage:
            self.quota_usage[api_name].clear()

        logger.info(f"Quota reset for {api_name}")
        self._save_quotas()

    async def set_custom_limit(self, api_name: str, limit_type: str, value: int):
        """Set custom rate limit for an API"""
        if api_name not in self.limits:
            self.limits[api_name] = {}

        self.limits[api_name][limit_type] = value
        logger.info(f"Custom limit set for {api_name}: {limit_type}={value}")

class RequestThrottler:
    """Handles request throttling with exponential backoff"""

    def __init__(self):
        self.backoff_times: Dict[str, float] = {}
        self.base_backoff = 1.0  # seconds
        self.max_backoff = 300.0  # 5 minutes

    async def throttle_request(self, api_name: str, retry_count: int = 0):
        """Throttle request with exponential backoff"""
        if api_name in self.backoff_times:
            backoff_time = self.backoff_times[api_name]
            if time.time() < backoff_time:
                wait_time = backoff_time - time.time()
                logger.info(f"Throttling {api_name} for {wait_time:.2f} seconds")
                await asyncio.sleep(wait_time)

    async def record_failure(self, api_name: str):
        """Record API failure and increase backoff time"""
        current_backoff = self.backoff_times.get(api_name, self.base_backoff)
        new_backoff = min(current_backoff * 2, self.max_backoff)
        self.backoff_times[api_name] = time.time() + new_backoff

        logger.warning(f"Increased backoff for {api_name} to {new_backoff} seconds")

    async def record_success(self, api_name: str):
        """Record API success and reset backoff"""
        if api_name in self.backoff_times:
            del self.backoff_times[api_name]
            logger.info(f"Reset backoff for {api_name}")

# Global instances
rate_limiter = APIRateLimiter()
request_throttler = RequestThrottler()

async def check_and_record_request(api_name: str, endpoint: str = "") -> bool:
    """Check rate limit and record request"""
    if not await rate_limiter.check_rate_limit(api_name, endpoint):
        raise RateLimitExceeded(f"Rate limit exceeded for {api_name}")

    await rate_limiter.record_request(api_name, endpoint, success=True)
    return True

def get_rate_limit_metrics() -> Dict[str, Any]:
    """Get rate limiting metrics for monitoring"""
    return {
        'rate_limiter_apis_tracked': len(rate_limiter.limits),
        'rate_limiter_total_requests_today': sum(
            usage.get(datetime.now().strftime('%Y-%m-%d'), 0)
            for usage in rate_limiter.quota_usage.values()
        ),
        'rate_limiter_active_backoffs': len(request_throttler.backoff_times),
        'rate_limiter_quota_file_size': rate_limiter.quota_file.stat().st_size if rate_limiter.quota_file.exists() else 0
    }