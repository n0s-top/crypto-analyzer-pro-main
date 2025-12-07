# cache.py
import redis
import json
from typing import Any, Optional
import logging
from functools import wraps
from decimal import Decimal
import base64
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class EnhancedJSONEncoder(json.JSONEncoder):
    """Encoder để serialize Decimal và bytes"""
    def default(self, obj):
        if isinstance(obj, Decimal):
            return float(obj)  # hoặc str(obj) nếu muốn giữ độ chính xác tuyệt đối
        if isinstance(obj, bytes):
            return base64.b64encode(obj).decode("utf-8")
        return super().default(obj)

class RedisCache:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Khởi tạo Redis connection"""
        config = ConfigManager()
        redis_host = config.get('redis.host', 'localhost')
        redis_port = config.get('redis.port', 6379)
        redis_db = config.get('redis.db', 0)
        
        try:
            self.redis = redis.Redis(
                host=redis_host,
                port=redis_port,
                db=redis_db,
                decode_responses=True
            )
            self.redis.ping()
            # logger.info(f"Redis connected successfully to {redis_host}:{redis_port}")
        except Exception as e:
            # logger.warning(f"Redis connection failed: {e}. Using in-memory cache")
            pass
            self.redis = None
            self.memory_cache = {}
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        try:
            if self.redis:
                value = self.redis.get(key)
                return json.loads(value) if value else None
            else:
                return self.memory_cache.get(key)
        except Exception as e:
            # logger.error(f"Cache get error: {e}")
            return None
    
    def set(self, key: str, value: Any, ttl: int = 300):
        """Set value to cache with TTL"""
        try:
            if self.redis:
                self.redis.setex(key, ttl, json.dumps(value, cls=EnhancedJSONEncoder))
            else:
                self.memory_cache[key] = value
        except Exception as e:
            # logger.error(f"Cache set error: {e}")
            pass
    
    def delete(self, key: str):
        """Delete key from cache"""
        try:
            if self.redis:
                self.redis.delete(key)
            else:
                self.memory_cache.pop(key, None)
        except Exception as e:
            # logger.error(f"Cache delete error: {e}")
            pass

def cached(ttl: int = 300):
    """Decorator for caching function results"""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            cache = RedisCache()
            cache_key = f"{func.__name__}:{str(args)}:{str(kwargs)}"
            
            cached_result = cache.get(cache_key)
            if cached_result is not None:
                # logger.debug(f"Cache hit for {cache_key}")
                return cached_result
    
            result = await func(*args, **kwargs)
            cache.set(cache_key, result, ttl)
            # logger.debug(f"Cache set for {cache_key}")
            return result
        return wrapper
    return decorator
