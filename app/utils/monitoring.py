import time
from prometheus_client import start_http_server, Counter, Gauge, Histogram
import logging
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

# Prometheus metrics
ANALYSIS_REQUESTS = Counter('analysis_requests_total', 'Total analysis requests', ['pool_address'])
ANALYSIS_ERRORS = Counter('analysis_errors_total', 'Total analysis errors', ['error_type'])
ANALYSIS_DURATION = Histogram('analysis_duration_seconds', 'Analysis duration in seconds')
POOL_SCORE = Gauge('pool_score', 'Pool analysis score', ['pool_address'])
PRICE_CHANGE = Gauge('price_change_24h', '24h price change percentage', ['pool_address'])
VOLUME_RATIO = Gauge('volume_ratio', 'Volume ratio compared to average', ['pool_address'])

def start_monitoring_server(port: int = 8000):
    """Start Prometheus monitoring server"""
    try:
        start_http_server(port)
        logger.info(f"Prometheus metrics server started on port {port}")
    except Exception as e:
        logger.warning(f"Failed to start metrics server: {e}")

def track_analysis(func):
    """Decorator to track analysis metrics"""
    async def wrapper(*args, **kwargs):
        start_time = time.time()
        ANALYSIS_REQUESTS.labels(pool_address=kwargs.get('pool_address', 'unknown')).inc()
        
        try:
            result = await func(*args, **kwargs)
            duration = time.time() - start_time
            ANALYSIS_DURATION.observe(duration)
            
            # Update metrics if analysis was successful
            if result and result.get('success'):
                pool_address = result.get('pool_address', 'unknown')
                score = result.get('signal_strength', {}).get('strength', 0)
                price_change = result.get('pool_info', {}).get('price_change_24h', 0)
                volume_ratio = result.get('signal_strength', {}).get('volume_ratio', 0)
                
                POOL_SCORE.labels(pool_address=pool_address).set(score)
                PRICE_CHANGE.labels(pool_address=pool_address).set(price_change)
                VOLUME_RATIO.labels(pool_address=pool_address).set(volume_ratio)
            
            return result
            
        except Exception as e:
            ANALYSIS_ERRORS.labels(error_type=type(e).__name__).inc()
            duration = time.time() - start_time
            ANALYSIS_DURATION.observe(duration)
            raise e
    
    return wrapper