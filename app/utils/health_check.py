"""
Health Check System for Crypto Analyzer Pro
Provides comprehensive health monitoring and alerting capabilities
"""
import asyncio
import psutil
import socket
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import logging
import json
from pathlib import Path

import requests

# FastAPI import with fallback
try:
    from fastapi import HTTPException  # type: ignore
except ImportError:
    # Fallback for when FastAPI is not available
    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: str):
            self.status_code = status_code
            self.detail = detail
            super().__init__(detail)

logger = logging.getLogger(__name__)

class HealthChecker:
    def __init__(self):
        self.start_time = datetime.now()
        self.check_interval = 30  # seconds
        self.alert_thresholds = {
            'cpu_usage': 80,  # percent
            'memory_usage': 85,  # percent
            'disk_usage': 90,  # percent
            'api_response_time': 5,  # seconds
            'error_rate': 10,  # percent
        }
        self.alert_history: List[Dict[str, Any]] = []

    def get_system_health(self) -> Dict[str, Any]:
        """Get comprehensive system health status"""
        try:
            # System metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')

            # Process metrics
            process = psutil.Process()
            process_memory = process.memory_info()
            process_cpu = process.cpu_percent()

            # Network metrics
            network = psutil.net_io_counters()

            health_status = {
                'timestamp': datetime.now().isoformat(),
                'uptime': str(datetime.now() - self.start_time),
                'system': {
                    'cpu_usage_percent': cpu_percent,
                    'memory_usage_percent': memory.percent,
                    'memory_used_mb': memory.used / 1024 / 1024,
                    'memory_available_mb': memory.available / 1024 / 1024,
                    'disk_usage_percent': disk.percent,
                    'disk_used_gb': disk.used / 1024 / 1024 / 1024,
                    'disk_free_gb': disk.free / 1024 / 1024 / 1024,
                },
                'process': {
                    'cpu_usage_percent': process_cpu,
                    'memory_rss_mb': process_memory.rss / 1024 / 1024,
                    'memory_vms_mb': process_memory.vms / 1024 / 1024,
                    'threads': process.num_threads(),
                    'connections': len(process.connections()),
                },
                'network': {
                    'bytes_sent_mb': network.bytes_sent / 1024 / 1024,
                    'bytes_recv_mb': network.bytes_recv / 1024 / 1024,
                    'packets_sent': network.packets_sent,
                    'packets_recv': network.packets_recv,
                },
                'status': self._evaluate_health_status(cpu_percent, memory.percent, disk.percent)
            }

            return health_status

        except Exception as e:
            logger.error(f"Error getting system health: {e}")
            return {
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'status': 'error'
            }

    def _evaluate_health_status(self, cpu: float, memory: float, disk: float) -> str:
        """Evaluate overall health status based on metrics"""
        if cpu > self.alert_thresholds['cpu_usage'] or \
           memory > self.alert_thresholds['memory_usage'] or \
           disk > self.alert_thresholds['disk_usage']:
            return 'warning'
        return 'healthy'

    async def check_api_endpoints(self) -> Dict[str, Any]:
        """Check health of external API endpoints"""
        endpoints = [
            'https://api.coingecko.com/api/v3/ping',
            'https://api.binance.com/api/v3/ping',
            'https://api.kucoin.com/api/v1/timestamp',
            'https://api.dexscreener.com/latest/dex/tokens',
        ]

        results = {}
        for endpoint in endpoints:
            try:
                start_time = time.time()
                response = requests.get(endpoint, timeout=10)
                response_time = time.time() - start_time

                results[endpoint] = {
                    'status': 'healthy' if response.status_code == 200 else 'error',
                    'response_time': response_time,
                    'status_code': response.status_code
                }

                if response_time > self.alert_thresholds['api_response_time']:
                    self._create_alert('api_response_time', endpoint, response_time)

            except Exception as e:
                results[endpoint] = {
                    'status': 'error',
                    'error': str(e)
                }
                self._create_alert('api_error', endpoint, str(e))

        return results

    def check_database_connection(self) -> Dict[str, Any]:
        """Check database connectivity"""
        try:
            # This would check actual database connection
            # For now, return mock data
            return {
                'status': 'healthy',
                'connection_pool': 'active',
                'active_connections': 5,
                'last_check': datetime.now().isoformat()
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }

    def check_model_performance(self) -> Dict[str, Any]:
        """Check ML model performance metrics"""
        try:
            model_files = [
                Path('app/models/pump_dump_model.pkl'),
                Path('app/models/scaler.pkl')
            ]

            model_status = {}
            for model_file in model_files:
                if model_file.exists():
                    stat = model_file.stat()
                    model_status[model_file.name] = {
                        'exists': True,
                        'size_mb': stat.st_size / 1024 / 1024,
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat()
                    }
                else:
                    model_status[model_file.name] = {
                        'exists': False,
                        'error': 'File not found'
                    }

            return {
                'status': 'healthy' if all(m.get('exists', False) for m in model_status.values()) else 'error',
                'models': model_status
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }

    def _create_alert(self, alert_type: str, component: str, details: Any):
        """Create and store an alert"""
        alert = {
            'timestamp': datetime.now().isoformat(),
            'type': alert_type,
            'component': component,
            'details': details,
            'severity': self._get_alert_severity(alert_type)
        }

        self.alert_history.append(alert)

        # Keep only last 100 alerts
        if len(self.alert_history) > 100:
            self.alert_history = self.alert_history[-100:]

        logger.warning(f"Alert created: {alert}")

    def _get_alert_severity(self, alert_type: str) -> str:
        """Get severity level for alert type"""
        severity_map = {
            'api_response_time': 'warning',
            'api_error': 'error',
            'cpu_usage': 'warning',
            'memory_usage': 'warning',
            'disk_usage': 'error',
            'model_error': 'error'
        }
        return severity_map.get(alert_type, 'warning')

    def get_alerts(self, since: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Get alerts since specified time"""
        if since:
            return [alert for alert in self.alert_history if datetime.fromisoformat(alert['timestamp']) > since]
        return self.alert_history

    async def comprehensive_health_check(self) -> Dict[str, Any]:
        """Run comprehensive health check"""
        system_health = self.get_system_health()
        api_health = await self.check_api_endpoints()
        db_health = self.check_database_connection()
        model_health = self.check_model_performance()

        overall_status = 'healthy'
        if (system_health.get('status') != 'healthy' or
            db_health.get('status') != 'healthy' or
            model_health.get('status') != 'healthy' or
            any(api.get('status') != 'healthy' for api in api_health.values())):
            overall_status = 'warning'

        return {
            'timestamp': datetime.now().isoformat(),
            'overall_status': overall_status,
            'system': system_health,
            'apis': api_health,
            'database': db_health,
            'models': model_health,
            'alerts': self.get_alerts(datetime.now() - timedelta(hours=1))
        }

# Global health checker instance
health_checker = HealthChecker()

async def get_health_status() -> Dict[str, Any]:
    """Get health status for API endpoint"""
    return await health_checker.comprehensive_health_check()

def get_metrics() -> Dict[str, Any]:
    """Get metrics for Prometheus"""
    health = health_checker.get_system_health()

    metrics = {
        'crypto_analyzer_uptime_seconds': (datetime.now() - health_checker.start_time).total_seconds(),
        'crypto_analyzer_cpu_usage_percent': health['system']['cpu_usage_percent'],
        'crypto_analyzer_memory_usage_percent': health['system']['memory_usage_percent'],
        'crypto_analyzer_memory_used_mb': health['system']['memory_used_mb'],
        'crypto_analyzer_disk_usage_percent': health['system']['disk_usage_percent'],
        'crypto_analyzer_process_cpu_percent': health['process']['cpu_usage_percent'],
        'crypto_analyzer_process_memory_mb': health['process']['memory_rss_mb'],
        'crypto_analyzer_active_connections': health['process']['connections'],
        'crypto_analyzer_health_status': 1 if health['status'] == 'healthy' else 0,
        'crypto_analyzer_alerts_total': len(health_checker.get_alerts(datetime.now() - timedelta(hours=24)))
    }

    return metrics