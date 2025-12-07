# Crypto Analyzer Pro - Production Deployment Guide

## Overview

This document provides comprehensive instructions for deploying and managing the Crypto Analyzer Pro system in production environments. The system has been hardened with enterprise-grade features including monitoring, alerting, automated deployment, and performance optimization.

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.9+
- Git
- At least 4GB RAM, 10GB disk space
- Internet connection for API calls

### One-Command Deployment

```bash
# Clone the repository
git clone <repository-url>
cd crypto-analyzer-pro

# Run production deployment
./deployments/production/deploy.sh
```

## 📊 System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Crypto API    │    │   Monitoring    │    │   External APIs │
│   Endpoints     │◄──►│   Stack         │◄──►│   (CoinGecko,   │
│                 │    │                 │    │    Binance, etc)│
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Rate Limiter  │    │  Health Checks  │    │  Alert Manager  │
│   & Quotas      │    │   & Metrics     │    │   & Notifications│
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   ML Models     │    │   Database      │    │   Cache (Redis) │
│   (Auto-train)  │    │   (PostgreSQL)  │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🔧 Configuration

### Production Configuration

The system uses YAML-based configuration with environment-specific overrides:

```yaml
# config/production.yaml
production:
  environment: "production"
  debug: false
  log_level: "INFO"

  # API Configuration
  api:
    host: "0.0.0.0"
    port: 8000
    workers: 4
    timeout: 30

  # Database Configuration
  database:
    url: "postgresql://crypto_user:secure_password_123@postgres:5432/crypto_analyzer"
    pool_size: 20
    max_overflow: 30

  # Monitoring Configuration
  monitoring:
    prometheus_enabled: true
    grafana_enabled: true
    alertmanager_enabled: true
    metrics_port: 8000

  # Rate Limiting
  rate_limiting:
    enabled: true
    default_requests_per_minute: 100
    burst_limit: 200

  # ML Configuration
  ml:
    auto_retrain_enabled: true
    training_interval_hours: 24
    min_training_samples: 1000
    model_version: "2.0.0"
```

### Environment Variables

Create a `.env.production` file:

```bash
# API Keys (if needed)
COINGECKO_API_KEY=your_key_here
BINANCE_API_KEY=your_key_here
KUCOIN_API_KEY=your_key_here

# Database
DATABASE_URL=postgresql://crypto_user:secure_password_123@localhost:5432/crypto_analyzer

# Security
SECRET_KEY=your-super-secret-key-here
JWT_SECRET=your-jwt-secret-here

# Monitoring
GRAFANA_ADMIN_PASSWORD=admin123
PROMETHEUS_RETENTION=200h

# Logging
LOG_LEVEL=INFO
LOG_FILE=/app/logs/crypto_analyzer.log
```

## 🏗️ Deployment Options

### Option 1: Docker Compose (Recommended)

```bash
# Start all services
docker-compose -f deployments/production/docker-compose.prod.yml up -d

# View logs
docker-compose -f deployments/production/docker-compose.prod.yml logs -f

# Scale services
docker-compose -f deployments/production/docker-compose.prod.yml up -d --scale crypto-analyzer=3

# Stop services
docker-compose -f deployments/production/docker-compose.prod.yml down
```

### Option 2: Kubernetes Deployment

```bash
# Deploy to Kubernetes
kubectl apply -f deployments/kubernetes/

# Check deployment status
kubectl get pods -l app=crypto-analyzer-pro

# View logs
kubectl logs -l app=crypto-analyzer-pro -f
```

### Option 3: Manual Installation

```bash
# Install Python dependencies
pip install -r requirements.txt

# Set up database
python -c "from app.models.database import init_db; init_db()"

# Start the application
python main_optimized.py --config config/production.yaml

# Start monitoring stack
cd monitoring && docker-compose up -d
```

## 📈 Monitoring & Observability

### Grafana Dashboard

Access the monitoring dashboard at `http://localhost:3000`

**Default Credentials:**
- Username: `admin`
- Password: `admin123`

**Key Dashboards:**
- **Crypto Analyzer Overview**: Real-time system metrics
- **Trading Signals**: Pump/dump detection and signal accuracy
- **API Performance**: Response times and error rates
- **System Resources**: CPU, memory, and disk usage

### Prometheus Metrics

Access Prometheus at `http://localhost:9090`

**Key Metrics:**
- `crypto_analyzer_active_pools`: Number of active pools being monitored
- `crypto_analyzer_pump_signals_total`: Total pump signals detected
- `crypto_analyzer_signal_accuracy`: Overall signal accuracy percentage
- `crypto_analyzer_api_response_time_seconds`: API response times
- `crypto_analyzer_cpu_usage_percent`: System CPU usage

### Health Checks

The system provides comprehensive health checks:

```bash
# Check system health
curl http://localhost:8000/health

# Get detailed health report
curl http://localhost:8000/health/detailed

# Get metrics for monitoring
curl http://localhost:8000/metrics
```

## 🤖 Machine Learning

### Automated Model Training

The system automatically retrains ML models based on:

- **Schedule**: Every 24 hours by default
- **Performance**: When accuracy drops below 85%
- **Data Volume**: When new training samples exceed threshold

### Model Management

```bash
# Check model status
python scripts/model_retrain_scheduler.py --status

# Force model retraining
python scripts/model_retrain_scheduler.py --retrain

# View training history
python scripts/model_retrain_scheduler.py --history

# Check model performance
python scripts/model_retrain_scheduler.py --check-performance
```

### Model Metrics

- **Accuracy**: >85% target
- **Precision**: >80% for pump detection
- **Recall**: >75% for dump detection
- **F1-Score**: >80% balanced metric

## ⚡ Performance Optimization

### Rate Limiting

The system implements intelligent rate limiting:

- **CoinGecko**: 50 requests/minute, 1000/hour
- **Binance**: 1200 requests/minute, 10/second
- **KuCoin**: 200 requests/minute, 5/second
- **DexScreener**: 100 requests/minute, 2/second

### Caching Strategy

- **Redis Cache**: API responses cached for 5-15 minutes
- **In-Memory Cache**: Frequently accessed data
- **Database Optimization**: Connection pooling and query optimization

### Stress Testing

Run performance tests to ensure system stability:

```bash
# Run stress test with 1000 pools
python scripts/stress_test.py --pools 1000 --duration 300

# Run load test
python scripts/stress_test.py --mode load --concurrency 10

# Generate performance report
python scripts/stress_test.py --report
```

## 🚨 Alerting & Notifications

### Alert Configuration

Alerts are configured in `monitoring/alertmanager.yml`:

```yaml
route:
  group_by: ['alertname']
  group_wait: 10s
  group_interval: 10s
  repeat_interval: 1h
  receiver: 'email-notifications'

receivers:
  - name: 'email-notifications'
    email_configs:
      - to: 'alerts@yourcompany.com'
        from: 'crypto-analyzer@yourcompany.com'
        smarthost: 'smtp.yourcompany.com:587'
```

### Alert Types

- **Critical**: System downtime, database failures
- **Warning**: High resource usage, API failures
- **Info**: Model retraining, configuration changes

### Notification Channels

- Email notifications
- Slack integration (optional)
- SMS alerts (optional)
- PagerDuty integration (optional)

## 🔒 Security

### Security Features

- **API Authentication**: JWT-based authentication
- **Rate Limiting**: Prevents API abuse
- **Input Validation**: Comprehensive data validation
- **SQL Injection Protection**: Parameterized queries
- **XSS Protection**: Input sanitization
- **HTTPS Enforcement**: SSL/TLS encryption

### Security Best Practices

1. **Change default passwords** before production deployment
2. **Use strong API keys** and store them securely
3. **Enable HTTPS** in production
4. **Regular security updates** for dependencies
5. **Monitor access logs** for suspicious activity

## 🛠️ Maintenance

### Backup Strategy

```bash
# Create manual backup
python -c "
import shutil
from datetime import datetime
from pathlib import Path

backup_dir = Path(f'backups/{datetime.now().strftime(\"%Y%m%d_%H%M%S\")}')
backup_dir.mkdir(parents=True, exist_ok=True)

# Backup important files
files_to_backup = [
    'crypto_analyzer.db',
    'app/models/pump_dump_model.pkl',
    'app/models/scaler.pkl',
    'config/production.yaml'
]

for file in files_to_backup:
    if Path(file).exists():
        shutil.copy2(file, backup_dir / file)
        print(f'Backed up {file}')
"
```

### Log Management

```bash
# View application logs
tail -f logs/crypto_analyzer.log

# View Docker logs
docker-compose -f deployments/production/docker-compose.prod.yml logs -f crypto-analyzer

# Log rotation (configured in cron)
# Keeps 30 days of logs, rotates daily
```

### Database Maintenance

```bash
# Connect to database
docker-compose -f deployments/production/docker-compose.prod.yml exec postgres psql -U crypto_user -d crypto_analyzer

# Run maintenance commands
VACUUM ANALYZE;
REINDEX DATABASE crypto_analyzer;
```

## 📊 API Documentation

### REST API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Basic health check |
| `/health/detailed` | GET | Comprehensive health report |
| `/metrics` | GET | Prometheus metrics |
| `/pools/{pool_address}` | GET | Pool analysis |
| `/signals` | GET | Trading signals |
| `/predictions` | GET | ML predictions |
| `/quotas` | GET | Rate limit status |

### API Usage Examples

```bash
# Get pool analysis
curl "http://localhost:8000/pools/TOKEN_ADDRESS"

# Get trading signals
curl "http://localhost:8000/signals?limit=10"

# Get ML predictions
curl "http://localhost:8000/predictions?pool=TOKEN_ADDRESS"

# Check rate limits
curl "http://localhost:8000/quotas"
```

## 🔧 Troubleshooting

### Common Issues

#### High CPU Usage
```bash
# Check what's using CPU
docker stats

# Scale down if needed
docker-compose -f deployments/production/docker-compose.prod.yml up -d --scale crypto-analyzer=2
```

#### API Rate Limits
```bash
# Check quota status
curl http://localhost:8000/quotas

# Reset specific API quota
python -c "
from app.utils.rate_limiter import rate_limiter
import asyncio
asyncio.run(rate_limiter.reset_quota('coingecko'))
"
```

#### Database Connection Issues
```bash
# Check database logs
docker-compose -f deployments/production/docker-compose.prod.yml logs postgres

# Restart database
docker-compose -f deployments/production/docker-compose.prod.yml restart postgres
```

#### Model Training Failures
```bash
# Check training logs
tail -f model_training.log

# Force retrain
python scripts/model_retrain_scheduler.py --retrain
```

### Debug Mode

Enable debug mode for detailed logging:

```yaml
# config/production.yaml
production:
  debug: true
  log_level: "DEBUG"
```

## 📈 Scaling

### Horizontal Scaling

```bash
# Scale application instances
docker-compose -f deployments/production/docker-compose.prod.yml up -d --scale crypto-analyzer=5

# Add load balancer
# Configure nginx or similar to distribute traffic
```

### Database Scaling

```bash
# Use connection pooling
# Configure PgBouncer for better database performance
```

### Caching Scaling

```bash
# Scale Redis cluster
# Add Redis Sentinel for high availability
```

## 🤝 Support

### Getting Help

1. **Check the logs**: Most issues are visible in application logs
2. **Review metrics**: Use Grafana dashboard to identify bottlenecks
3. **Check documentation**: This guide covers most common scenarios
4. **Community support**: Check GitHub issues for similar problems

### Reporting Issues

When reporting issues, please include:

- System version and configuration
- Error logs and stack traces
- Steps to reproduce the issue
- Expected vs actual behavior
- Environment details (OS, Docker version, etc.)

## 📝 Changelog

### Version 2.0.0 (Latest)

- ✅ **Production Hardening**: Complete production deployment setup
- ✅ **Monitoring Stack**: Grafana, Prometheus, and Alertmanager integration
- ✅ **Automated ML Training**: Scheduled model retraining with performance monitoring
- ✅ **Rate Limiting**: Comprehensive API quota management
- ✅ **Health Checks**: System and component health monitoring
- ✅ **Docker Optimization**: Production-ready containerization
- ✅ **CI/CD Pipeline**: GitHub Actions for automated testing and deployment
- ✅ **Stress Testing**: Performance validation with large datasets

### Version 1.5.0

- Enhanced technical indicators (RSI, Bollinger Bands, VWAP)
- On-chain data integration (DexScreener, Solscan)
- Multi-source data fetching with fallback mechanisms
- Social sentiment analysis (Twitter API integration)

### Version 1.0.0

- Basic pool analysis functionality
- Simple ML model for pump/dump detection
- REST API endpoints
- Basic configuration management

---

**Crypto Analyzer Pro** - Advanced cryptocurrency trading signal analysis with enterprise-grade reliability and performance.