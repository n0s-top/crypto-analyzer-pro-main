<<<<<<< HEAD
# 🚀 Crypto Analyzer Pro

**Advanced Cryptocurrency Trading Signal Analysis System with AI-Powered Insights**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Supported-blue.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Crypto Analyzer Pro is a comprehensive cryptocurrency analysis platform that combines technical analysis, fundamental analysis, machine learning predictions, and AI-powered trading recommendations to identify high-potential trading opportunities in the crypto market.

## ✨ Key Features

### 🤖 AI-Powered Analysis
- **Intelligent Timeframe Selection**: AI automatically selects optimal timeframes for each token
- **Multi-Timeframe Analysis**: Simultaneous analysis across 5m, 15m, 1h, 4h, and 1d timeframes
- **Strategy Recommendations**: Dip buying, scalping, day trading, and swing trading strategies
- **Risk Assessment**: AI-calculated position sizing and risk management

### 📊 Comprehensive Analysis
- **Technical Indicators**: RSI, MACD, Bollinger Bands, VWAP, Volume Analysis
- **Pump/Dump Detection**: Advanced algorithms to identify market manipulation
- **On-Chain Analysis**: Holder concentration, liquidity analysis, tokenomics
- **Social Sentiment**: Twitter sentiment analysis for market mood

### 🧠 Machine Learning
- **Pump Probability Prediction**: ML models trained on historical data
- **Signal Strength Scoring**: 0-5 scale signal strength calculation
- **Auto-Retraining**: Models automatically retrain with new market data
- **Performance Monitoring**: Real-time accuracy tracking

### 🛡️ Risk Management
- **Position Sizing**: AI-recommended position sizes based on risk tolerance
- **Stop Loss Optimization**: Dynamic stop loss placement
- **Risk-Reward Analysis**: Comprehensive risk-reward calculations
- **Portfolio Management**: Multi-asset position tracking

### 🔧 Enterprise Features
- **High Performance**: Concurrent analysis of multiple pools
- **Rate Limiting**: Smart API quota management across multiple exchanges
- **Monitoring**: Built-in health checks and metrics
- **Caching**: Redis-based caching for optimal performance
- **Production Ready**: Docker deployment with monitoring stack

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Docker & Docker Compose (for production)
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd crypto-analyzer-pro
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure the system**
   ```bash
   # Copy and edit configuration
   cp config.yaml.example config.yaml
   # Edit config.yaml with your settings
   ```

4. **Run the analyzer**
   ```bash
   python main.py
   ```

### Docker Deployment (Recommended)

```bash
# Quick start with Docker
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## 📖 Usage

### Basic Analysis

```bash
# Analyze all configured pools
python main.py

# Performance testing mode
python main.py --test

# Single pool test
python main.py --single

# Show help
python main.py --help
```

### Configuration

Edit `config.yaml` to configure:

```yaml
# Pool addresses to analyze
pool_addresses:
  - "SOLANA_POOL_ADDRESS_1"
  - "SOLANA_POOL_ADDRESS_2"

# Analysis settings
timeframe: "auto"  # AI auto-selects optimal timeframe
ohlcv_limit: 1000
max_concurrent: 10

# API Keys (optional)
apis:
  openrouter: "your-openrouter-key"
  twitter: "your-twitter-api-key"
```

### API Endpoints

The system provides REST API endpoints for integration:

```bash
# Health check
curl http://localhost:8000/health

# Get pool analysis
curl http://localhost:8000/pools/YOUR_POOL_ADDRESS

# Get trading signals
curl http://localhost:8000/signals

# Get metrics
curl http://localhost:8000/metrics
```

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │    │  AI Analysis    │    │ Risk Management │
│                 │    │                 │    │                 │
│ • CoinGecko     │◄──►│ • Timeframe AI   │◄──►│ • Position Size  │
│ • DexScreener   │    │ • Strategy AI    │    │ • Stop Loss     │
│ • GeckoTerminal │    │ • Confidence AI  │    │ • Risk-Reward   │
│ • Twitter API   │    │ • Entry AI       │    │ • Portfolio     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   ML Models     │    │   Technical     │    │   Fundamental   │
│                 │    │   Analysis      │    │   Analysis      │
│ • Pump Predict  │◄──►│ • Indicators    │◄──►│ • Tokenomics     │
│ • Signal Score  │    │ • Patterns      │    │ • Holders        │
│ • Auto-Train    │    │ • Volume        │    │ • Liquidity      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 📊 Analysis Output

The system provides detailed analysis including:

### 🎯 Trading Recommendations
- **Entry Points**: AI-calculated optimal entry prices
- **Target Prices**: Multiple profit targets with risk-reward ratios
- **Stop Loss**: Dynamic stop loss placement
- **Position Size**: Recommended position size percentage

### 📈 Technical Analysis
- **Signal Strength**: 0-5 scale indicating signal quality
- **Pump/Dump Detection**: Confidence scores for market manipulation
- **Volume Analysis**: Volume patterns and anomalies
- **Support/Resistance**: Key price levels

### 🔍 Fundamental Analysis
- **Holder Analysis**: Distribution and concentration metrics
- **Tokenomics**: Supply, circulating supply, mint status
- **Liquidity Assessment**: Pool depth and trading volume
- **Market Metrics**: Market cap, FDV, volume ratios

### 🤖 AI Insights
- **Strategy Type**: Recommended trading strategy
- **Timeframe**: Optimal timeframe for the opportunity
- **Win Rate**: Historical success rate for similar setups
- **Confidence**: AI confidence in the recommendation

## 🔧 Advanced Configuration

### Environment Variables

```bash
# API Keys
OPENROUTER_API_KEY=your_key_here
TWITTER_BEARER_TOKEN=your_token_here

# Database (for production)
DATABASE_URL=postgresql://user:pass@localhost:5432/crypto_analyzer

# Redis Cache
REDIS_URL=redis://localhost:6379

# Monitoring
GRAFANA_ADMIN_PASSWORD=secure_password
```

### Custom Indicators

Add custom technical indicators in `app/analysis/technical.py`:

```python
def custom_indicator(self, df: pd.DataFrame) -> pd.Series:
    """Add your custom indicator logic here"""
    return df['close'].rolling(20).mean()
```

### ML Model Training

```bash
# Manual model training
python scripts/model_retrain_scheduler.py --retrain

# Check model performance
python scripts/model_retrain_scheduler.py --check-performance

# View training history
python scripts/model_retrain_scheduler.py --history
```

## 📊 Monitoring & Metrics

### Built-in Monitoring

- **Health Checks**: System and component health monitoring
- **Performance Metrics**: Response times, throughput, error rates
- **Resource Usage**: CPU, memory, and disk monitoring
- **Trading Metrics**: Signal accuracy, win rates, profit/loss tracking

### Grafana Dashboard

For production deployments, access the monitoring dashboard:

```bash
# Start monitoring stack
cd monitoring && docker-compose up -d

# Access Grafana at http://localhost:3000
# Default credentials: admin/admin123
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_analysis.py -v

# Run with coverage
pytest --cov=app tests/
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Clone repository
git clone <repository-url>
cd crypto-analyzer-pro

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest

# Start development server
python main.py --debug
```

### Code Quality

```bash
# Run linting
flake8 app/ tests/

# Format code
black app/ tests/

# Type checking
mypy app/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

**This software is for educational and research purposes only. Not financial advice.**

- Past performance does not guarantee future results
- Always do your own research (DYOR)
- Never invest more than you can afford to lose
- Trading cryptocurrencies involves significant risk

## 🆘 Support

### Getting Help

1. **Documentation**: Check this README and [docs/](docs/) folder
2. **Issues**: Report bugs on [GitHub Issues](https://github.com/your-repo/issues)
3. **Discussions**: Join community discussions

### Common Issues

- **API Rate Limits**: The system handles rate limiting automatically
- **Model Training**: Models auto-train, but can be forced with `--retrain`
- **Performance**: Use Docker deployment for optimal performance

## 📈 Roadmap

### Upcoming Features

- [ ] **Advanced ML Models**: Deep learning for price prediction
- [ ] **Portfolio Optimization**: Multi-asset portfolio management
- [ ] **Real-time Alerts**: Telegram/Slack notifications
- [ ] **Backtesting Engine**: Historical strategy testing
- [ ] **Exchange Integration**: Direct trading API connections
- [ ] **DeFi Integration**: Yield farming and liquidity analysis

### Version History

- **v2.0.0**: Production hardening, monitoring stack, automated ML training
- **v1.5.0**: Enhanced technical indicators, on-chain analysis, sentiment analysis
- **v1.0.0**: Core analysis functionality, basic ML models, REST API
=======
# Crypto Analyzer Pro - Production Deployment Guide

>>>>>>> origin/main

---

**Crypto Analyzer Pro** - Advanced cryptocurrency trading signal analysis with enterprise-grade reliability and performance.

<<<<<<< HEAD
Made with ❤️ for the crypto community
=======
>>>>>>> origin/main
