-- PostgreSQL initialization script for Crypto Analyzer Pro
-- This script runs when the PostgreSQL container starts for the first time

-- Create database if it doesn't exist
CREATE DATABASE IF NOT EXISTS crypto_analyzer;

-- Create user if it doesn't exist
DO $$
BEGIN
   IF NOT EXISTS (
      SELECT FROM pg_catalog.pg_roles
      WHERE  rolname = 'crypto_user') THEN

      CREATE ROLE crypto_user LOGIN PASSWORD 'secure_password_123';
   END IF;
END
$$;

-- Grant permissions
GRANT ALL PRIVILEGES ON DATABASE crypto_analyzer TO crypto_user;

-- Connect to the database and create tables
\c crypto_analyzer;

-- Create analysis results table
CREATE TABLE IF NOT EXISTS analysis_results (
    id SERIAL PRIMARY KEY,
    pool_address VARCHAR(100) NOT NULL,
    token_name VARCHAR(100),
    current_price DECIMAL(20, 10),
    price_change_24h DECIMAL(10, 4),
    volume_24h DECIMAL(20, 4),
    liquidity DECIMAL(20, 4),
    market_cap DECIMAL(20, 4),
    fdv DECIMAL(20, 4),
    circulating_supply DECIMAL(20, 4),
    final_score DECIMAL(5, 2),
    analysis_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    success BOOLEAN DEFAULT FALSE,
    error_message TEXT,
    raw_data JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create index on pool_address for faster lookups
CREATE INDEX IF NOT EXISTS idx_analysis_results_pool_address ON analysis_results(pool_address);
CREATE INDEX IF NOT EXISTS idx_analysis_results_created_at ON analysis_results(created_at);

-- Grant permissions to crypto_user
GRANT ALL PRIVILEGES ON TABLE analysis_results TO crypto_user;
GRANT USAGE ON SEQUENCE analysis_results_id_seq TO crypto_user;

-- Create performance metrics table
CREATE TABLE IF NOT EXISTS performance_metrics (
    id SERIAL PRIMARY KEY,
    metric_name VARCHAR(100) NOT NULL,
    metric_value DECIMAL(20, 6),
    metric_type VARCHAR(50),
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create index on metric_name and timestamp
CREATE INDEX IF NOT EXISTS idx_performance_metrics_name ON performance_metrics(metric_name);
CREATE INDEX IF NOT EXISTS idx_performance_metrics_timestamp ON performance_metrics(timestamp);

-- Grant permissions to crypto_user
GRANT ALL PRIVILEGES ON TABLE performance_metrics TO crypto_user;
GRANT USAGE ON SEQUENCE performance_metrics_id_seq TO crypto_user;

-- Create alerts table
CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    alert_type VARCHAR(50) NOT NULL,
    alert_message TEXT NOT NULL,
    severity VARCHAR(20) DEFAULT 'info',
    resolved BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP
);

-- Create index on alert_type and severity
CREATE INDEX IF NOT EXISTS idx_alerts_type ON alerts(alert_type);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts(created_at);

-- Grant permissions to crypto_user
GRANT ALL PRIVILEGES ON TABLE alerts TO crypto_user;
GRANT USAGE ON SEQUENCE alerts_id_seq TO crypto_user;

COMMIT;