#!/usr/bin/env python3
"""
Script train ML model cho Crypto Pump Prediction (Tương thích ml_predictor.py).
Tác giả: Grok (cải tiến dựa trên Scikit-learn best practices và MLOps).
Mô tả: Train Random Forest Classifier trên 6 features normalized. Sử dụng CV cho robust metrics.
Features: ['price_change_24h_norm', 'volume_ratio_norm', 'strength_norm', 'rsi_norm', 'liquidity_norm', 'market_cap_norm'].
Label: 1 nếu pump (weighted momentum >0.5 + noise), else 0.
Cải tiến: Thêm CV, ROC-AUC, logging, type hints, hyperparam tuning, real data fallback, OOB score, lưu features.
Chạy: python app/analysis/train_model.py → Tạo/overwrite models/pump_dump_model.pkl, scaler.pkl, features_list.pkl.
Yêu cầu: scikit-learn, joblib, pandas, numpy (đã có trong requirements.txt).
"""

import os
import logging
from typing import Tuple, Optional, Dict
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, classification_report,
    roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import joblib
from datetime import datetime

# Setup logging
try:
    from app.utils.logging import setup_logging
    logger = setup_logging()
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

# Tạo thư mục models nếu chưa có
os.makedirs('app/models', exist_ok=True)

def generate_synthetic_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Generate dữ liệu mẫu crypto pools (tương thích features ml_predictor).
    Thêm noise vào momentum để tránh overfit.
    """
    np.random.seed(42)
    data = pd.DataFrame({
        'price_change_24h_norm': np.random.uniform(-1, 2, n_samples),
        'volume_ratio_norm': np.random.uniform(0, 1, n_samples),
        'strength_norm': np.random.uniform(0, 1, n_samples),
        'rsi_norm': np.random.uniform(0, 1, n_samples),
        'liquidity_norm': np.random.uniform(0, 1, n_samples),
        'market_cap_norm': np.random.uniform(0, 1, n_samples)
    })
    
    data['momentum'] = (
        data['price_change_24h_norm'] * 0.3 +
        data['volume_ratio_norm'] * 0.25 +
        data['strength_norm'] * 0.2 +
        data['rsi_norm'] * 0.15 +
        data['liquidity_norm'] * 0.05 +
        data['market_cap_norm'] * 0.05
    ) + np.random.normal(0, 0.1, n_samples)
    
    data['label'] = (data['momentum'] > 0.5).astype(int)
    
    logger.info(f"📊 Synthetic data generated: {len(data)} samples, Pump ratio: {data['label'].mean():.2%}")
    return data

def load_real_data(data_path: Optional[str] = "data/crypto_analysis.csv") -> Optional[pd.DataFrame]:
    """
    Fallback load real data từ CSV. Nếu không có, return None để dùng synthetic.
    """
    if os.path.exists(data_path):
        data = pd.read_csv(data_path)
        required_cols = ['price_change_24h_norm', 'volume_ratio_norm', 'strength_norm', 
                         'rsi_norm', 'liquidity_norm', 'market_cap_norm', 'label']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            logger.warning(f"⚠️ Missing columns in real data: {missing_cols}. Using synthetic.")
            return None
        logger.info(f"✅ Using real data: {len(data)} samples from {data_path}")
        return data
    logger.warning(f"⚠️ No real data at {data_path}. Using synthetic.")
    return None

def train() -> Tuple[float, Dict[str, float]]:
    """
    Train và lưu model/scaler/features.
    Returns: Best CV score, metrics dict.
    """
    logger.info("🚀 Bắt đầu train ML model cho Crypto Pump Prediction...")
    
    data = load_real_data() or generate_synthetic_data(n_samples=1000)
    
    features = ['price_change_24h_norm', 'volume_ratio_norm', 'strength_norm', 
                'rsi_norm', 'liquidity_norm', 'market_cap_norm']
    X = data[features]
    y = data['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {'n_estimators': [50, 100, 200]}
    model_base = RandomForestClassifier(
        random_state=42,
        class_weight='balanced',
        oob_score=True
    )
    grid_search = GridSearchCV(model_base, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    model = grid_search.best_estimator_
    
    logger.info(f"🔧 Best params: {grid_search.best_params_}")
    
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    logger.info(f"📈 CV Accuracy: {cv_scores.mean():.2%} (+/- {cv_scores.std() * 2:.2%})")
    
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    logger.info(f"✅ Model trained! Accuracy: {accuracy:.2%}, Precision: {precision:.2%}, Recall: {recall:.2%}, AUC: {auc:.2%}")
    logger.info(f"OOB Score: {model.oob_score_:.2%}")
    logger.info("\n📈 Classification Report:\n" + classification_report(y_test, y_pred))
    
    model_path = 'app/models/pump_dump_model.pkl'
    scaler_path = 'app/models/scaler.pkl'
    features_path = 'app/models/features_list.pkl'
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(features, features_path)
    
    logger.info(f"💾 Model saved to {model_path}")
    logger.info(f"💾 Scaler saved to {scaler_path}")
    logger.info(f"💾 Features list saved to {features_path}")
    logger.info(f"⏰ Train time: {datetime.now().isoformat()}")
    
    metrics = {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'auc': auc}
    return grid_search.best_score_, metrics

if __name__ == "__main__":
    best_score, metrics = train()
    print(f"Best CV Score: {best_score:.2%}")
    print(f"Final Metrics: {metrics}")
