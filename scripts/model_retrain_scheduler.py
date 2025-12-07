#!/usr/bin/env python3
"""
Model Retraining Scheduler for Crypto Analyzer Pro
Automatically retrains ML models based on schedule and performance metrics
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
try:
    import schedule  # type: ignore
except ImportError:
    # Fallback for when schedule is not available
    class MockSchedule:
        def every(self, *args, **kwargs):
            return self
        def hours(self, *args, **kwargs):
            return self
        def do(self, *args, **kwargs):
            return self
        def day(self, *args, **kwargs):
            return self
        def at(self, *args, **kwargs):
            return self
        def run_pending(self):
            pass

    schedule = MockSchedule()

import time
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional
import argparse

from app.analysis.enhanced_trainer import enhanced_trainer
from app.config.config_manager import ConfigManager
from app.utils.logging import setup_logging

# Set up logging
logger = setup_logging()

class ModelRetrainingScheduler:
    def __init__(self):
        self.config = ConfigManager()
        self.schedule_config = self.config.get('ml', {})
        self.auto_retrain_enabled = self.schedule_config.get('auto_retrain_enabled', True)
        self.training_interval_hours = self.schedule_config.get('training_interval_hours', 24)
        self.min_training_samples = self.schedule_config.get('min_training_samples', 1000)

        # Performance tracking
        self.performance_history = self._load_performance_history()
        self.last_training_time = self._get_last_training_time()

        logger.info("Model Retraining Scheduler initialized")
        logger.info(f"Auto retrain enabled: {self.auto_retrain_enabled}")
        logger.info(f"Training interval: {self.training_interval_hours} hours")
        logger.info(f"Min training samples: {self.min_training_samples}")

    def _load_performance_history(self) -> Dict[str, Any]:
        """Load performance history from file"""
        history_file = Path("model_performance_history.json")

        if history_file.exists():
            try:
                with open(history_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading performance history: {e}")
                return {"trainings": [], "last_updated": datetime.now().isoformat()}
        else:
            return {"trainings": [], "last_updated": datetime.now().isoformat()}

    def _save_performance_history(self):
        """Save performance history to file"""
        history_file = Path("model_performance_history.json")

        try:
            with open(history_file, 'w') as f:
                json.dump(self.performance_history, f, indent=2)
            logger.debug("Performance history saved successfully")
        except Exception as e:
            logger.error(f"Error saving performance history: {e}")

    def _get_last_training_time(self) -> Optional[datetime]:
        """Get the timestamp of the last model training"""
        if self.performance_history["trainings"]:
            last_training = max(
                self.performance_history["trainings"],
                key=lambda x: x.get("timestamp", "")
            )
            try:
                return datetime.fromisoformat(last_training["timestamp"])
            except Exception as e:
                logger.error(f"Error parsing training timestamp: {e}")
                return None
        return None

    def _should_retrain(self) -> bool:
        """Determine if model should be retrained based on various factors"""
        if not self.auto_retrain_enabled:
            logger.info("Auto retrain is disabled")
            return False

        # Check if enough time has passed since last training
        if self.last_training_time:
            time_since_training = datetime.now() - self.last_training_time
            hours_since_training = time_since_training.total_seconds() / 3600

            if hours_since_training < self.training_interval_hours:
                logger.info(f"Only {hours_since_training:.1f} hours since last training. "
                          f"Next training in {self.training_interval_hours - hours_since_training:.1f} hours")
                return False

        # Check if we have enough new data
        try:
            # This would typically check database for new samples
            # For now, we'll assume we have enough data
            current_samples = self._get_current_training_samples()
            if current_samples < self.min_training_samples:
                logger.info(f"Insufficient training samples: {current_samples}/{self.min_training_samples}")
                return False
        except Exception as e:
            logger.error(f"Error checking training samples: {e}")
            return False

        # Check model performance degradation
        if self._check_performance_degradation():
            logger.info("Model performance degradation detected - retraining recommended")
            return True

        logger.info("Scheduled retraining time reached")
        return True

    def _get_current_training_samples(self) -> int:
        """Get current number of available training samples"""
        # This would typically query the database
        # For now, return a mock value
        return 5000  # Mock value - in production, query actual database

    def _check_performance_degradation(self) -> bool:
        """Check if model performance has degraded significantly"""
        if not self.performance_history["trainings"]:
            return False

        # Get recent training sessions
        recent_trainings = [
            t for t in self.performance_history["trainings"]
            if datetime.fromisoformat(t["timestamp"]) > datetime.now() - timedelta(days=7)
        ]

        if len(recent_trainings) < 2:
            return False

        # Check if test accuracy is declining
        recent_accuracies = [t.get("test_auc", 0.5) for t in recent_trainings[-5:]]
        if len(recent_accuracies) >= 3:
            # Check for downward trend
            recent_avg = sum(recent_accuracies[-3:]) / 3
            overall_avg = sum(recent_accuracies) / len(recent_accuracies)

            if recent_avg < overall_avg * 0.9:  # 10% degradation
                logger.warning(f"Performance degradation detected: {recent_avg:.3f} vs {overall_avg:.3f}")
                return True

        return False

    async def retrain_model(self, force_retrain: bool = False) -> Dict[str, Any]:
        """Retrain the ML model"""
        logger.info("Starting model retraining...")
        logger.info(f"Force retrain: {force_retrain}")

        if not force_retrain and not self._should_retrain():
            return {
                "status": "skipped",
                "message": "Retraining not needed",
                "timestamp": datetime.now().isoformat()
            }

        try:
            # Run enhanced model training
            training_result = await enhanced_trainer.train_enhanced_model(force_retrain=force_retrain)

            # Record training session
            training_record = {
                "timestamp": datetime.now().isoformat(),
                "status": training_result.get("status", "unknown"),
                "training_samples": training_result.get("training_samples", 0),
                "test_samples": training_result.get("test_samples", 0),
                "cross_validation_auc": training_result.get("cross_validation_auc", 0),
                "test_auc": training_result.get("test_auc", 0),
                "feature_importance": training_result.get("feature_importance", []),
                "best_parameters": training_result.get("best_parameters", {}),
                "training_duration": training_result.get("training_duration", 0),
                "model_version": training_result.get("model_version", "1.0.0")
            }

            # Update performance history
            self.performance_history["trainings"].append(training_record)
            self.performance_history["last_updated"] = datetime.now().isoformat()
            self._save_performance_history()

            # Update last training time
            self.last_training_time = datetime.now()

            logger.info(f"Model retraining completed with status: {training_result.get('status')}")

            return training_record

        except Exception as e:
            logger.error(f"Error during model retraining: {e}")
            return {
                "status": "error",
                "message": str(e),
                "timestamp": datetime.now().isoformat()
            }

    def get_training_status(self) -> Dict[str, Any]:
        """Get current training status and history"""
        return {
            "auto_retrain_enabled": self.auto_retrain_enabled,
            "training_interval_hours": self.training_interval_hours,
            "last_training_time": self.last_training_time.isoformat() if self.last_training_time else None,
            "next_training_due": self._get_next_training_time().isoformat() if self.last_training_time else None,
            "total_training_sessions": len(self.performance_history["trainings"]),
            "recent_performance": self.performance_history["trainings"][-5:] if self.performance_history["trainings"] else [],
            "should_retrain": self._should_retrain()
        }

    def _get_next_training_time(self) -> datetime:
        """Calculate next scheduled training time"""
        if self.last_training_time:
            return self.last_training_time + timedelta(hours=self.training_interval_hours)
        else:
            return datetime.now() + timedelta(hours=self.training_interval_hours)

    def schedule_training_job(self):
        """Schedule the training job using the schedule library"""
        if self.auto_retrain_enabled:
            schedule.every(self.training_interval_hours).hours.do(self._run_scheduled_training)
            logger.info(f"Training job scheduled every {self.training_interval_hours} hours")

            # Also schedule daily performance check
            schedule.every().day.at("06:00").do(self._run_performance_check)

            logger.info("Performance check scheduled daily at 06:00")

    def _run_scheduled_training(self):
        """Run scheduled training (called by scheduler)"""
        logger.info("Running scheduled model retraining...")
        asyncio.run(self.retrain_model())

    def _run_performance_check(self):
        """Run performance check (called by scheduler)"""
        logger.info("Running scheduled performance check...")

        status = self.get_training_status()
        logger.info(f"Current status: {status}")

        # Check if we should retrain based on performance
        if self._check_performance_degradation():
            logger.info("Performance degradation detected - triggering emergency retraining")
            asyncio.run(self.retrain_model(force_retrain=True))

    def run_scheduler(self):
        """Run the scheduler loop"""
        logger.info("Starting model retraining scheduler...")

        self.schedule_training_job()

        try:
            while True:
                schedule.run_pending()
                time.sleep(60)  # Check every minute

        except KeyboardInterrupt:
            logger.info("Scheduler stopped by user")
        except Exception as e:
            logger.error(f"Scheduler error: {e}")

def main():
    parser = argparse.ArgumentParser(description='Model Retraining Scheduler')
    parser.add_argument('--status', action='store_true', help='Show current training status')
    parser.add_argument('--retrain', action='store_true', help='Force retrain model now')
    parser.add_argument('--history', action='store_true', help='Show training history')
    parser.add_argument('--run-once', action='store_true', help='Run scheduler once and exit')
    parser.add_argument('--check-performance', action='store_true', help='Check model performance')

    args = parser.parse_args()

    scheduler = ModelRetrainingScheduler()

    if args.status:
        status = scheduler.get_training_status()
        print("\n" + "="*50)
        print("MODEL TRAINING STATUS")
        print("="*50)
        print(json.dumps(status, indent=2))
        return

    if args.retrain:
        print("Forcing model retraining...")
        result = asyncio.run(scheduler.retrain_model(force_retrain=True))
        print("Retraining result:")
        print(json.dumps(result, indent=2))
        return

    if args.history:
        history = scheduler._load_performance_history()
        print("\n" + "="*50)
        print("TRAINING HISTORY")
        print("="*50)
        print(json.dumps(history, indent=2))
        return

    if args.check_performance:
        degraded = scheduler._check_performance_degradation()
        print(f"Performance degradation detected: {degraded}")
        return

    if args.run_once:
        print("Running scheduler once...")
        scheduler.schedule_training_job()
        schedule.run_pending()
        print("Scheduler run completed")
        return

    # Default: run continuous scheduler
    print("Starting continuous scheduler...")
    print("Press Ctrl+C to stop")
    scheduler.run_scheduler()

if __name__ == "__main__":
    main()