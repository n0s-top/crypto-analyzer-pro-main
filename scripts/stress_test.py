#!/usr/bin/env python3
"""
Stress Test Script for Crypto Analyzer Pro
Tests system performance with large datasets (1k-5k rows)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import time
import json
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
import logging

from app.analysis.technical import TechnicalAnalyzer
from app.analysis.ml_predictor import MLPredictor
from app.analysis.fundamental import FundamentalAnalyzer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StressTester:
    def __init__(self, rows: int = 1000, pools: int = 50):
        self.rows = rows
        self.pools = pools
        self.technical_analyzer = TechnicalAnalyzer()
        self.ml_predictor = MLPredictor()
        self.fundamental_analyzer = FundamentalAnalyzer()

        # Stress test results
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'configuration': {
                'rows_per_pool': rows,
                'total_pools': pools,
                'total_data_points': rows * pools
            },
            'performance_metrics': {},
            'error_counts': {},
            'recommendations': []
        }

    def generate_large_ohlcv_data(self, rows: int, pool_symbol: str = "TEST") -> pd.DataFrame:
        """Generate large OHLCV dataset for stress testing"""
        # Create timestamp range
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=rows)

        timestamps = pd.date_range(start=start_time, periods=rows, freq='1H')

        # Generate realistic price movements with trends and volatility
        np.random.seed(42)  # For reproducible results

        # Base price with random walk
        price_changes = np.random.normal(0, 0.02, rows)  # 2% std dev
        base_prices = 1.0 + np.cumsum(price_changes)

        # Add some extreme movements for pump/dump testing
        extreme_indices = np.random.choice(rows, size=rows//20, replace=False)
        base_prices[extreme_indices] *= np.random.uniform(1.5, 3.0, len(extreme_indices))

        # Generate OHLCV data
        data = {
            'time': timestamps,
            'open': base_prices * (1 + np.random.normal(0, 0.005, rows)),
            'high': base_prices * (1 + np.abs(np.random.normal(0, 0.01, rows))),
            'low': base_prices * (1 - np.abs(np.random.normal(0, 0.01, rows))),
            'close': base_prices,
            'volume': np.random.lognormal(10, 1, rows) * 1000  # Realistic volume distribution
        }

        df = pd.DataFrame(data)

        # Add some NaN values to test robustness
        nan_indices = np.random.choice(rows, size=rows//50, replace=False)
        df.loc[nan_indices, 'close'] = np.nan

        return df

    async def stress_test_technical_analysis(self) -> dict:
        """Stress test technical analysis components"""
        logger.info(f"Starting technical analysis stress test with {self.rows} rows × {self.pools} pools")

        start_time = time.time()
        successful_analyses = 0
        failed_analyses = 0
        total_pump_signals = 0
        total_dump_signals = 0

        for i in range(self.pools):
            try:
                # Generate test data
                df = self.generate_large_ohlcv_data(self.rows, f"POOL_{i}")

                # Test technical indicators calculation
                df_with_indicators = self.technical_analyzer.calculate_indicators(df)

                if df_with_indicators.empty:
                    failed_analyses += 1
                    continue

                # Test signal strength calculation
                signal_result = self.technical_analyzer.get_signal_strength(df_with_indicators)

                # Test pump/dump detection
                current_price = Decimal(str(df_with_indicators['close'].iloc[-1]))
                pump_dump_result = self.technical_analyzer.detect_pump_dump(df_with_indicators, current_price)

                # Count signals
                if pump_dump_result.get('is_pump', False):
                    total_pump_signals += 1
                if pump_dump_result.get('is_dump', False):
                    total_dump_signals += 1

                successful_analyses += 1

                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{self.pools} pools...")

            except Exception as e:
                logger.error(f"Error in pool {i}: {e}")
                failed_analyses += 1

        end_time = time.time()
        duration = end_time - start_time

        return {
            'duration_seconds': round(duration, 2),
            'successful_analyses': successful_analyses,
            'failed_analyses': failed_analyses,
            'success_rate': round(successful_analyses / self.pools * 100, 2),
            'avg_time_per_pool': round(duration / self.pools, 3),
            'throughput_pools_per_second': round(self.pools / duration, 2),
            'total_pump_signals': total_pump_signals,
            'total_dump_signals': total_dump_signals,
            'pump_signal_rate': round(total_pump_signals / self.pools * 100, 2),
            'dump_signal_rate': round(total_dump_signals / self.pools * 100, 2)
        }

    async def stress_test_ml_prediction(self) -> dict:
        """Stress test ML prediction components"""
        logger.info(f"Starting ML prediction stress test with {self.rows} rows × {self.pools} pools")

        start_time = time.time()
        successful_predictions = 0
        failed_predictions = 0
        total_pump_probabilities = []

        for i in range(self.pools):
            try:
                # Generate test data
                df = self.generate_large_ohlcv_data(self.rows, f"POOL_{i}")

                # Create mock analysis data for ML predictor
                analysis_data = {
                    'price_change_24h': np.random.uniform(-50, 100),
                    'volume_ratio': np.random.uniform(0.5, 5.0),
                    'signal_strength': {
                        'strength': np.random.uniform(0, 10),
                        'rsi': np.random.uniform(20, 80)
                    },
                    'liquidity': np.random.uniform(10000, 1000000),
                    'market_cap': np.random.uniform(100000, 10000000),
                    'technical_dataframe': df.to_dict()
                }

                # Test feature extraction
                features = self.ml_predictor.extract_features(analysis_data)

                if features is None:
                    failed_predictions += 1
                    continue

                # Test prediction
                prediction_result = self.ml_predictor.predict_pump_probability(analysis_data)

                if prediction_result.get('pump_probability') is not None:
                    total_pump_probabilities.append(prediction_result['pump_probability'])

                successful_predictions += 1

            except Exception as e:
                logger.error(f"Error in ML prediction {i}: {e}")
                failed_predictions += 1

        end_time = time.time()
        duration = end_time - start_time

        avg_pump_prob = np.mean(total_pump_probabilities) if total_pump_probabilities else 0

        return {
            'duration_seconds': round(duration, 2),
            'successful_predictions': successful_predictions,
            'failed_predictions': failed_predictions,
            'success_rate': round(successful_predictions / self.pools * 100, 2),
            'avg_time_per_prediction': round(duration / self.pools, 3),
            'throughput_predictions_per_second': round(self.pools / duration, 2),
            'avg_pump_probability': round(avg_pump_prob, 3),
            'pump_probability_std': round(np.std(total_pump_probabilities), 3) if total_pump_probabilities else 0
        }

    async def run_stress_test(self) -> dict:
        """Run complete stress test suite"""
        logger.info("Starting comprehensive stress test...")

        # Run technical analysis stress test
        tech_results = await self.stress_test_technical_analysis()

        # Run ML prediction stress test
        ml_results = await self.stress_test_ml_prediction()

        # Compile results
        self.results['performance_metrics'] = {
            'technical_analysis': tech_results,
            'ml_prediction': ml_results
        }

        # Generate recommendations
        self._generate_recommendations(tech_results, ml_results)

        # Save results
        self._save_results()

        return self.results

    def _generate_recommendations(self, tech_results: dict, ml_results: dict):
        """Generate performance recommendations based on stress test results"""
        recommendations = []

        # Technical analysis recommendations
        if tech_results['success_rate'] < 95:
            recommendations.append({
                'component': 'Technical Analysis',
                'issue': f'Low success rate: {tech_results["success_rate"]:.1f}%',
                'recommendation': 'Consider optimizing indicator calculations for large datasets',
                'priority': 'high'
            })

        if tech_results['avg_time_per_pool'] > 1.0:
            recommendations.append({
                'component': 'Technical Analysis',
                'issue': f'Slow processing: {tech_results["avg_time_per_pool"]:.3f}s per pool',
                'recommendation': 'Consider parallel processing or caching for indicators',
                'priority': 'medium'
            })

        # ML prediction recommendations
        if ml_results['success_rate'] < 90:
            recommendations.append({
                'component': 'ML Prediction',
                'issue': f'Low prediction success rate: {ml_results["success_rate"]:.1f}%',
                'recommendation': 'Review feature extraction robustness',
                'priority': 'high'
            })

        if ml_results['avg_time_per_prediction'] > 0.5:
            recommendations.append({
                'component': 'ML Prediction',
                'issue': f'Slow ML inference: {ml_results["avg_time_per_prediction"]:.3f}s per prediction',
                'recommendation': 'Consider model optimization or GPU acceleration',
                'priority': 'medium'
            })

        # Overall performance recommendations
        total_throughput = tech_results['throughput_pools_per_second'] + ml_results['throughput_predictions_per_second']

        if total_throughput < 10:
            recommendations.append({
                'component': 'Overall System',
                'issue': f'Low overall throughput: {total_throughput:.1f} operations/sec',
                'recommendation': 'Consider system architecture optimization',
                'priority': 'high'
            })

        self.results['recommendations'] = recommendations

    def _save_results(self):
        """Save stress test results to file"""
        results_file = Path("stress_test_results.json")

        # Load existing results if available
        if results_file.exists():
            with open(results_file, 'r') as f:
                all_results = json.load(f)
        else:
            all_results = []

        # Add current results
        all_results.append(self.results)

        # Keep only last 10 results
        all_results = all_results[-10:]

        # Save updated results
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)

        logger.info(f"Stress test results saved to {results_file}")

def main():
    parser = argparse.ArgumentParser(description='Stress test Crypto Analyzer Pro')
    parser.add_argument('--rows', type=int, default=1000, help='Number of rows per pool (default: 1000)')
    parser.add_argument('--pools', type=int, default=50, help='Number of pools to test (default: 50)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate arguments
    if args.rows < 100:
        print("Warning: Using less than 100 rows may not provide meaningful stress test results")
    if args.rows > 10000:
        print("Warning: Large datasets may take significant time and memory")

    # Run stress test
    tester = StressTester(rows=args.rows, pools=args.pools)

    async def run_test():
        results = await tester.run_stress_test()

        # Print summary
        print("\n" + "="*60)
        print("STRESS TEST SUMMARY")
        print("="*60)

        config = results['configuration']
        print(f"Configuration: {config['rows_per_pool']:,} rows × {config['total_pools']} pools")
        print(f"Total Data Points: {config['total_data_points']:,}")

        tech_metrics = results['performance_metrics']['technical_analysis']
        ml_metrics = results['performance_metrics']['ml_prediction']

        print("\nTechnical Analysis:")
        print(f"   Success Rate: {tech_metrics['success_rate']:.1f}%")
        print(f"   Avg Time/Pool: {tech_metrics['avg_time_per_pool']:.3f}s")
        print(f"   Throughput: {tech_metrics['throughput_pools_per_second']:.1f} pools/sec")
        print(f"   Pump Signals: {tech_metrics['pump_signal_rate']:.1f}%")
        print(f"   Dump Signals: {tech_metrics['dump_signal_rate']:.1f}%")

        print("\nML Prediction:")
        print(f"   Success Rate: {ml_metrics['success_rate']:.1f}%")
        print(f"   Avg Time/Prediction: {ml_metrics['avg_time_per_prediction']:.3f}s")
        print(f"   Throughput: {ml_metrics['throughput_predictions_per_second']:.1f} predictions/sec")
        print(f"   Avg Pump Probability: {ml_metrics['avg_pump_probability']:.3f}")

        print("\nRecommendations:")
        for rec in results['recommendations']:
            priority_labels = {"high": "[HIGH]", "medium": "[MED]", "low": "[LOW]"}
            priority_label = priority_labels.get(rec['priority'], "[INFO]")
            print(f"   {priority_label} {rec['component']}: {rec['recommendation']}")

        print("="*60)

        # Performance assessment
        overall_score = (tech_metrics['success_rate'] + ml_metrics['success_rate']) / 2
        if overall_score >= 95:
            print("EXCELLENT: System handles stress test very well!")
        elif overall_score >= 85:
            print("GOOD: System performs well under stress")
        elif overall_score >= 70:
            print("ACCEPTABLE: Some optimizations recommended")
        else:
            print("NEEDS IMPROVEMENT: Significant optimizations required")

    # Run the stress test
    asyncio.run(run_test())

if __name__ == "__main__":
    main()