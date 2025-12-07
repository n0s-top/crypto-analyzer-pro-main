#!/usr/bin/env python3
"""
Crypto Analyzer Pro - Professional Crypto Trading Analysis System
Optimized and modularized version for better performance
"""
import asyncio
import logging
import sys
import time
import os
from dotenv import load_dotenv
from colorama import init

# Load environment variables
load_dotenv()

# Initialize colorama
init(autoreset=True)

# Disable all logging for clean output
logging.disable(logging.CRITICAL)
logging.getLogger("aiohttp").setLevel(logging.CRITICAL)
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
logging.getLogger("app").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("httpx").setLevel(logging.CRITICAL)
logging.getLogger("solana").setLevel(logging.CRITICAL)
logging.getLogger("solana.rpc").setLevel(logging.CRITICAL)
logging.getLogger("websockets").setLevel(logging.CRITICAL)

# Suppress asyncio cleanup warnings during shutdown
original_excepthook = sys.excepthook

def suppressed_excepthook(exc_type, exc_value, exc_traceback):
    # Suppress all exception messages
    return

sys.excepthook = suppressed_excepthook

# Import các modules
try:
    from app.utils.logging import setup_logging
    from app.utils.monitoring import start_monitoring_server
    from app.utils.utils import SuppressStderr
    from app.api.geckoterminal import gecko_client
    from app.api.multi_source_fetcher import MultiSourceDataFetcher
    from app.analysis.enhanced_trainer import enhanced_trainer
    # Import CryptoAnalyzerPro from main.py since app.core.analyzer doesn't exist
    from main import CryptoAnalyzerPro
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

# Initialize multi_source_fetcher instance
multi_source_fetcher = MultiSourceDataFetcher()


async def main() -> None:
    # Check for various modes
    test_mode = "--test" in sys.argv
    single_pool_test = "--single" in sys.argv
    train_mode = "--train" in sys.argv
    sentiment_mode = "--sentiment" in sys.argv
    multi_source_mode = "--multi-source" in sys.argv

    logger = setup_logging()
    print("[INFO] Starting Crypto Analyzer Pro")

    os.makedirs("models", exist_ok=True)

    # Kiểm tra và train model nếu cần
    model_file: str = "app/models/pump_dump_model.pkl"
    scaler_file: str = "app/models/scaler.pkl"
    if not (os.path.exists(model_file) and os.path.exists(scaler_file)):
        print("[WARNING] Model or Scaler not found → starting automatic training...")
        try:
            from app.analysis.train_model import train

            print("[AI] Training ML model...")
            train()
            print("[SUCCESS] Training completed. Model & Scaler saved in /models/")
        except ImportError as e:
            print(f"[ERROR] Cannot import train function: {e} → Skip train.")
        except Exception as e:
            print(f"[ERROR] Error during training: {e} → Skip train.")

    start_monitoring_server(port=8000)
    print("[INFO] Monitoring server started on port 8000")

    analyzer: CryptoAnalyzerPro = CryptoAnalyzerPro()

    # Khởi tạo global session
    await gecko_client.init_session()
    print("[INFO] Global GeckoTerminal session initialized")

    try:
        if train_mode:
            # Enhanced model training mode
            print(f"\n{'='*60}")
            print("[TRAIN] ENHANCED MODEL TRAINING MODE")
            print(f"{'='*60}")

            print("[INFO] Training enhanced Random Forest model with historical data...")
            print("[INFO] This may take several minutes depending on data availability...")

            training_result = await enhanced_trainer.train_enhanced_model(force_retrain=True)

            print(f"\n{'='*60}")
            print("[TRAINING RESULTS]")
            print(f"{'='*60}")

            if training_result.get("status") == "success":
                print(f"[SUCCESS] Training completed successfully!")
                print(f"[SAMPLES] Training samples: {training_result.get('training_samples', 0)}")
                print(f"[TEST] Test samples: {training_result.get('test_samples', 0)}")
                print(f"[CV_AUC] Cross-validation AUC: {training_result.get('cross_validation_auc', 0)}")
                print(f"[TEST_AUC] Test AUC: {training_result.get('test_auc', 0)}")
                print(f"[PUMP_RATIO] Pump ratio in data: {training_result.get('pump_ratio', 0)}")

                print(f"\n[TOP_FEATURES] Most important features:")
                for i, (feature, importance) in enumerate(training_result.get('feature_importance', []), 1):
                    print(f"  {i}. {feature}: {importance:.4f}")

                print(f"\n[BEST_PARAMS] Optimal parameters: {training_result.get('best_parameters', {})}")
            else:
                print(f"[ERROR] Training failed: {training_result.get('message', 'Unknown error')}")

            print("{'='*60}\n")

        elif sentiment_mode:
            # Sentiment analysis mode
            print(f"\n{'='*60}")
            print("[SENTIMENT] TWITTER SENTIMENT ANALYSIS MODE")
            print(f"{'='*60}")

            # Test sentiment analysis on first few pools
            test_pools = analyzer.config.pool_addresses[:3]  # Test on first 3 pools
            print(f"Testing sentiment analysis on {len(test_pools)} pools...")

            for i, pool_addr in enumerate(test_pools, 1):
                print(f"\n[POOL {i}] Analyzing sentiment for: {pool_addr}")

                # Get basic pool info
                pool_data = await analyzer._fetch_pool_data(pool_addr)
                if not pool_data:
                    print(f"  ❌ Failed to fetch pool data")
                    continue

                # Analyze sentiment
                sentiment_result = await analyzer._analyze_sentiment(pool_data)

                if sentiment_result.get('sentiment_analysis_complete', False):
                    sentiment_score = sentiment_result.get('sentiment_score', 0)
                    confidence = sentiment_result.get('confidence', 0)
                    total_tweets = sentiment_result.get('total_tweets_analyzed', 0)

                    print(f"  📱 Token: {sentiment_result.get('token_symbol', 'Unknown')}")
                    print(f"  🎭 Sentiment Score: {sentiment_score:.3f} (confidence: {confidence:.2f})")
                    print(f"  🐦 Tweets Analyzed: {total_tweets}")

                    if sentiment_score > 0.2:
                        print(f"  📈 Sentiment: BULLISH")
                    elif sentiment_score < -0.2:
                        print(f"  📉 Sentiment: BEARISH")
                    else:
                        print(f"  ➖ Sentiment: NEUTRAL")

                    # Show trending hashtags
                    trending = sentiment_result.get('trending_hashtags', [])
                    if trending:
                        hashtag_str = ', '.join([f"#{h['hashtag']}({h['count']})" for h in trending[:3]])
                        print(f"  🔥 Top Hashtags: {hashtag_str}")

                    # Show engagement metrics
                    engagement = sentiment_result.get('engagement_metrics', {})
                    if engagement:
                        print(f"  💬 Engagement: {engagement.get('total_engagement', 0)} total, {engagement.get('average_likes', 0):.1f} avg likes")
                else:
                    print(f"  ❌ Sentiment analysis failed: {sentiment_result.get('error', 'Unknown error')}")

            print("{'='*60}\n")

        elif multi_source_mode:
            # Multi-source data fetcher test mode
            print(f"\n{'='*60}")
            print("[MULTI-SOURCE] MULTI-SOURCE DATA FETCHER TEST MODE")
            print(f"{'='*60}")

            # Test tokens to fetch data for
            test_tokens = ['SOL', 'ETH', 'BTC', 'ADA', 'DOT', 'AVAX', 'MATIC', 'LINK']

            print(f"Testing multi-source data fetcher on {len(test_tokens)} tokens...")

            for i, token_symbol in enumerate(test_tokens, 1):
                print(f"\n[TOKEN {i}] Fetching data for: {token_symbol}")

                # Test multi-source fetcher
                result = await multi_source_fetcher.get_historical_prices_multi_source(token_symbol, days_back=7)

                if result.get('success', False):
                    combined_data = result.get('combined_data', {})
                    sources_used = result.get('sources_used', [])
                    total_points = combined_data.get('total_points', 0)

                    print(f"  ✅ Success: {total_points} data points from {len(sources_used)} sources")
                    print(f"  📊 Sources: {', '.join(sources_used)}")
                    print(f"  🔍 Validation: {combined_data.get('validation_method', 'unknown')}")

                    # Show sample data
                    ohlcv_list = combined_data.get('ohlcv_list', [])
                    if ohlcv_list:
                        sample = ohlcv_list[-1]  # Latest data point
                        print(f"  💰 Latest: ${sample[4]:.6f} (Vol: {sample[5]:.0f})")
                else:
                    error_msg = result.get('error', 'Unknown error')
                    sources_tried = result.get('sources_tried', [])
                    print(f"  ❌ Failed: {error_msg}")
                    print(f"  🔄 Sources tried: {', '.join(sources_tried)}")

                    # Show individual source errors
                    source_errors = result.get('source_errors', {})
                    if source_errors:
                        print(f"  ⚠️ Source errors:")
                        for source, error in source_errors.items():
                            print(f"    - {source}: {error}")

            print("\n[SUMMARY] Multi-source fetcher test completed!")
            print(f"{'='*60}\n")

        elif test_mode or single_pool_test:
            # Performance test mode
            print(f"\n{'='*60}")
            print("[TEST] PERFORMANCE TEST MODE")
            print(f"{'='*60}")

            if single_pool_test:
                # Test with just first pool
                test_pools = analyzer.config.pool_addresses[:1]
                print(f"Testing single pool: {test_pools[0] if test_pools else 'None'}")
            else:
                # Test all pools
                test_pools = analyzer.config.pool_addresses
                print(f"Testing all {len(test_pools)} pools")

            print(f"Max concurrent: {analyzer.config.max_concurrent}")
            print(f"OHLCV limit: {analyzer.config.ohlcv_limit}")
            print("{'='*60}\n")

            test_start = time.time()
            tasks = [analyzer.analyze_pool(addr) for addr in test_pools]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            test_time = time.time() - test_start

            successful = [
                r
                for r in results
                if not isinstance(r, Exception) and r.get("success", False)
            ]
            failed = len(results) - len(successful)

            print(f"\n{'='*60}")
            print("[STATS] PERFORMANCE RESULTS")
            print(f"{'='*60}")
            print(f"[TIME]  Tổng thời gian: {test_time:.2f} giây")
            print(f"[CHART] Pool đã xử lý: {len(successful)}/{len(test_pools)}")
            print(
                f"[INFO] Average time per pool: {test_time/len(test_pools):.2f}s"
                if test_pools
                else "N/A"
            )
            print(
                f"[SPEED] Tốc độ xử lý: {len(test_pools)/test_time:.1f} pool/giây"
                if test_time > 0
                else "N/A"
            )

            if successful:
                scores = [r.get("final_score", 0) for r in successful]
                avg_score = sum(scores) / len(scores)
                print(f"[STATS] Average score: {avg_score:.1f}/10")
                print(f"[BEST] Best score: {max(scores):.1f}/10")
                print(f"[WORST] Worst score: {min(scores):.1f}/10")

            if failed > 0:
                print(f"[ERROR] Failed pools: {failed}")

            print("{'='*60}\n")
        else:
            # Normal analysis mode
            await analyzer.run_analysis()

            total: int = len(analyzer.results)
            successful_count: int = len(
                [r for r in analyzer.results if r.get("success", False)]
            )
            print(f"[SUCCESS] Analysis completed. Success: {successful_count}/{total}")
            print("[TIP] Check http://localhost:8000 for details")

    except KeyboardInterrupt:
        print("[STOP] Application stopped by user")
    except Exception as e:
        print(f"[ERROR] Critical error: {e}")
        sys.exit(1)
    finally:
        # Đóng tất cả tài nguyên bất đồng bộ
        try:
            # Temporarily suppress stderr to hide asyncio cleanup noise
            old_stderr = os.dup(2)
            os.close(2)
            try:
                await gecko_client.close()
                print("[INFO] GeckoTerminal global session closed")
            finally:
                # Restore stderr
                os.dup2(old_stderr, 2)
                os.close(old_stderr)
        except RuntimeError as e:
            if "Cannot run the event loop" in str(e):
                print(
                    "[WARNING] Cannot close session due to running event loop - session may remain open"
                )
            else:
                print(f"[WARNING] Error during session cleanup: {e}")
        except Exception as e:
            print(f"[WARNING] Error during session cleanup: {e}")



if __name__ == "__main__":
    # Show usage if requested
    if "--help" in sys.argv or "-h" in sys.argv:
        print(
            """
[SPEED] Crypto Analyzer Pro - Performance Optimized

CÁCH SỬ DỤNG:
  python main_optimized.py                    # Normal analysis mode
  python main_optimized.py --test            # Test performance all pools
  python main_optimized.py --single          # Test performance 1 pool
  python main_optimized.py --train           # Train enhanced ML model
  python main_optimized.py --sentiment       # Test sentiment analysis
  python main_optimized.py --help            # Show help

PERFORMANCE FEATURES:
  • Đồng thời tối đa: 10 (tăng từ 3)
  • Giới hạn OHLCV: 200 (giảm từ 500)
  • Tối ưu prompt AI
  • Cache thông minh (60s-1h)
  • Giảm overhead logging

NEW FEATURES:
  • Enhanced ML model with 20+ features
  • Twitter sentiment analysis integration
  • Advanced pump/dump detection
  • Comprehensive pool filtering
  • On-chain holder analysis
  • Multi-timeframe analysis

CONFIGURATION:
  • Chỉnh sửa config.yaml để thiết lập
  • Model tự động train nếu thiếu
  • Máy chủ giám sát trên port 8000

EXAMPLES:
  python main_optimized.py --single    # Quick performance test
  python main_optimized.py --test      # Full performance benchmark
  python main_optimized.py --train      # Train enhanced ML model
  python main_optimized.py --sentiment # Test Twitter sentiment analysis
        """
        )
        sys.exit(0)

    try:
        with SuppressStderr():
            asyncio.run(main())
    except KeyboardInterrupt:
        print("[STOP] Application stopped by user")
    except Exception as e:
        print(f"[CRITICAL] Critical runtime error: {e}")
        sys.exit(1)