"""
Quick test of backward tracing without neural network training.
This will download data and identify optimal trades.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.environment.data_loader import ETHDataLoader
from src.analysis.backward_tracer import BackwardTracer

print("\n" + "="*80)
print("BACKWARD TRACING TEST - FINDING OPTIMAL TRADES")
print("="*80 + "\n")

# Download data
print("Step 1: Downloading ETH-USD data...")
loader = ETHDataLoader(data_dir="data")

try:
    # Try Binance first (more reliable, no 403 errors)
    print("Trying Binance data source...")
    df = loader.download_and_cache(
        source="binance",
        timeframe="1d",  # Daily data
        limit=300,  # Last 300 days
        force_refresh=False
    )

    # Prepare data
    train_df, test_df = loader.prepare_training_data(df, train_split=0.8)

    print("\n" + "="*80)
    print("Step 2: Finding optimal trades using backward tracing...")
    print("="*80)

    # Create backward tracer
    tracer = BackwardTracer(
        df=train_df,
        min_profit_pct=1.0,
        max_holding_period=30,
        commission_rate=0.001
    )

    # Find optimal trades
    optimal_trades = tracer.find_all_optimal_trades()

    # Analyze
    stats = tracer.analyze_optimal_trades()

    print("\n" + "="*80)
    print("Step 3: Training statistical models...")
    print("="*80)

    # Train XGBoost
    xgb_results = tracer.train_action_predictor(model_type='xgboost')
    print(f"\nXGBoost Accuracy: Train={xgb_results['train_accuracy']:.4f}, Test={xgb_results['test_accuracy']:.4f}")

    # Train Random Forest
    tracer_rf = BackwardTracer(df=train_df, min_profit_pct=1.0)
    tracer_rf.all_optimal_trades = optimal_trades
    rf_results = tracer_rf.train_action_predictor(model_type='random_forest')
    print(f"Random Forest Accuracy: Train={rf_results['train_accuracy']:.4f}, Test={rf_results['test_accuracy']:.4f}")

    print("\n" + "="*80)
    print("SUCCESS! Backward tracing completed.")
    print("="*80)

except Exception as e:
    print(f"\nError: {e}")
    import traceback
    traceback.print_exc()
