"""
Test backward tracing with synthetic data.
Demonstrates the core concept without needing live data download.
"""

import sys
import os
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.analysis.backward_tracer import BackwardTracer

print("\n" + "="*80)
print("BACKWARD TRACING DEMONSTRATION")
print("Finding Optimal Trades from Historical Price Data")
print("="*80 + "\n")

# Load synthetic data
print("Loading synthetic ETH-USD data...")
df = pd.read_csv('data/eth_usd_synthetic.csv', index_col=0, parse_dates=True)
print(f"Loaded {len(df)} days of data")
print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}\n")

# Split into train/test
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

print("=" * 80)
print("STEP 1: BACKWARD TRACING - FINDING OPTIMAL TRADES")
print("="*80)
print("Analyzing historical data to identify hindsight-optimal entry/exit points...\n")

# Create backward tracer
tracer = BackwardTracer(
    df=train_df,
    min_profit_pct=1.5,  # Minimum 1.5% profit after commissions
    max_holding_period=30,  # Max 30 days holding
    commission_rate=0.001  # 0.1% commission
)

# Find optimal trades
print("Searching for local minima and maxima...")
optimal_trades = tracer.find_all_optimal_trades()

print(f"\n✓ Found {len(optimal_trades)} optimal trades in hindsight")

# Analyze the trades
print("\n" + "="*80)
print("STEP 2: STATISTICAL ANALYSIS OF OPTIMAL TRADES")
print("="*80)

stats_df = tracer.analyze_optimal_trades()

# Show sample optimal trades
print("\nSample of Optimal Trades:")
print("-" * 80)
sample_trades = stats_df.head(10)[['type', 'entry_price', 'exit_price', 'return_pct', 'holding_period']]
print(sample_trades.to_string())

# Statistical model training
print("\n" + "="*80)
print("STEP 3: TRAINING STATISTICAL MODELS TO PREDICT OPTIMAL ACTIONS")
print("="*80)
print("\nTraining XGBoost to learn patterns from optimal trades...")

try:
    xgb_results = tracer.train_action_predictor(model_type='xgboost', test_split=0.2)
    print(f"\nXGBoost Results:")
    print(f"  Training Accuracy: {xgb_results['train_accuracy']:.4f}")
    print(f"  Testing Accuracy:  {xgb_results['test_accuracy']:.4f}")

    print("\nTraining Random Forest...")
    tracer_rf = BackwardTracer(df=train_df, min_profit_pct=1.5)
    tracer_rf.all_optimal_trades = optimal_trades  # Reuse found trades
    rf_results = tracer_rf.train_action_predictor(model_type='random_forest', test_split=0.2)

    print(f"\nRandom Forest Results:")
    print(f"  Training Accuracy: {rf_results['train_accuracy']:.4f}")
    print(f"  Testing Accuracy:  {rf_results['test_accuracy']:.4f}")

    print("\n" + "="*80)
    print("KEY INSIGHTS FROM BACKWARD TRACING")
    print("="*80)

    print(f"\n1. Profitability Analysis:")
    print(f"   • Total optimal trades found: {len(optimal_trades)}")
    print(f"   • Average return per trade: {stats_df['return_pct'].mean():.2f}%")
    print(f"   • Best trade return: {stats_df['return_pct'].max():.2f}%")
    print(f"   • Median holding period: {stats_df['holding_period'].median():.1f} days")

    print(f"\n2. Long vs Short Analysis:")
    long_trades = stats_df[stats_df['type'] == 'long']
    short_trades = stats_df[stats_df['type'] == 'short']
    print(f"   • Long trades: {len(long_trades)} (avg return: {long_trades['return_pct'].mean():.2f}%)")
    print(f"   • Short trades: {len(short_trades)} (avg return: {short_trades['return_pct'].mean():.2f}%)")

    print(f"\n3. Machine Learning Predictability:")
    print(f"   • XGBoost can predict optimal actions with {xgb_results['test_accuracy']*100:.1f}% accuracy")
    print(f"   • This suggests learnable patterns exist in the data")

    print(f"\n4. Next Steps:")
    print(f"   • Use these patterns to pretrain a neural network")
    print(f"   • Fine-tune with reinforcement learning")
    print(f"   • The network starts with knowledge of what works!")

    print("\n" + "="*80)
    print("SUCCESS! Backward Tracing Complete")
    print("="*80)
    print("\nThis demonstrates the core innovation:")
    print("Instead of random exploration, we learn from hindsight-optimal trades,")
    print("giving the neural network a much better starting point for training.")
    print("="*80 + "\n")

except Exception as e:
    print(f"\nError during training: {e}")
    import traceback
    traceback.print_exc()
