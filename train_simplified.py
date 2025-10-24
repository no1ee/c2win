"""
Full training pipeline with backward tracing for simplified trading environment.

Core conditions:
- 15-minute candles
- Buy/Sell at x, 2x, 4x quantities
- Executes at candle closes
"""

import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.analysis.backward_tracer import BackwardTracer
from src.environment.trading_env import TradingEnvironment

print("\n" + "="*80)
print(" "*20 + "NEURAL TRADING SIMULATION")
print(" "*10 + "15-Min Candles | Buy/Sell x,2x,4x | Backward Tracing")
print("="*80 + "\n")

# Step 1: Load data
print("STEP 1: DATA LOADING")
print("-" * 80)

df = pd.read_csv('data/eth_usd_synthetic_15min.csv', index_col=0, parse_dates=True)
print(f"Loaded {len(df)} 15-minute candles (~{len(df)/96:.1f} days)")
print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
print(f"Time range: {df.index[0]} to {df.index[-1]}")

# Split data
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

print(f"\nData split:")
print(f"  Training: {len(train_df)} candles (~{len(train_df)/96:.1f} days)")
print(f"  Testing: {len(test_df)} candles (~{len(test_df)/96:.1f} days)")

# Step 2: Backward Tracing
print("\n" + "="*80)
print("STEP 2: BACKWARD TRACING - FINDING OPTIMAL TRADES")
print("-" * 80)

tracer = BackwardTracer(
    df=train_df,
    min_profit_pct=0.5,  # 0.5% minimum profit (reasonable for 15-min)
    max_holding_period=96,  # Max 1 day (96 candles)
    commission_rate=0.001
)

print("\nSearching for hindsight-optimal trades...")
optimal_trades = tracer.find_all_optimal_trades()

print(f"\n✓ Found {len(optimal_trades)} optimal trades")

# Analyze trades
stats_df = tracer.analyze_optimal_trades()

print("\nSample Optimal Trades:")
print("-" * 80)
if len(stats_df) > 0:
    sample = stats_df.head(15)[['type', 'entry_price', 'exit_price', 'return_pct', 'holding_period']]
    print(sample.to_string())

# Step 3: Statistical Analysis
print("\n" + "="*80)
print("STEP 3: STATISTICAL MODEL TRAINING")
print("-" * 80)

if len(optimal_trades) >= 5:  # Need minimum trades to train
    print("\nTraining XGBoost model...")
    xgb_results = tracer.train_action_predictor(model_type='xgboost', test_split=0.2)

    print(f"\nXGBoost Results:")
    print(f"  Training Accuracy: {xgb_results['train_accuracy']:.4f}")
    print(f"  Testing Accuracy:  {xgb_results['test_accuracy']:.4f}")

    print("\nTraining Random Forest model...")
    tracer_rf = BackwardTracer(df=train_df, min_profit_pct=0.5)
    tracer_rf.all_optimal_trades = optimal_trades
    rf_results = tracer_rf.train_action_predictor(model_type='random_forest', test_split=0.2)

    print(f"\nRandom Forest Results:")
    print(f"  Training Accuracy: {rf_results['train_accuracy']:.4f}")
    print(f"  Testing Accuracy:  {rf_results['test_accuracy']:.4f}")
else:
    print(f"\n⚠ Only {len(optimal_trades)} trades found, need at least 5 for model training")
    print("  Try reducing min_profit_pct or increasing max_holding_period")

# Step 4: Strategy Evaluation
print("\n" + "="*80)
print("STEP 4: STRATEGY EVALUATION ON TEST DATA")
print("-" * 80)

# Create environment with test data
env = TradingEnvironment(
    df=test_df,
    initial_balance=10000.0,
    commission_rate=0.001,
    base_position_size=0.1,
    window_size=50
)

print("\nTesting simple RSI-based strategy...")
state, info = env.reset()
total_reward = 0
actions_log = []

for step in range(len(test_df) - 60):
    current_price = test_df.iloc[env.current_step]['close']
    rsi = test_df.iloc[env.current_step]['rsi'] if 'rsi' in test_df.columns else 50

    # Simple strategy based on RSI
    if rsi < 25 and env.portfolio.long_position_size == 0:
        action = 2  # Buy 2x when very oversold
    elif rsi < 35 and env.portfolio.long_position_size == 0:
        action = 1  # Buy 1x when oversold
    elif rsi > 75 and env.portfolio.long_position_size > 0:
        action = 5  # Sell 2x when very overbought
    elif rsi > 65 and env.portfolio.long_position_size > 0:
        action = 4  # Sell 1x when overbought
    else:
        action = 0  # Hold

    state, reward, done, truncated, info = env.step(action)
    total_reward += reward

    if info['action_type'] != 'hold':
        actions_log.append({
            'candle': step,
            'action': info['action_type'],
            'price': current_price,
            'success': info['success']
        })

    if done or truncated:
        break

# Get performance
performance = env.get_episode_performance()

print(f"\nTest Period: {len(test_df)} candles (~{len(test_df)/96:.1f} days)")
print(f"Actions executed: {len(actions_log)}")

print(f"\nPerformance Metrics:")
print(f"  Final Balance: ${env.portfolio.balance:.2f}")
print(f"  Total Return: ${performance['total_return']:.2f} ({performance['total_return_pct']:.2f}%)")
print(f"  Sharpe Ratio: {performance['sharpe_ratio']:.2f}")
print(f"  Max Drawdown: ${performance['max_drawdown']:.2f} ({performance['max_drawdown_pct']:.2f}%)")
print(f"  Total Trades: {performance['total_trades']}")
print(f"  Winning Trades: {performance['winning_trades']}")
print(f"  Losing Trades: {performance['losing_trades']}")
print(f"  Win Rate: {performance['win_rate']:.2f}%")
print(f"  Profit Factor: {performance['profit_factor']:.2f}")
print(f"  Average Win: ${performance['avg_win']:.2f}")
print(f"  Average Loss: ${performance['avg_loss']:.2f}")
print(f"  Total Commission: ${performance['total_commission']:.2f}")

# Compare with buy and hold
buy_hold_return = ((test_df['close'].iloc[-1] / test_df['close'].iloc[0]) - 1) * 100
print(f"\nBenchmark Comparison:")
print(f"  Buy-and-Hold Return: {buy_hold_return:.2f}%")
print(f"  Strategy Return: {performance['total_return_pct']:.2f}%")
print(f"  Outperformance: {performance['total_return_pct'] - buy_hold_return:.2f}%")

# Step 5: Summary
print("\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)

print(f"\n1. Backward Tracing Results:")
print(f"   • Identified {len(optimal_trades)} profitable trades in hindsight")
if len(stats_df) > 0:
    print(f"   • Average return per trade: {stats_df['return_pct'].mean():.2f}%")
    print(f"   • Best trade: {stats_df['return_pct'].max():.2f}%")
    print(f"   • Average holding period: {stats_df['holding_period'].mean():.1f} candles")

print(f"\n2. Strategy Performance:")
print(f"   • Total return: {performance['total_return_pct']:.2f}%")
print(f"   • Win rate: {performance['win_rate']:.2f}%")
print(f"   • Sharpe ratio: {performance['sharpe_ratio']:.2f}")
print(f"   • Trades executed: {performance['total_trades']}")

if buy_hold_return > 0:
    multiple = performance['total_return_pct'] / buy_hold_return if buy_hold_return != 0 else 0
    print(f"   • {multiple:.2f}x better than buy-and-hold")

print(f"\n3. Action Space Simplification:")
print(f"   • 7 actions (hold, buy x/2x/4x, sell x/2x/4x)")
print(f"   • Trades at 15-minute candle closes")
print(f"   • Base position size: 10% of equity per x")

print("\n" + "="*80)
print("TRAINING COMPLETE!")
print("="*80)
print("\nNext Steps:")
print("• Current: Statistical models trained on hindsight-optimal trades")
print("• Future: Use these patterns to pretrain neural network")
print("• Future: Fine-tune with reinforcement learning")
print("=" * 80 + "\n")
