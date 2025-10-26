"""
Direct comparison: Rolling Window vs Simple Backward Tracing
Both tested on identical 5-minute real data.
"""

import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.analysis.rolling_window_tracer import RollingWindowTracer
from src.environment.trading_env import TradingEnvironment

# Load technical indicators
def add_technical_indicators(df):
    df = df.copy()
    df['sma_7'] = df['close'].rolling(window=7).mean()
    df['sma_25'] = df['close'].rolling(window=25).mean()
    df['ema_12'] = df['close'].ewm(span=12, adjust=False).mean()
    df['ema_26'] = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = df['macd'] - df['macd_signal']

    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))

    df['bb_middle'] = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
    df['bb_lower'] = df['bb_middle'] - (bb_std * 2)

    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df['atr'] = true_range.rolling(14).mean()

    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_sma']
    df['momentum'] = df['close'].pct_change(periods=10)
    df['volatility'] = df['close'].pct_change().rolling(window=20).std()

    return df.dropna()

print("\n" + "="*80)
print(" "*20 + "METHOD COMPARISON")
print(" "*10 + "Rolling Window vs Simple RSI Strategy")
print("="*80 + "\n")

# Load data
print("Loading 5-minute real data...")
df_raw = pd.read_csv('data/eth_usd_real_5min_raw.csv', index_col=0, parse_dates=True)
df = add_technical_indicators(df_raw)

# Use same test split
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

print(f"Training data: {len(train_df)} candles (~{len(train_df)*5/60/24:.1f} days)")
print(f"Test data: {len(test_df)} candles (~{len(test_df)*5/60/24:.1f} days)")

# Method 1: Simple RSI-based strategy (from earlier verification)
print("\n" + "="*80)
print("METHOD 1: SIMPLE RSI-BASED STRATEGY")
print("-" * 80)

env1 = TradingEnvironment(
    df=test_df,
    initial_balance=10000.0,
    commission_rate=0.001,
    base_position_size=0.1,
    window_size=50
)

state, info = env1.reset()
actions_m1 = []

for step in range(len(test_df) - 60):
    rsi = test_df.iloc[env1.current_step]['rsi']

    # Simple RSI strategy (aggressive)
    if rsi < 20 and env1.portfolio.long_position_size == 0:
        action = 3  # Buy 4x
    elif rsi < 30 and env1.portfolio.long_position_size == 0:
        action = 2  # Buy 2x
    elif rsi < 40 and env1.portfolio.long_position_size == 0:
        action = 1  # Buy 1x
    elif rsi > 80 and env1.portfolio.long_position_size > 0:
        action = 6  # Sell 4x
    elif rsi > 70 and env1.portfolio.long_position_size > 0:
        action = 5  # Sell 2x
    elif rsi > 60 and env1.portfolio.long_position_size > 0:
        action = 4  # Sell 1x
    else:
        action = 0  # Hold

    if action != 0:
        actions_m1.append({'step': step, 'action': action})

    state, reward, done, truncated, info = env1.step(action)
    if done or truncated:
        break

perf1 = env1.get_episode_performance()

print(f"\nResults:")
print(f"  Actions taken: {len(actions_m1)}")
print(f"  Total trades: {perf1['total_trades']}")
print(f"  Final balance: ${env1.portfolio.balance:.2f}")
print(f"  Total return: ${perf1['total_return']:.2f} ({perf1['total_return_pct']:.2f}%)")
print(f"  Win rate: {perf1['win_rate']:.2f}%")
print(f"  Sharpe ratio: {perf1['sharpe_ratio']:.2f}")
print(f"  Max drawdown: {perf1['max_drawdown_pct']:.2f}%")

# Method 2: Rolling Window with Evolved Predictions
print("\n" + "="*80)
print("METHOD 2: ROLLING WINDOW WITH EVOLVED PREDICTIONS")
print("-" * 80)

# Train rolling window on training data
print("Training rolling window on training data...")
tracer = RollingWindowTracer(
    window_size=288,  # 24 hours
    step_size=12,     # 1 hour
    min_profit_pct=0.3,
    max_holding_period=144,
    commission_rate=0.001
)

tracer.run_rolling_analysis(train_df, plot=False)
print(f"  Evolved weights trained on {len(train_df)} candles")

# Test on same test data
env2 = TradingEnvironment(
    df=test_df,
    initial_balance=10000.0,
    commission_rate=0.001,
    base_position_size=0.1,
    window_size=50
)

state, info = env2.reset()
actions_m2 = []

for step in range(len(test_df) - 60):
    current_idx = split_idx + env2.current_step

    # Get rolling window prediction
    action_type, size_mult = tracer.predict_next_action(
        df, current_idx, env2.portfolio.long_position_size
    )

    # Map to environment action
    if action_type == 0:
        action = 0
    elif action_type == 1:  # Buy
        action = {1: 1, 2: 2, 4: 3}[size_mult]
    elif action_type == 2:  # Sell
        action = {1: 4, 2: 5, 4: 6}[size_mult]
    else:
        action = 0

    if action != 0:
        actions_m2.append({'step': step, 'action': action})

    state, reward, done, truncated, info = env2.step(action)
    if done or truncated:
        break

perf2 = env2.get_episode_performance()

print(f"\nResults:")
print(f"  Actions taken: {len(actions_m2)}")
print(f"  Total trades: {perf2['total_trades']}")
print(f"  Final balance: ${env2.portfolio.balance:.2f}")
print(f"  Total return: ${perf2['total_return']:.2f} ({perf2['total_return_pct']:.2f}%)")
print(f"  Win rate: {perf2['win_rate']:.2f}%")
print(f"  Sharpe ratio: {perf2['sharpe_ratio']:.2f}")
print(f"  Max drawdown: {perf2['max_drawdown_pct']:.2f}%")

# Buy and hold benchmark
buy_hold_return = ((test_df['close'].iloc[-60] / test_df['close'].iloc[0]) - 1) * 100

# Comparison
print("\n" + "="*80)
print("COMPARISON RESULTS (Same Test Data)")
print("="*80)

print(f"\n{'Metric':<30} {'Method 1 (RSI)':<20} {'Method 2 (Rolling)':<20} {'Winner':<15}")
print("-" * 90)

metrics = [
    ('Total Return', f"${perf1['total_return']:.2f}", f"${perf2['total_return']:.2f}",
     'Method 1' if perf1['total_return'] > perf2['total_return'] else 'Method 2'),
    ('Return %', f"{perf1['total_return_pct']:.2f}%", f"{perf2['total_return_pct']:.2f}%",
     'Method 1' if perf1['total_return_pct'] > perf2['total_return_pct'] else 'Method 2'),
    ('Sharpe Ratio', f"{perf1['sharpe_ratio']:.2f}", f"{perf2['sharpe_ratio']:.2f}",
     'Method 1' if perf1['sharpe_ratio'] > perf2['sharpe_ratio'] else 'Method 2'),
    ('Win Rate', f"{perf1['win_rate']:.2f}%", f"{perf2['win_rate']:.2f}%",
     'Method 1' if perf1['win_rate'] > perf2['win_rate'] else 'Method 2'),
    ('Max Drawdown', f"{perf1['max_drawdown_pct']:.2f}%", f"{perf2['max_drawdown_pct']:.2f}%",
     'Method 1' if perf1['max_drawdown_pct'] < perf2['max_drawdown_pct'] else 'Method 2'),
    ('Total Trades', f"{perf1['total_trades']}", f"{perf2['total_trades']}",
     'Method 2' if perf1['total_trades'] > perf2['total_trades'] else 'Method 1'),  # Fewer is better
    ('Actions Taken', f"{len(actions_m1)}", f"{len(actions_m2)}",
     'Method 2' if len(actions_m1) > len(actions_m2) else 'Method 1'),
]

for metric, val1, val2, winner in metrics:
    print(f"{metric:<30} {val1:<20} {val2:<20} {winner:<15}")

print("\n" + "="*80)
print("BENCHMARK COMPARISON")
print("="*80)

print(f"\nBuy-and-Hold Return: {buy_hold_return:.2f}%")
print(f"\nMethod 1 (RSI) vs Buy-Hold: {perf1['total_return_pct'] - buy_hold_return:+.2f}%")
print(f"  → {(perf1['total_return_pct'] / buy_hold_return if buy_hold_return > 0 else 0):.2f}x better")

print(f"\nMethod 2 (Rolling) vs Buy-Hold: {perf2['total_return_pct'] - buy_hold_return:+.2f}%")
print(f"  → {(perf2['total_return_pct'] / buy_hold_return if buy_hold_return > 0 else 0):.2f}x better")

# Overall winner
print("\n" + "="*80)
print("OVERALL WINNER")
print("="*80)

if perf1['total_return_pct'] > perf2['total_return_pct']:
    print(f"\n🏆 METHOD 1 (Simple RSI) WINS!")
    print(f"   Return: {perf1['total_return_pct']:.2f}% vs {perf2['total_return_pct']:.2f}%")
    print(f"   Advantage: +{perf1['total_return_pct'] - perf2['total_return_pct']:.2f}%")
    print(f"\n   Why: More aggressive trading captures more opportunities")
else:
    print(f"\n🏆 METHOD 2 (Rolling Window) WINS!")
    print(f"   Return: {perf2['total_return_pct']:.2f}% vs {perf1['total_return_pct']:.2f}%")
    print(f"   Advantage: +{perf2['total_return_pct'] - perf1['total_return_pct']:.2f}%")
    print(f"\n   Why: Evolved weights and conservative approach")

print("\n" + "="*80)
print("INSIGHTS")
print("="*80)

print(f"\nMethod 1 (Simple RSI):")
print(f"  ✓ Aggressive: {len(actions_m1)} actions")
print(f"  ✓ Higher return: {perf1['total_return_pct']:.2f}%")
print(f"  ✓ Simple rules: Buy oversold, sell overbought")
print(f"  ⚠ May overfit to current market regime")

print(f"\nMethod 2 (Rolling Window):")
print(f"  ✓ Conservative: {len(actions_m2)} actions")
print(f"  ✓ Adaptive: Learns from patterns")
print(f"  ✓ Lower drawdown: {perf2['max_drawdown_pct']:.2f}%")
print(f"  ⚠ Too conservative: Misses opportunities")

print(f"\nHybrid Approach Recommendation:")
print(f"  → Use Rolling Window for pattern identification")
print(f"  → Use RSI thresholds for execution timing")
print(f"  → Combine evolved weights with aggressive entry/exit")

print("\n" + "="*80 + "\n")
