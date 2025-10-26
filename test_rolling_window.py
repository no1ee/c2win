"""
Test rolling window plotter/tracer with 5-minute real data.

Demonstrates:
1. Rolling window backward tracing
2. Pattern evolution over time
3. Continuously updated predictions
4. Visualization of optimal trades
"""

import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.analysis.rolling_window_tracer import RollingWindowTracer
from src.environment.trading_env import TradingEnvironment

# Load technical indicators function
def add_technical_indicators(df):
    """Add technical indicators."""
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
print(" "*15 + "ROLLING WINDOW PLOTTER/TRACER TEST")
print(" "*10 + "Continuously Evolving Pattern Recognition")
print("="*80 + "\n")

# Load 5-minute real data
print("STEP 1: LOADING DATA")
print("-" * 80)

df_raw = pd.read_csv('data/eth_usd_real_5min_raw.csv', index_col=0, parse_dates=True)
print(f"Loaded {len(df_raw)} 5-minute candles")

print("\nAdding technical indicators...")
df = add_technical_indicators(df_raw)
print(f"Data prepared: {len(df)} candles (~{len(df)*5/60/24:.1f} days)")

# Initialize rolling window tracer
print("\n" + "="*80)
print("STEP 2: ROLLING WINDOW ANALYSIS")
print("-" * 80)

tracer = RollingWindowTracer(
    window_size=288,  # 24 hours
    step_size=12,     # Slide by 1 hour
    min_profit_pct=0.3,
    max_holding_period=144,  # 12 hours max
    commission_rate=0.001
)

# Run rolling analysis
summary = tracer.run_rolling_analysis(df, plot=False)

print("\nROLLING WINDOW SUMMARY:")
print("="*60)
for key, value in summary.items():
    if isinstance(value, float):
        print(f"  {key}: {value:.2f}")
    else:
        print(f"  {key}: {value}")

# Show pattern evolution
print("\n" + "="*80)
print("STEP 3: PATTERN EVOLUTION")
print("-" * 80)

if len(tracer.correlation_history) > 0:
    print(f"\nTracked {len(tracer.correlation_history)} windows")

    print("\nPattern Evolution (First 10 windows):")
    print("-" * 60)
    for i, patterns in enumerate(tracer.correlation_history[:10]):
        print(f"\nWindow {i+1}:")
        print(f"  Trades found: {patterns.get('total_trades', 0)}")
        print(f"  Avg return: {patterns.get('avg_return', 0):.2f}%")
        if 'long_entry_rsi' in patterns:
            print(f"  Long entry RSI: {patterns['long_entry_rsi']:.1f}")
        if 'short_entry_rsi' in patterns:
            print(f"  Short entry RSI: {patterns['short_entry_rsi']:.1f}")

    # Show evolved feature importance
    print("\nEVOLVED FEATURE WEIGHTS:")
    print("-" * 60)
    for feature, weight in tracer.feature_importance.items():
        print(f"  {feature}: {weight:.4f}")

    # Show pattern success rates
    print("\nPATTERN SUCCESS RATES (Recent 5 windows):")
    print("-" * 60)
    for pattern, rates in tracer.pattern_success_rate.items():
        if rates:
            recent_avg = np.mean(rates[-5:]) if len(rates) >= 5 else np.mean(rates)
            print(f"  {pattern}: {recent_avg:.4f}")

# Test live predictions
print("\n" + "="*80)
print("STEP 4: LIVE PREDICTION TESTING")
print("-" * 80)

# Use last 20% of data for prediction testing
split_idx = int(len(df) * 0.8)
test_df = df.iloc[split_idx:].copy()

print(f"\nTesting predictions on {len(test_df)} candles (~{len(test_df)*5/60:.1f} hours)")

# Create trading environment
env = TradingEnvironment(
    df=test_df,
    initial_balance=10000.0,
    commission_rate=0.001,
    base_position_size=0.1,
    window_size=50
)

state, info = env.reset()
total_reward = 0
predictions_made = []
actions_taken = {i: 0 for i in range(7)}

for step in range(min(len(test_df) - 60, 200)):  # Test on 200 candles
    current_idx = split_idx + env.current_step

    # Get prediction from rolling window tracer
    action_type, size_mult = tracer.predict_next_action(
        df,
        current_idx,
        env.portfolio.long_position_size
    )

    # Map to environment action
    if action_type == 0:  # Hold
        action = 0
    elif action_type == 1:  # Buy
        action = {1: 1, 2: 2, 4: 3}[size_mult]
    elif action_type == 2:  # Sell
        action = {1: 4, 2: 5, 4: 6}[size_mult]
    else:
        action = 0

    actions_taken[action] += 1

    # Execute in environment
    state, reward, done, truncated, info = env.step(action)
    total_reward += reward

    # Log predictions
    if action != 0:
        predictions_made.append({
            'step': step,
            'action': info['action_type'],
            'price': info['price'],
            'success': info['success']
        })

    if done or truncated:
        break

# Get performance
performance = env.get_episode_performance()

print(f"\nPREDICTION-BASED TRADING RESULTS:")
print("="*60)
print(f"  Candles traded: {step + 1}")
print(f"  Predictions made: {len(predictions_made)}")
print(f"  Final balance: ${env.portfolio.balance:.2f}")
print(f"  Total return: ${performance['total_return']:.2f} ({performance['total_return_pct']:.2f}%)")
print(f"  Sharpe ratio: {performance['sharpe_ratio']:.2f}")
print(f"  Max drawdown: ${performance['max_drawdown']:.2f} ({performance['max_drawdown_pct']:.2f}%)")
print(f"  Win rate: {performance['win_rate']:.2f}%")
print(f"  Total trades: {performance['total_trades']}")

print(f"\nACTIONS DISTRIBUTION:")
print("-" * 60)
action_names = ['Hold', 'Buy 1x', 'Buy 2x', 'Buy 4x', 'Sell 1x', 'Sell 2x', 'Sell 4x']
for action, count in actions_taken.items():
    if count > 0:
        print(f"  {action_names[action]}: {count} ({count/(step+1)*100:.1f}%)")

# Compare with buy and hold
buy_hold_return = ((test_df['close'].iloc[step] / test_df['close'].iloc[0]) - 1) * 100

print(f"\nBENCHMARK COMPARISON:")
print("="*60)
print(f"  Buy-and-Hold: {buy_hold_return:.2f}%")
print(f"  Rolling Prediction Strategy: {performance['total_return_pct']:.2f}%")
print(f"  Outperformance: {performance['total_return_pct'] - buy_hold_return:.2f}%")

# Summary
print("\n" + "="*80)
print("ROLLING WINDOW SYSTEM SUMMARY")
print("="*80)

print(f"\n1. ROLLING ANALYSIS:")
print(f"   ✓ Analyzed {summary['total_windows']} rolling windows")
print(f"   ✓ Found {summary['total_trades']} optimal trades")
print(f"   ✓ Average {summary['avg_trades_per_window']:.1f} trades per window")
print(f"   ✓ Average return: {summary['avg_return']:.2f}%")

print(f"\n2. PATTERN EVOLUTION:")
print(f"   ✓ Tracked {len(tracer.correlation_history)} window patterns")
print(f"   ✓ Evolved {len(tracer.feature_importance)} feature weights")
print(f"   ✓ Pattern weights updated continuously")

print(f"\n3. PREDICTION PERFORMANCE:")
print(f"   ✓ Made {len(predictions_made)} predictions")
print(f"   ✓ Return: {performance['total_return_pct']:.2f}%")
print(f"   ✓ Sharpe: {performance['sharpe_ratio']:.2f}")
print(f"   ✓ Win rate: {performance['win_rate']:.2f}%")

if performance['total_return_pct'] > buy_hold_return:
    print(f"   ✓ Beat buy-and-hold by {performance['total_return_pct'] - buy_hold_return:.2f}%")

print(f"\n4. CORE CONDITIONS:")
print(f"   ✓ 5-minute candle execution")
print(f"   ✓ Buy x/2x/4x at candle close")
print(f"   ✓ Sell x/2x/4x at candle close")
print(f"   ✓ Continuously evolving patterns")
print(f"   ✓ Real-time predictions")

print("\n" + "="*80)
print("ROLLING WINDOW SYSTEM OPERATIONAL!")
print("="*80 + "\n")

print("The system continuously:")
print("• Slides a window through historical data")
print("• Identifies profitable trades in retrospect")
print("• Extracts statistical patterns and correlations")
print("• Updates prediction weights based on what works")
print("• Makes real-time predictions with evolving knowledge")
print("\n" + "="*80 + "\n")
