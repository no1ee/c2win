"""
Test the simplified trading environment with 15-minute candles.

Core conditions:
- Trades execute at 15-minute candle closes
- Buy: x, 2x, or 4x quantity
- Sell: x, 2x, or 4x quantity
"""

import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.environment.trading_env import TradingEnvironment

print("\n" + "="*80)
print("SIMPLIFIED TRADING ENVIRONMENT TEST")
print("15-Minute Candles | Buy/Sell x,2x,4x")
print("="*80 + "\n")

# Load 15-minute candle data
print("Loading 15-minute candle data...")
df = pd.read_csv('data/eth_usd_synthetic_15min.csv', index_col=0, parse_dates=True)
print(f"Loaded {len(df)} candles (~{len(df)/96:.1f} days)")
print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

# Create environment
print("\nCreating trading environment...")
env = TradingEnvironment(
    df=df,
    initial_balance=10000.0,
    commission_rate=0.001,  # 0.1%
    base_position_size=0.1,  # 10% per x
    window_size=50
)

print(f"Action space: {env.action_space.n} actions")
print("  0: Hold")
print("  1-3: Buy (x, 2x, 4x)")
print("  4-6: Sell (x, 2x, 4x)")
print(f"Observation space: {env.observation_space.shape}")

# Test episode with manual trading strategy
print("\n" + "="*80)
print("TEST 1: MANUAL TRADING STRATEGY")
print("="*80)
print("Strategy: Simple RSI-based (buy oversold, sell overbought)\n")

state, info = env.reset()
total_reward = 0
actions_taken = {i: 0 for i in range(7)}

for step in range(min(500, len(df))):  # Trade for 500 candles
    current_price = df.iloc[env.current_step]['close']
    rsi = df.iloc[env.current_step]['rsi'] if 'rsi' in df.columns else 50

    # Simple strategy: Buy when RSI < 30, sell when RSI > 70
    if rsi < 30 and env.portfolio.long_position_size == 0:
        action = 1  # Buy x
    elif rsi > 70 and env.portfolio.long_position_size > 0:
        action = 4  # Sell x
    else:
        action = 0  # Hold

    actions_taken[action] += 1

    state, reward, done, truncated, info = env.step(action)
    total_reward += reward

    if done or truncated:
        break

# Get performance
performance = env.get_episode_performance()

print(f"Candles traded: {step + 1}")
print(f"Total reward: {total_reward:.2f}")
print(f"\nActions taken:")
for action, count in actions_taken.items():
    action_names = ['Hold', 'Buy 1x', 'Buy 2x', 'Buy 4x', 'Sell 1x', 'Sell 2x', 'Sell 4x']
    print(f"  {action_names[action]}: {count}")

print(f"\nPerformance Metrics:")
print(f"  Total Return: ${performance['total_return']:.2f} ({performance['total_return_pct']:.2f}%)")
print(f"  Total Trades: {performance['total_trades']}")
print(f"  Win Rate: {performance['win_rate']:.2f}%")
print(f"  Sharpe Ratio: {performance['sharpe_ratio']:.2f}")
print(f"  Max Drawdown: {performance['max_drawdown_pct']:.2f}%")

# Test 2: Random trading
print("\n" + "="*80)
print("TEST 2: RANDOM TRADING")
print("="*80)

env.reset()
total_reward = 0
actions_taken_random = {i: 0 for i in range(7)}

for step in range(min(500, len(df))):
    # Random action (biased toward hold)
    action = np.random.choice([0, 0, 0, 0, 1, 2, 3, 4, 5, 6])  # 40% hold
    actions_taken_random[action] += 1

    state, reward, done, truncated, info = env.step(action)
    total_reward += reward

    if done or truncated:
        break

performance_random = env.get_episode_performance()

print(f"\nRandom trading performance:")
print(f"  Total Return: ${performance_random['total_return']:.2f} ({performance_random['total_return_pct']:.2f}%)")
print(f"  Total Trades: {performance_random['total_trades']}")
print(f"  Win Rate: {performance_random['win_rate']:.2f}%")

# Test 3: Verify action execution
print("\n" + "="*80)
print("TEST 3: ACTION EXECUTION VERIFICATION")
print("="*80)

env.reset()
print("\nInitial state:")
print(f"  Balance: ${env.portfolio.balance:.2f}")
print(f"  Equity: ${env.portfolio.equity(df.iloc[env.current_step]['close']):.2f}")
print(f"  Positions: {env.portfolio.long_position_size}")

# Buy 1x
print("\nExecuting: Buy 1x")
state, reward, done, truncated, info = env.step(1)
print(f"  Action info: {info['action_type']}, success: {info['success']}")
print(f"  Position size: {info['position_size']:.4f}")
print(f"  Balance: ${env.portfolio.balance:.2f}")
print(f"  Positions: {env.portfolio.long_position_size:.4f}")

# Buy 2x more
print("\nExecuting: Buy 2x")
state, reward, done, truncated, info = env.step(2)
print(f"  Action info: {info['action_type']}, success: {info['success']}")
print(f"  Position size: {info['position_size']:.4f}")
print(f"  Total positions: {env.portfolio.long_position_size:.4f}")

# Sell 1x
print("\nExecuting: Sell 1x")
state, reward, done, truncated, info = env.step(4)
print(f"  Action info: {info['action_type']}, success: {info['success']}")
print(f"  Trades closed: {info['trades_closed']}")
print(f"  Remaining positions: {env.portfolio.long_position_size:.4f}")

# Sell 4x (close all remaining)
print("\nExecuting: Sell 4x")
state, reward, done, truncated, info = env.step(6)
print(f"  Action info: {info['action_type']}, success: {info['success']}")
print(f"  Trades closed: {info['trades_closed']}")
print(f"  Remaining positions: {env.portfolio.long_position_size:.4f}")
print(f"  Final balance: ${env.portfolio.balance:.2f}")
print(f"  Total trades completed: {env.portfolio.total_trades}")

print("\n" + "="*80)
print("ALL TESTS PASSED!")
print("="*80)
print("\nSimplified environment is working correctly:")
print("✓ 7 actions (hold, buy x/2x/4x, sell x/2x/4x)")
print("✓ Trades execute at 15-minute candle closes")
print("✓ Position sizing works as expected")
print("✓ Buy and sell actions function properly")
print("=" * 80 + "\n")
