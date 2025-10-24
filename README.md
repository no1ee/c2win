# Neural Trading Simulation with Backward Tracing

An advanced reinforcement learning environment where neural networks learn to trade Ethereum-USD profitably by combining **backward tracing** (hindsight-optimal trade analysis) with deep reinforcement learning.

## Key Innovation: Backward Tracing

**Backward tracing** is a novel training approach that works by:

1. **Retrospective Analysis**: Analyze historical price data to identify trades that would have been profitable in hindsight
2. **Optimal Trade Extraction**: Find perfect entry/exit points by looking backward at price movements
3. **Pattern Recognition**: Use statistical analysis (linear regression, random forest, XGBoost) to identify what market conditions led to those profitable trades
4. **Supervised Pretraining**: Train neural network to predict these hindsight-optimal actions
5. **RL Fine-tuning**: Refine the policy with reinforcement learning in the actual trading environment

### Why Backward Tracing?

Traditional RL agents explore randomly, which is inefficient in trading. Backward tracing provides:
- **Better initialization**: Start with weights that already know profitable patterns
- **Faster convergence**: Skip random exploration of obviously bad actions
- **Interpretability**: Understand what makes a trade profitable through statistical analysis
- **Combined learning**: Merge supervised learning from hindsight with RL's ability to adapt

## Features

### Trading Capabilities
- **Multiple Position Sizes**: Buy/Short at x, 2x, 4x quantity
- **Flexible Closing**: Square positions at 25%, 50%, or 100%
- **Long & Short**: Full support for both directions
- **Real Market Data**: Trains on actual ETH-USD historical data

### Neural Network Architecture
- **LSTM Layers**: Capture temporal patterns in price movements
- **Deep Q-Network**: Learn Q-values for each action
- **Experience Replay**: Improve sample efficiency
- **Target Networks**: Stabilize training

### Statistical Analysis Tools
- **Linear Regression**: Find linear relationships in price movements
- **Random Forest**: Identify important features for trading decisions
- **XGBoost**: Gradient boosting for action prediction
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, etc.

### Data Sources
- **Yahoo Finance**: Historical ETH-USD data with multiple timeframes
- **Binance**: Real-time cryptocurrency data via CCXT
- **Technical Indicators**: Automatically calculated from OHLCV data

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd c2win

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Basic Training with All Features

```bash
# Download data, find optimal trades, train neural network
python main.py --visualize --save-plots
```

### Custom Training Options

```bash
# Use specific date range and interval
python main.py \
    --start-date 2023-01-01 \
    --interval 1h \
    --pretrain-epochs 100 \
    --rl-episodes 200 \
    --visualize

# Skip pretraining and only do RL
python main.py --skip-pretrain --rl-episodes 500

# Only backward tracing analysis (no training)
python main.py --skip-rl --visualize --save-plots

# Save trained model
python main.py --save-model models/eth_trader
```

## How It Works

### Training Pipeline

```
┌─────────────────────────────────────────────────────────┐
│ 1. DATA ACQUISITION                                     │
│    Download real ETH-USD historical data                │
│    Add technical indicators (RSI, MACD, etc.)           │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│ 2. BACKWARD TRACING                                     │
│    • Find local minima/maxima in price                  │
│    • Identify hindsight-optimal entry/exit points       │
│    • Extract profitable trade patterns                  │
│    • Visualize optimal trades on chart                  │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│ 3. STATISTICAL ANALYSIS                                 │
│    • Train XGBoost/Random Forest on optimal trades      │
│    • Identify important features for profitability      │
│    • Create labeled dataset for supervised learning     │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│ 4. SUPERVISED PRETRAINING                               │
│    • Train LSTM neural network on optimal actions       │
│    • Learn to predict profitable entry/exit points      │
│    • Initialize with "smart" weights                    │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│ 5. REINFORCEMENT LEARNING                               │
│    • Fine-tune in actual trading environment            │
│    • Learn to handle transaction costs                  │
│    • Adapt to market conditions                         │
│    • Optimize risk-adjusted returns                     │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│ 6. EVALUATION                                           │
│    • Test on unseen data                                │
│    • Compare vs buy-and-hold                            │
│    • Generate performance metrics                       │
└─────────────────────────────────────────────────────────┘
```

### Action Space

The agent can choose from 13 different actions:

| Action | Description |
|--------|-------------|
| 0 | Hold (do nothing) |
| 1-3 | Buy long position (x, 2x, 4x size) |
| 4-6 | Sell/square long (25%, 50%, 100%) |
| 7-9 | Open short position (x, 2x, 4x size) |
| 10-12 | Cover short (25%, 50%, 100%) |

Position sizes are calculated as percentage of current equity, allowing the agent to learn optimal sizing strategies.

### Observation Space

Each observation includes:
- **Price data**: OHLCV for last 50 timesteps
- **Technical indicators**: RSI, MACD, Bollinger Bands, ATR, moving averages
- **Portfolio state**: Current balance, equity, positions, unrealized P&L
- **Position info**: Number and size of open positions

## Advanced Usage

### Backward Tracing Only

Analyze historical data to find profitable patterns:

```python
from src.environment.data_loader import ETHDataLoader
from src.analysis.backward_tracer import BackwardTracer

# Load data
loader = ETHDataLoader()
df = loader.download_and_cache(source="yahoo", start_date="2023-01-01", interval="1h")
train_df, test_df = loader.prepare_training_data(df)

# Find optimal trades
tracer = BackwardTracer(df=train_df, min_profit_pct=1.0, max_holding_period=100)
optimal_trades = tracer.find_all_optimal_trades()

# Analyze and visualize
stats = tracer.analyze_optimal_trades()
tracer.visualize_optimal_trades(save_path="optimal_trades.png")

# Train statistical models
xgb_results = tracer.train_action_predictor(model_type='xgboost')
rf_results = tracer.train_action_predictor(model_type='random_forest')
```

### Custom Training Environment

```python
from src.environment.trading_env import TradingEnvironment

env = TradingEnvironment(
    df=train_df,
    initial_balance=10000,
    commission_rate=0.001,  # 0.1% per trade
    leverage=1.0,           # No leverage
    base_position_size=0.1, # 10% of capital per trade
    window_size=50          # 50 steps history
)

# Manual trading
state, _ = env.reset()
done = False

while not done:
    action = env.action_space.sample()  # Random action
    state, reward, done, truncated, info = env.step(action)
    env.render()

# Get performance metrics
performance = env.get_episode_performance()
print(f"Return: {performance['total_return_pct']:.2f}%")
print(f"Sharpe Ratio: {performance['sharpe_ratio']:.2f}")
```

### Hybrid Agent Training

```python
from src.agents.hybrid_agent import HybridTradingAgent

# Create agent
agent = HybridTradingAgent(
    state_shape=env.observation_space.shape,
    n_actions=env.action_space.n,
    learning_rate=0.001,
    gamma=0.95,
    epsilon=1.0
)

# Phase 1: Supervised pretraining
agent.pretrain_from_optimal_trades(
    backward_tracer=tracer,
    epochs=50
)

# Phase 2: RL fine-tuning
episode_stats = agent.train(
    env=env,
    episodes=100,
    verbose=True
)

# Save model
agent.save("models/my_trader")

# Load model later
agent = HybridTradingAgent.load("models/my_trader")
```

## Performance Metrics

The system tracks comprehensive metrics:

- **Total Return**: Absolute and percentage returns
- **Sharpe Ratio**: Risk-adjusted returns
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Win Rate**: Percentage of profitable trades
- **Profit Factor**: Ratio of gross profits to gross losses
- **Average Win/Loss**: Mean profit/loss per trade
- **Total Trades**: Number of round-trip trades
- **Commission Costs**: Total transaction fees

## Project Structure

```
c2win/
├── src/
│   ├── environment/
│   │   ├── data_loader.py      # ETH-USD data download & preprocessing
│   │   ├── portfolio.py        # Position & P&L management
│   │   └── trading_env.py      # Gym/Gymnasium environment
│   ├── agents/
│   │   └── hybrid_agent.py     # Backward tracing + RL agent
│   ├── analysis/
│   │   └── backward_tracer.py  # Hindsight-optimal trade finder
│   ├── strategies/             # Trading strategies (planned)
│   └── visualization/          # Charting tools (planned)
├── data/                       # Downloaded market data
├── models/                     # Saved models
├── notebooks/                  # Jupyter notebooks (planned)
├── tests/                      # Unit tests (planned)
├── main.py                     # Main training script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Command Line Arguments

```
Data Arguments:
  --start-date YYYY-MM-DD    Start date for data (default: 2023-01-01)
  --interval {1m,5m,1h,1d}   Data interval (default: 1h)
  --data-source {yahoo,binance} Data source (default: yahoo)
  --force-download           Force fresh data download

Backward Tracing:
  --min-profit FLOAT         Minimum profit % for optimal trades (default: 1.0)
  --max-holding INT          Max holding period (default: 100)

Training:
  --pretrain-epochs INT      Supervised pretraining epochs (default: 50)
  --rl-episodes INT          RL training episodes (default: 100)
  --initial-balance FLOAT    Starting capital (default: 10000)
  --skip-pretrain            Skip supervised pretraining
  --skip-rl                  Skip RL training

Visualization:
  --visualize                Show plots during training
  --save-plots               Save plots to files

Model:
  --save-model PATH          Save trained model
  --load-model PATH          Load pretrained model
```

## Future Enhancements

- **Additional Strategies**: Martingale, reverse martingale, ladder patterns
- **Markov Chains**: Model state transitions and probabilities
- **Game Theory**: Multi-agent training scenarios
- **Live Trading**: Integration with real exchanges (paper trading)
- **Web Dashboard**: Interactive Dash/Plotly dashboard
- **More Indicators**: Ichimoku, Fibonacci, volume profile
- **Multi-Asset**: Trade multiple cryptocurrencies simultaneously
- **Ensemble Methods**: Combine multiple trained agents

## Research Papers & Concepts

This project implements concepts from:
- Deep Q-Networks (DQN) - Mnih et al., 2015
- Imitation Learning / Behavioral Cloning
- Hindsight Experience Replay - Andrychowicz et al., 2017
- Technical Analysis in Algorithmic Trading
- Risk Management and Position Sizing

## License

MIT License

## Contributing

Contributions welcome! Areas of interest:
- Additional trading strategies
- Better reward shaping
- Multi-asset support
- Improved visualizations
- Performance optimizations

## Disclaimer

This is a research and educational project. **DO NOT use this for real trading without extensive testing and risk management.** Cryptocurrency trading involves substantial risk of loss. Past performance does not guarantee future results.

---

**Built with**: Python, TensorFlow, Gymnasium, XGBoost, pandas, NumPy
