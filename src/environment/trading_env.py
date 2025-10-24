"""
Simplified trading environment for reinforcement learning.
Executes trades at 15-minute candle closes only.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Any
from datetime import datetime

from .portfolio import Portfolio


class TradingEnvironment(gym.Env):
    """
    Simplified Ethereum-USD trading environment.

    Core Conditions:
    - Trades execute at 15-minute candle closes
    - Buy: x, 2x, or 4x quantity
    - Sell: x, 2x, or 4x quantity

    Action Space:
        - 0: Hold
        - 1-3: Buy (x, 2x, 4x quantity)
        - 4-6: Sell (x, 2x, 4x quantity)

    Observation Space:
        - Price data (OHLCV) for last N candles
        - Technical indicators
        - Position information
        - Portfolio metrics
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000.0,
        commission_rate: float = 0.001,
        base_position_size: float = 0.1,  # 10% of capital per x
        window_size: int = 50,
        max_steps: Optional[int] = None
    ):
        """
        Initialize trading environment.

        Args:
            df: DataFrame with 15-min OHLCV and indicator data
            initial_balance: Starting capital
            commission_rate: Transaction fee as decimal (0.1% = 0.001)
            base_position_size: Base position size as fraction of capital
            window_size: Number of historical candles in observation
            max_steps: Maximum steps per episode (None = full dataset)
        """
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.commission_rate = commission_rate
        self.base_position_size = base_position_size
        self.window_size = window_size
        self.max_steps = max_steps or len(df)

        # Initialize portfolio
        self.portfolio = Portfolio(
            initial_balance=initial_balance,
            commission_rate=commission_rate,
            leverage=1.0  # No leverage for simplicity
        )

        # Define action space: 0=hold, 1-3=buy(x,2x,4x), 4-6=sell(x,2x,4x)
        self.action_space = spaces.Discrete(7)

        # Define observation space
        self.feature_columns = self._get_feature_columns()
        n_features = len(self.feature_columns) + 4  # +4 for portfolio metrics

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(window_size, n_features),
            dtype=np.float32
        )

        # Episode tracking
        self.current_step = 0
        self.done = False

    def _get_feature_columns(self) -> list:
        """Get list of feature columns from DataFrame."""
        base_cols = ['open', 'high', 'low', 'close', 'volume']
        indicator_cols = [col for col in self.df.columns if col not in base_cols]
        return base_cols + indicator_cols

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation state.

        Returns:
            Array of shape (window_size, n_features)
        """
        # Get historical window of market data (last N candles)
        start_idx = max(0, self.current_step - self.window_size + 1)
        end_idx = self.current_step + 1

        # Use iloc for precise slicing (excludes end_idx)
        window_data = self.df.iloc[start_idx:end_idx][self.feature_columns].values

        # Pad if necessary (at start of episode)
        if len(window_data) < self.window_size:
            padding = np.zeros((self.window_size - len(window_data), len(self.feature_columns)))
            window_data = np.vstack([padding, window_data])
        elif len(window_data) > self.window_size:
            # Take only the last window_size rows if we got too many
            window_data = window_data[-self.window_size:]

        # Normalize prices by current close price
        current_price = self.df.loc[self.current_step, 'close']
        price_indices = [0, 1, 2, 3]  # OHLC columns
        window_data[:, price_indices] = window_data[:, price_indices] / current_price

        # Add portfolio metrics to each timestep
        portfolio_features = self._get_portfolio_features()
        portfolio_repeated = np.tile(portfolio_features, (self.window_size, 1))

        observation = np.hstack([window_data, portfolio_repeated])

        return observation.astype(np.float32)

    def _get_portfolio_features(self) -> np.ndarray:
        """Get current portfolio state features."""
        current_price = self.df.loc[self.current_step, 'close']

        features = np.array([
            self.portfolio.balance / self.initial_balance,  # Normalized balance
            self.portfolio.equity(current_price) / self.initial_balance,  # Normalized equity
            self.portfolio.long_position_size,  # Long position quantity
            self.portfolio.unrealized_pnl(current_price) / self.initial_balance,  # Normalized unrealized P&L
        ])

        return features

    def _calculate_position_size(
        self,
        multiplier: float,
        current_price: float
    ) -> float:
        """
        Calculate position size based on multiplier.

        Args:
            multiplier: 1, 2, or 4
            current_price: Current market price (candle close)

        Returns:
            Position size in quantity
        """
        equity = self.portfolio.equity(current_price)
        capital_to_use = equity * self.base_position_size * multiplier
        quantity = capital_to_use / current_price

        return quantity

    def _execute_action(self, action: int) -> Dict[str, Any]:
        """
        Execute trading action at candle close.

        Args:
            action: Action index (0-6)

        Returns:
            Dict with execution details
        """
        # All trades execute at the close price of the current 15-min candle
        current_price = self.df.loc[self.current_step, 'close']
        timestamp = self.df.index[self.current_step] if hasattr(self.df.index[0], 'timestamp') else datetime.now()

        info = {
            'action_type': 'hold',
            'success': True,
            'position_size': 0,
            'price': current_price
        }

        # Action 0: Hold
        if action == 0:
            pass

        # Actions 1-3: Buy (x, 2x, 4x)
        elif 1 <= action <= 3:
            multiplier = [1, 2, 4][action - 1]
            size = self._calculate_position_size(multiplier, current_price)

            success = self.portfolio.open_position('long', size, current_price, timestamp)

            info.update({
                'action_type': f'buy_{multiplier}x',
                'success': success,
                'position_size': size if success else 0
            })

        # Actions 4-6: Sell (x, 2x, 4x)
        elif 4 <= action <= 6:
            multiplier = [1, 2, 4][action - 4]
            size = self._calculate_position_size(multiplier, current_price)

            # Close long positions up to the requested size
            remaining_to_close = size
            closed_trades = []

            # Close positions FIFO (first in, first out)
            # Always use index 0 because positions shift after each close
            while remaining_to_close > 0 and len(self.portfolio.positions) > 0:
                # Find first long position
                long_pos_idx = None
                for idx, pos in enumerate(self.portfolio.positions):
                    if pos.type == 'long':
                        long_pos_idx = idx
                        break

                if long_pos_idx is None:
                    break  # No more long positions

                pos = self.portfolio.positions[long_pos_idx]

                # Close this position (fully or partially)
                close_size = min(pos.size, remaining_to_close)
                trade = self.portfolio.close_position(long_pos_idx, current_price, timestamp, close_size)

                if trade:
                    closed_trades.append(trade)
                    remaining_to_close -= close_size

            info.update({
                'action_type': f'sell_{multiplier}x',
                'success': len(closed_trades) > 0,
                'trades_closed': len(closed_trades),
                'size_closed': size - remaining_to_close
            })

        return info

    def _calculate_reward(self, prev_equity: float, current_equity: float) -> float:
        """
        Calculate reward for the current step.

        Reward based on:
        - Change in equity (profit/loss)
        - Risk-adjusted returns
        - Drawdown penalty
        """
        # Equity change reward
        equity_change = current_equity - prev_equity
        equity_return = equity_change / prev_equity if prev_equity > 0 else 0

        # Scale up for learning
        reward = equity_return * 100

        # Penalize drawdown from peak
        max_equity = max(self.portfolio.equity_curve)
        drawdown = (max_equity - current_equity) / max_equity if max_equity > 0 else 0
        reward -= drawdown * 10

        return reward

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step (one 15-min candle) in the environment.

        Args:
            action: Action to take at candle close

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        current_price = self.df.loc[self.current_step, 'close']
        prev_equity = self.portfolio.equity(current_price)

        # Execute action at candle close
        action_info = self._execute_action(action)

        # Move to next candle
        self.current_step += 1

        # Check if episode is done
        terminated = False
        truncated = False

        if self.current_step >= len(self.df) - 1:
            terminated = True

        if self.current_step >= self.max_steps:
            truncated = True

        # Get new state
        if not (terminated or truncated):
            observation = self._get_observation()
            current_price = self.df.loc[self.current_step, 'close']
        else:
            observation = self._get_observation()

        # Update portfolio
        self.portfolio.update(current_price)

        # Calculate reward
        current_equity = self.portfolio.equity(current_price)
        reward = self._calculate_reward(prev_equity, current_equity)

        # Prepare info
        info = {
            **action_info,
            'step': self.current_step,
            'candle': self.current_step,  # Candle number
            'price': current_price,
            'equity': current_equity,
            'balance': self.portfolio.balance,
            'positions': len(self.portfolio.positions),
            'total_trades': self.portfolio.total_trades
        }

        # Check for bankruptcy
        if current_equity <= 0:
            terminated = True
            reward = -100  # Large penalty

        return observation, reward, terminated, truncated, info

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state."""
        super().reset(seed=seed)

        self.current_step = self.window_size - 1  # Start after window
        self.portfolio.reset()

        observation = self._get_observation()

        info = {
            'step': self.current_step,
            'candle': self.current_step,
            'price': self.df.loc[self.current_step, 'close']
        }

        return observation, info

    def render(self, mode='human'):
        """Render current state."""
        current_price = self.df.loc[self.current_step, 'close']
        equity = self.portfolio.equity(current_price)

        print(f"\n{'='*60}")
        print(f"Candle: {self.current_step}/{len(self.df)}")
        print(f"Price: ${current_price:.2f}")
        print(f"Balance: ${self.portfolio.balance:.2f}")
        print(f"Equity: ${equity:.2f}")
        print(f"Return: {((equity / self.initial_balance - 1) * 100):.2f}%")
        print(f"Long Positions: {self.portfolio.long_position_size:.4f}")
        print(f"Total Trades: {self.portfolio.total_trades}")
        print(f"{'='*60}\n")

    def get_episode_performance(self) -> Dict:
        """Get performance metrics for completed episode."""
        return self.portfolio.get_performance_metrics()
