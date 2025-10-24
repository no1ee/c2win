"""
Trading environment for reinforcement learning.
Implements Gymnasium/Gym interface for neural network training.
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
    Ethereum-USD trading environment with multiple position sizing options.

    Action Space:
        - 0: Hold
        - 1-3: Buy (x, 2x, 4x quantity)
        - 4-6: Sell/Square (25%, 50%, 100% of long positions)
        - 7-9: Short (x, 2x, 4x quantity)
        - 10-12: Cover (25%, 50%, 100% of short positions)

    Observation Space:
        - Price data (OHLCV)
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
        leverage: float = 1.0,
        base_position_size: float = 0.1,  # 10% of capital
        window_size: int = 50,
        max_steps: Optional[int] = None
    ):
        """
        Initialize trading environment.

        Args:
            df: DataFrame with OHLCV and indicator data
            initial_balance: Starting capital
            commission_rate: Transaction fee as decimal
            leverage: Maximum leverage
            base_position_size: Base position size as fraction of capital
            window_size: Number of historical steps in observation
            max_steps: Maximum steps per episode (None = full dataset)
        """
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.commission_rate = commission_rate
        self.leverage = leverage
        self.base_position_size = base_position_size
        self.window_size = window_size
        self.max_steps = max_steps or len(df)

        # Initialize portfolio
        self.portfolio = Portfolio(
            initial_balance=initial_balance,
            commission_rate=commission_rate,
            leverage=leverage
        )

        # Define action space
        # 0=hold, 1-3=buy(x,2x,4x), 4-6=sell(25%,50%,100%),
        # 7-9=short(x,2x,4x), 10-12=cover(25%,50%,100%)
        self.action_space = spaces.Discrete(13)

        # Define observation space
        # We'll include: price features + indicators + position info
        self.feature_columns = self._get_feature_columns()
        n_features = len(self.feature_columns) + 6  # +6 for portfolio metrics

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
        # Basic OHLCV
        base_cols = ['open', 'high', 'low', 'close', 'volume']

        # Add all other columns as features (indicators)
        indicator_cols = [col for col in self.df.columns if col not in base_cols]

        return base_cols + indicator_cols

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation state.

        Returns:
            Array of shape (window_size, n_features)
        """
        # Get historical window of market data
        start_idx = max(0, self.current_step - self.window_size + 1)
        end_idx = self.current_step + 1

        window_data = self.df.loc[start_idx:end_idx, self.feature_columns].values

        # Pad if necessary
        if len(window_data) < self.window_size:
            padding = np.zeros((self.window_size - len(window_data), len(self.feature_columns)))
            window_data = np.vstack([padding, window_data])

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
            self.portfolio.short_position_size,  # Short position quantity
            self.portfolio.unrealized_pnl(current_price) / self.initial_balance,  # Normalized unrealized P&L
            len(self.portfolio.positions) / 10.0,  # Number of open positions (normalized)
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
            current_price: Current market price

        Returns:
            Position size in quantity
        """
        equity = self.portfolio.equity(current_price)
        capital_to_use = equity * self.base_position_size * multiplier
        quantity = capital_to_use / current_price

        return quantity

    def _execute_action(self, action: int) -> Dict[str, Any]:
        """
        Execute trading action.

        Args:
            action: Action index (0-12)

        Returns:
            Dict with execution details
        """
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

        # Actions 4-6: Sell/Square (25%, 50%, 100%)
        elif 4 <= action <= 6:
            percentages = [0.25, 0.50, 1.0]
            pct = percentages[action - 4]

            # Close long positions
            long_positions = [i for i, p in enumerate(self.portfolio.positions) if p.type == 'long']
            closed_trades = []

            for pos_idx in reversed(long_positions):  # Close in reverse to maintain indices
                pos = self.portfolio.positions[pos_idx]
                close_size = pos.size * pct

                trade = self.portfolio.close_position(pos_idx, current_price, timestamp, close_size)
                if trade:
                    closed_trades.append(trade)

            info.update({
                'action_type': f'sell_{int(pct*100)}pct',
                'success': len(closed_trades) > 0,
                'trades_closed': len(closed_trades)
            })

        # Actions 7-9: Short (x, 2x, 4x)
        elif 7 <= action <= 9:
            multiplier = [1, 2, 4][action - 7]
            size = self._calculate_position_size(multiplier, current_price)

            success = self.portfolio.open_position('short', size, current_price, timestamp)

            info.update({
                'action_type': f'short_{multiplier}x',
                'success': success,
                'position_size': size if success else 0
            })

        # Actions 10-12: Cover (25%, 50%, 100%)
        elif 10 <= action <= 12:
            percentages = [0.25, 0.50, 1.0]
            pct = percentages[action - 10]

            # Close short positions
            short_positions = [i for i, p in enumerate(self.portfolio.positions) if p.type == 'short']
            closed_trades = []

            for pos_idx in reversed(short_positions):
                pos = self.portfolio.positions[pos_idx]
                close_size = pos.size * pct

                trade = self.portfolio.close_position(pos_idx, current_price, timestamp, close_size)
                if trade:
                    closed_trades.append(trade)

            info.update({
                'action_type': f'cover_{int(pct*100)}pct',
                'success': len(closed_trades) > 0,
                'trades_closed': len(closed_trades)
            })

        return info

    def _calculate_reward(self, prev_equity: float, current_equity: float) -> float:
        """
        Calculate reward for the current step.

        Reward is based on:
        - Change in equity
        - Risk-adjusted returns
        - Penalty for excessive trading
        """
        # Equity change reward
        equity_change = current_equity - prev_equity
        equity_return = equity_change / prev_equity if prev_equity > 0 else 0

        # Sharpe-like reward (penalize volatility)
        reward = equity_return * 100  # Scale up

        # Penalize excessive drawdown
        max_equity = max(self.portfolio.equity_curve)
        drawdown = (max_equity - current_equity) / max_equity if max_equity > 0 else 0
        reward -= drawdown * 10

        # Small penalty for holding too many positions (encourage focused trading)
        position_penalty = len(self.portfolio.positions) * 0.01
        reward -= position_penalty

        return reward

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            action: Action to take

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        current_price = self.df.loc[self.current_step, 'close']
        prev_equity = self.portfolio.equity(current_price)

        # Execute action
        action_info = self._execute_action(action)

        # Move to next step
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
            observation = self._get_observation()  # Final observation

        # Update portfolio
        self.portfolio.update(current_price)

        # Calculate reward
        current_equity = self.portfolio.equity(current_price)
        reward = self._calculate_reward(prev_equity, current_equity)

        # Prepare info
        info = {
            **action_info,
            'step': self.current_step,
            'price': current_price,
            'equity': current_equity,
            'balance': self.portfolio.balance,
            'positions': len(self.portfolio.positions),
            'total_trades': self.portfolio.total_trades
        }

        # Check for bankruptcy
        if current_equity <= 0:
            terminated = True
            reward = -100  # Large penalty for going bankrupt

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
            'price': self.df.loc[self.current_step, 'close']
        }

        return observation, info

    def render(self, mode='human'):
        """Render current state."""
        current_price = self.df.loc[self.current_step, 'close']
        equity = self.portfolio.equity(current_price)

        print(f"\n{'='*60}")
        print(f"Step: {self.current_step}/{len(self.df)}")
        print(f"Price: ${current_price:.2f}")
        print(f"Balance: ${self.portfolio.balance:.2f}")
        print(f"Equity: ${equity:.2f}")
        print(f"Return: {((equity / self.initial_balance - 1) * 100):.2f}%")
        print(f"Positions: {len(self.portfolio.positions)} "
              f"(Long: {self.portfolio.long_position_size:.4f}, "
              f"Short: {self.portfolio.short_position_size:.4f})")
        print(f"Total Trades: {self.portfolio.total_trades}")
        print(f"{'='*60}\n")

    def get_episode_performance(self) -> Dict:
        """Get performance metrics for completed episode."""
        return self.portfolio.get_performance_metrics()
