"""
Backward tracing: Identify optimal trades in hindsight and learn from them.

This module analyzes historical data to find profitable entry/exit points,
then uses supervised learning to train models to predict those optimal actions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb


@dataclass
class OptimalTrade:
    """Represents a hindsight-optimal trade."""
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    trade_type: str  # 'long' or 'short'
    return_pct: float
    holding_period: int
    entry_features: np.ndarray
    exit_features: np.ndarray


class BackwardTracer:
    """
    Analyze price data to find optimal trades in retrospect,
    then learn patterns that predict those profitable actions.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        min_profit_pct: float = 1.0,  # Minimum 1% profit
        max_holding_period: int = 100,  # Max steps to hold
        commission_rate: float = 0.001
    ):
        """
        Initialize backward tracer.

        Args:
            df: DataFrame with OHLCV and indicator data
            min_profit_pct: Minimum profit percentage to consider a trade
            max_holding_period: Maximum holding period for trades
            commission_rate: Transaction cost
        """
        self.df = df.reset_index(drop=True)
        self.min_profit_pct = min_profit_pct
        self.max_holding_period = max_holding_period
        self.commission_rate = commission_rate

        self.optimal_long_trades: List[OptimalTrade] = []
        self.optimal_short_trades: List[OptimalTrade] = []
        self.all_optimal_trades: List[OptimalTrade] = []

        # Models for predicting actions
        self.entry_model = None
        self.exit_model = None
        self.position_size_model = None

    def find_local_extrema(
        self,
        window: int = 10,
        order: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find local minima (potential long entry) and maxima (potential short entry).

        Args:
            window: Rolling window for smoothing
            order: Order parameter for extrema detection

        Returns:
            Tuple of (local_min_indices, local_max_indices)
        """
        prices = self.df['close'].values

        # Smooth prices to reduce noise
        price_series = pd.Series(prices)
        smoothed = price_series.rolling(window=window, center=True).mean().fillna(method='bfill').fillna(method='ffill')

        # Find local minima and maxima
        local_min = argrelextrema(smoothed.values, np.less, order=order)[0]
        local_max = argrelextrema(smoothed.values, np.greater, order=order)[0]

        return local_min, local_max

    def find_optimal_long_trades(self) -> List[OptimalTrade]:
        """
        Find optimal long trades (buy at local min, sell at higher price).

        Returns:
            List of optimal long trades
        """
        trades = []
        prices = self.df['close'].values

        # Find potential entry points (local minima)
        local_min, _ = self.find_local_extrema()

        for entry_idx in local_min:
            if entry_idx >= len(prices) - 10:  # Need room for exit
                continue

            entry_price = prices[entry_idx]
            best_exit_idx = None
            best_return = -np.inf

            # Look forward for best exit point
            for exit_idx in range(entry_idx + 1, min(entry_idx + self.max_holding_period, len(prices))):
                exit_price = prices[exit_idx]

                # Calculate return accounting for commission
                gross_return = (exit_price / entry_price - 1) * 100
                net_return = gross_return - (self.commission_rate * 2 * 100)  # Entry + exit commission

                # Check if this is better than our current best
                if net_return > best_return:
                    best_return = net_return
                    best_exit_idx = exit_idx

                # Also consider if price started dropping significantly (stop loss scenario)
                if exit_price < entry_price * 0.95:  # 5% drop
                    break

            # If we found a profitable trade
            if best_exit_idx and best_return >= self.min_profit_pct:
                trade = OptimalTrade(
                    entry_idx=entry_idx,
                    exit_idx=best_exit_idx,
                    entry_price=entry_price,
                    exit_price=prices[best_exit_idx],
                    trade_type='long',
                    return_pct=best_return,
                    holding_period=best_exit_idx - entry_idx,
                    entry_features=self._get_features_at_step(entry_idx),
                    exit_features=self._get_features_at_step(best_exit_idx)
                )
                trades.append(trade)

        return trades

    def find_optimal_short_trades(self) -> List[OptimalTrade]:
        """
        Find optimal short trades (short at local max, cover at lower price).

        Returns:
            List of optimal short trades
        """
        trades = []
        prices = self.df['close'].values

        # Find potential entry points (local maxima)
        _, local_max = self.find_local_extrema()

        for entry_idx in local_max:
            if entry_idx >= len(prices) - 10:
                continue

            entry_price = prices[entry_idx]
            best_exit_idx = None
            best_return = -np.inf

            # Look forward for best exit point (lower price)
            for exit_idx in range(entry_idx + 1, min(entry_idx + self.max_holding_period, len(prices))):
                exit_price = prices[exit_idx]

                # Calculate return for short (profit when price drops)
                gross_return = (entry_price / exit_price - 1) * 100
                net_return = gross_return - (self.commission_rate * 2 * 100)

                if net_return > best_return:
                    best_return = net_return
                    best_exit_idx = exit_idx

                # Stop loss for shorts (price rising too much)
                if exit_price > entry_price * 1.05:  # 5% rise
                    break

            if best_exit_idx and best_return >= self.min_profit_pct:
                trade = OptimalTrade(
                    entry_idx=entry_idx,
                    exit_idx=best_exit_idx,
                    entry_price=entry_price,
                    exit_price=prices[best_exit_idx],
                    trade_type='short',
                    return_pct=best_return,
                    holding_period=best_exit_idx - entry_idx,
                    entry_features=self._get_features_at_step(entry_idx),
                    exit_features=self._get_features_at_step(best_exit_idx)
                )
                trades.append(trade)

        return trades

    def find_all_optimal_trades(self) -> List[OptimalTrade]:
        """Find all optimal trades (both long and short)."""
        print("Finding optimal long trades...")
        self.optimal_long_trades = self.find_optimal_long_trades()
        print(f"Found {len(self.optimal_long_trades)} optimal long trades")

        print("Finding optimal short trades...")
        self.optimal_short_trades = self.find_optimal_short_trades()
        print(f"Found {len(self.optimal_short_trades)} optimal short trades")

        self.all_optimal_trades = self.optimal_long_trades + self.optimal_short_trades
        self.all_optimal_trades.sort(key=lambda t: t.entry_idx)

        return self.all_optimal_trades

    def _get_features_at_step(self, step: int) -> np.ndarray:
        """Extract features at a specific step."""
        # Get all numeric columns except the target
        feature_cols = [col for col in self.df.columns if self.df[col].dtype in [np.float64, np.float32, np.int64]]

        features = self.df.loc[step, feature_cols].values
        return features

    def create_training_dataset(
        self,
        lookback: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create supervised learning dataset from optimal trades.

        Args:
            lookback: Number of steps to look back for features

        Returns:
            Tuple of (X, y_action, y_position_size)
            - X: Features at each timestep
            - y_action: Target action (0=hold, 1=buy, 2=sell, 3=short, 4=cover)
            - y_position_size: Target position size (0=none, 1=x, 2=2x, 3=4x)
        """
        n_steps = len(self.df)
        n_features = len(self._get_features_at_step(0))

        # Initialize labels as "hold" (0)
        y_action = np.zeros(n_steps, dtype=int)
        y_position_size = np.zeros(n_steps, dtype=int)

        # Mark entry and exit points based on optimal trades
        for trade in self.all_optimal_trades:
            # Entry action
            if trade.trade_type == 'long':
                y_action[trade.entry_idx] = 1  # Buy
            else:  # short
                y_action[trade.entry_idx] = 3  # Short

            # Position size based on return potential
            if trade.return_pct > 5.0:
                y_position_size[trade.entry_idx] = 3  # 4x
            elif trade.return_pct > 3.0:
                y_position_size[trade.entry_idx] = 2  # 2x
            else:
                y_position_size[trade.entry_idx] = 1  # 1x

            # Exit action
            if trade.trade_type == 'long':
                y_action[trade.exit_idx] = 2  # Sell
            else:
                y_action[trade.exit_idx] = 4  # Cover

        # Create feature matrix with lookback
        X = []
        for i in range(lookback, n_steps):
            # Get features from current and past steps
            features_window = []
            for j in range(i - lookback, i + 1):
                features_window.extend(self._get_features_at_step(j))
            X.append(features_window)

        X = np.array(X)
        y_action = y_action[lookback:]
        y_position_size = y_position_size[lookback:]

        print(f"\nTraining dataset created:")
        print(f"Samples: {len(X)}")
        print(f"Features per sample: {X.shape[1]}")
        print(f"Action distribution: {np.bincount(y_action)}")

        return X, y_action, y_position_size

    def train_action_predictor(
        self,
        model_type: str = 'xgboost',
        test_split: float = 0.2
    ) -> Dict:
        """
        Train a model to predict optimal actions.

        Args:
            model_type: Type of model ('xgboost', 'random_forest', 'logistic')
            test_split: Fraction of data for testing

        Returns:
            Dictionary with training results
        """
        print(f"\nTraining {model_type} action predictor...")

        # Create dataset
        X, y_action, y_position_size = self.create_training_dataset()

        # Split into train/test
        split_idx = int(len(X) * (1 - test_split))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y_action[:split_idx], y_action[split_idx:]

        # Train model
        if model_type == 'xgboost':
            self.entry_model = xgb.XGBClassifier(
                max_depth=6,
                n_estimators=100,
                learning_rate=0.1,
                objective='multi:softmax',
                num_class=5
            )
        elif model_type == 'random_forest':
            self.entry_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        elif model_type == 'logistic':
            self.entry_model = LogisticRegression(
                max_iter=1000,
                multi_class='multinomial'
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.entry_model.fit(X_train, y_train)

        # Evaluate
        train_acc = self.entry_model.score(X_train, y_train)
        test_acc = self.entry_model.score(X_test, y_test)

        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Testing accuracy: {test_acc:.4f}")

        # Get feature importance if available
        feature_importance = None
        if hasattr(self.entry_model, 'feature_importances_'):
            feature_importance = self.entry_model.feature_importances_

        return {
            'model': self.entry_model,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'feature_importance': feature_importance
        }

    def analyze_optimal_trades(self) -> pd.DataFrame:
        """
        Statistical analysis of optimal trades.

        Returns:
            DataFrame with trade statistics
        """
        if not self.all_optimal_trades:
            self.find_all_optimal_trades()

        stats = []
        for trade in self.all_optimal_trades:
            stats.append({
                'entry_idx': trade.entry_idx,
                'exit_idx': trade.exit_idx,
                'type': trade.trade_type,
                'entry_price': trade.entry_price,
                'exit_price': trade.exit_price,
                'return_pct': trade.return_pct,
                'holding_period': trade.holding_period,
                'entry_rsi': self.df.loc[trade.entry_idx, 'rsi'] if 'rsi' in self.df.columns else None,
                'entry_macd': self.df.loc[trade.entry_idx, 'macd'] if 'macd' in self.df.columns else None,
            })

        df_stats = pd.DataFrame(stats)

        print("\n" + "="*60)
        print("OPTIMAL TRADES ANALYSIS")
        print("="*60)
        print(f"Total optimal trades: {len(df_stats)}")
        print(f"Long trades: {len(df_stats[df_stats['type'] == 'long'])}")
        print(f"Short trades: {len(df_stats[df_stats['type'] == 'short'])}")
        print(f"\nAverage return: {df_stats['return_pct'].mean():.2f}%")
        print(f"Median return: {df_stats['return_pct'].median():.2f}%")
        print(f"Best return: {df_stats['return_pct'].max():.2f}%")
        print(f"\nAverage holding period: {df_stats['holding_period'].mean():.1f} steps")
        print(f"Median holding period: {df_stats['holding_period'].median():.1f} steps")

        if 'entry_rsi' in df_stats.columns and df_stats['entry_rsi'].notna().any():
            print(f"\nAverage entry RSI: {df_stats['entry_rsi'].mean():.2f}")
            print(f"Long entry RSI: {df_stats[df_stats['type'] == 'long']['entry_rsi'].mean():.2f}")
            print(f"Short entry RSI: {df_stats[df_stats['type'] == 'short']['entry_rsi'].mean():.2f}")

        return df_stats

    def visualize_optimal_trades(
        self,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        save_path: Optional[str] = None
    ):
        """
        Visualize optimal trades on price chart.

        Args:
            start_idx: Start index for visualization
            end_idx: End index (None = end of data)
            save_path: Path to save figure (None = display only)
        """
        if not self.all_optimal_trades:
            self.find_all_optimal_trades()

        if end_idx is None:
            end_idx = len(self.df)

        # Filter trades in the range
        trades_in_range = [t for t in self.all_optimal_trades
                          if start_idx <= t.entry_idx < end_idx]

        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)

        # Plot price
        prices = self.df['close'].iloc[start_idx:end_idx]
        ax1.plot(prices.index, prices.values, 'b-', alpha=0.7, linewidth=1)

        # Plot optimal trades
        for trade in trades_in_range:
            color = 'green' if trade.trade_type == 'long' else 'red'
            marker_entry = '^' if trade.trade_type == 'long' else 'v'

            # Entry point
            ax1.scatter(trade.entry_idx, trade.entry_price,
                       color=color, marker=marker_entry, s=100, zorder=5,
                       label=f'{trade.trade_type.capitalize()} entry' if trade == trades_in_range[0] else '')

            # Exit point
            ax1.scatter(trade.exit_idx, trade.exit_price,
                       color=color, marker='x', s=100, zorder=5)

            # Draw line connecting entry to exit
            ax1.plot([trade.entry_idx, trade.exit_idx],
                    [trade.entry_price, trade.exit_price],
                    color=color, alpha=0.3, linestyle='--')

        ax1.set_ylabel('Price (USD)', fontsize=12)
        ax1.set_title('Optimal Trades Identified by Backward Tracing', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot returns histogram
        returns = [t.return_pct for t in self.all_optimal_trades]
        ax2.hist(returns, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax2.axvline(np.mean(returns), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(returns):.2f}%')
        ax2.set_xlabel('Return (%)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Distribution of Optimal Trade Returns', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")

        plt.show()

    def get_action_at_step(self, step: int, features: np.ndarray) -> int:
        """
        Predict optimal action at a given step using trained model.

        Args:
            step: Current step
            features: Feature vector

        Returns:
            Predicted action (0-4)
        """
        if self.entry_model is None:
            raise ValueError("Model not trained. Call train_action_predictor() first.")

        features = features.reshape(1, -1)
        action = self.entry_model.predict(features)[0]

        return int(action)
