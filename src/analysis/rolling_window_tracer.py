"""
Rolling Window Plotter/Tracer: Continuously identify optimal trades and evolve predictions.

This system:
1. Uses a rolling historical window to find profitable trades in retrospect
2. Analyzes patterns and correlations in each window
3. Updates statistical weights continuously
4. Predicts future trades based on evolving patterns
5. Same x/2x/4x buy/sell conditions at candle closes
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
from scipy.signal import argrelextrema
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


@dataclass
class RollingTrade:
    """Represents a trade found in a rolling window."""
    window_idx: int
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    trade_type: str  # 'long' or 'short'
    return_pct: float
    size_multiplier: int  # 1, 2, or 4
    entry_features: np.ndarray
    confidence: float = 0.0


class RollingWindowTracer:
    """
    Rolling window backward tracer with evolving predictions.

    Continuously analyzes historical windows to find optimal trades
    and updates prediction weights based on what patterns worked.
    """

    def __init__(
        self,
        window_size: int = 288,  # 24 hours for 5-min candles
        step_size: int = 12,  # Slide by 1 hour
        min_profit_pct: float = 0.3,
        max_holding_period: int = 144,
        commission_rate: float = 0.001
    ):
        """
        Initialize rolling window tracer.

        Args:
            window_size: Size of rolling window in candles
            step_size: How many candles to slide the window
            min_profit_pct: Minimum profit percentage
            max_holding_period: Maximum holding period
            commission_rate: Trading commission
        """
        self.window_size = window_size
        self.step_size = step_size
        self.min_profit_pct = min_profit_pct
        self.max_holding_period = max_holding_period
        self.commission_rate = commission_rate

        # Storage for rolling analysis
        self.rolling_trades: List[RollingTrade] = []
        self.pattern_weights: Dict = {}
        self.correlation_history: List[Dict] = []

        # Evolving models
        self.feature_importance: Dict[str, float] = {}
        self.pattern_success_rate: Dict[str, List[float]] = {
            'buy_oversold': [],
            'buy_bounce': [],
            'sell_overbought': [],
            'sell_breakdown': []
        }

        # Prediction tracking
        self.predictions: List[Dict] = []
        self.prediction_accuracy: List[float] = []

    def analyze_window(
        self,
        df: pd.DataFrame,
        window_start: int,
        window_end: int
    ) -> List[RollingTrade]:
        """
        Analyze a single window to find optimal trades.

        Args:
            df: Full dataframe
            window_start: Start index of window
            window_end: End index of window

        Returns:
            List of optimal trades found in this window
        """
        window_df = df.iloc[window_start:window_end].copy()
        prices = window_df['close'].values

        # Find local extrema in this window
        smoothed = pd.Series(prices).rolling(window=5, center=True).mean().bfill().ffill()
        local_min = argrelextrema(smoothed.values, np.less, order=3)[0]
        local_max = argrelextrema(smoothed.values, np.greater, order=3)[0]

        trades = []

        # Find optimal long trades in this window
        for entry_idx in local_min:
            if entry_idx >= len(prices) - 5:
                continue

            entry_price = prices[entry_idx]
            best_exit_idx = None
            best_return = -np.inf

            # Look forward for best exit
            for exit_idx in range(entry_idx + 1, min(entry_idx + self.max_holding_period, len(prices))):
                exit_price = prices[exit_idx]
                gross_return = (exit_price / entry_price - 1) * 100
                net_return = gross_return - (self.commission_rate * 2 * 100)

                if net_return > best_return:
                    best_return = net_return
                    best_exit_idx = exit_idx

            if best_exit_idx and best_return >= self.min_profit_pct:
                # Determine optimal size based on return potential
                if best_return > 3.0:
                    size_mult = 4
                elif best_return > 1.5:
                    size_mult = 2
                else:
                    size_mult = 1

                # Get features at entry point
                global_entry_idx = window_start + entry_idx
                entry_features = self._extract_features(df, global_entry_idx)

                trade = RollingTrade(
                    window_idx=window_start,
                    entry_idx=global_entry_idx,
                    exit_idx=window_start + best_exit_idx,
                    entry_price=entry_price,
                    exit_price=prices[best_exit_idx],
                    trade_type='long',
                    return_pct=best_return,
                    size_multiplier=size_mult,
                    entry_features=entry_features
                )
                trades.append(trade)

        # Find optimal short trades
        for entry_idx in local_max:
            if entry_idx >= len(prices) - 5:
                continue

            entry_price = prices[entry_idx]
            best_exit_idx = None
            best_return = -np.inf

            for exit_idx in range(entry_idx + 1, min(entry_idx + self.max_holding_period, len(prices))):
                exit_price = prices[exit_idx]
                gross_return = (entry_price / exit_price - 1) * 100
                net_return = gross_return - (self.commission_rate * 2 * 100)

                if net_return > best_return:
                    best_return = net_return
                    best_exit_idx = exit_idx

            if best_exit_idx and best_return >= self.min_profit_pct:
                if best_return > 3.0:
                    size_mult = 4
                elif best_return > 1.5:
                    size_mult = 2
                else:
                    size_mult = 1

                global_entry_idx = window_start + entry_idx
                entry_features = self._extract_features(df, global_entry_idx)

                trade = RollingTrade(
                    window_idx=window_start,
                    entry_idx=global_entry_idx,
                    exit_idx=window_start + best_exit_idx,
                    entry_price=entry_price,
                    exit_price=prices[best_exit_idx],
                    trade_type='short',
                    return_pct=best_return,
                    size_multiplier=size_mult,
                    entry_features=entry_features
                )
                trades.append(trade)

        return trades

    def _extract_features(self, df: pd.DataFrame, idx: int) -> np.ndarray:
        """Extract features at a specific index."""
        features = []

        if idx < 0 or idx >= len(df):
            return np.array(features)

        row = df.iloc[idx]

        # Price features
        features.extend([
            row['close'],
            row['high'] / row['close'] if row['close'] != 0 else 1,
            row['low'] / row['close'] if row['close'] != 0 else 1,
            row['volume']
        ])

        # Technical indicators
        for col in ['rsi', 'macd', 'macd_diff', 'bb_upper', 'bb_lower', 'atr', 'momentum', 'volatility']:
            if col in df.columns:
                features.append(row[col] if not pd.isna(row[col]) else 0)

        return np.array(features)

    def analyze_patterns(self, trades: List[RollingTrade], df: pd.DataFrame) -> Dict:
        """
        Analyze patterns and correlations in successful trades.

        Args:
            trades: List of trades from current window
            df: Full dataframe

        Returns:
            Dictionary of pattern statistics
        """
        if not trades:
            return {}

        patterns = {
            'avg_return': np.mean([t.return_pct for t in trades]),
            'total_trades': len(trades),
            'long_trades': len([t for t in trades if t.trade_type == 'long']),
            'short_trades': len([t for t in trades if t.trade_type == 'short']),
        }

        # Analyze entry conditions
        long_trades = [t for t in trades if t.trade_type == 'long']
        short_trades = [t for t in trades if t.trade_type == 'short']

        if long_trades:
            long_rsi = [df.iloc[t.entry_idx]['rsi'] for t in long_trades if 'rsi' in df.columns and t.entry_idx < len(df)]
            if long_rsi:
                patterns['long_entry_rsi'] = np.mean(long_rsi)
                patterns['long_entry_rsi_std'] = np.std(long_rsi)

        if short_trades:
            short_rsi = [df.iloc[t.entry_idx]['rsi'] for t in short_trades if 'rsi' in df.columns and t.entry_idx < len(df)]
            if short_rsi:
                patterns['short_entry_rsi'] = np.mean(short_rsi)
                patterns['short_entry_rsi_std'] = np.std(short_rsi)

        # Size multiplier analysis
        for mult in [1, 2, 4]:
            mult_trades = [t for t in trades if t.size_multiplier == mult]
            if mult_trades:
                patterns[f'size_{mult}x_count'] = len(mult_trades)
                patterns[f'size_{mult}x_avg_return'] = np.mean([t.return_pct for t in mult_trades])

        return patterns

    def update_weights(self, patterns: Dict):
        """
        Update prediction weights based on observed patterns.

        Args:
            patterns: Pattern statistics from current window
        """
        # Update feature importance based on what worked
        if 'long_entry_rsi' in patterns:
            rsi_weight = 1.0 / (1.0 + abs(patterns['long_entry_rsi'] - 40))  # Prefer RSI ~40 for longs
            self.feature_importance['rsi_long'] = rsi_weight

        if 'short_entry_rsi' in patterns:
            rsi_weight = 1.0 / (1.0 + abs(patterns['short_entry_rsi'] - 60))  # Prefer RSI ~60 for shorts
            self.feature_importance['rsi_short'] = rsi_weight

        # Track pattern success rates
        if patterns.get('total_trades', 0) > 0:
            success_rate = patterns.get('avg_return', 0) / 5.0  # Normalize to 0-1 range

            if patterns.get('long_trades', 0) > 0:
                self.pattern_success_rate['buy_oversold'].append(success_rate)

            if patterns.get('short_trades', 0) > 0:
                self.pattern_success_rate['sell_overbought'].append(success_rate)

    def predict_next_action(
        self,
        df: pd.DataFrame,
        current_idx: int,
        current_position: float = 0
    ) -> Tuple[int, int]:
        """
        Predict next action based on evolved weights.

        Args:
            df: Full dataframe
            current_idx: Current candle index
            current_position: Current position size

        Returns:
            Tuple of (action, size_multiplier)
            action: 0=hold, 1=buy, 2=sell
            size_multiplier: 1, 2, or 4
        """
        if current_idx >= len(df):
            return 0, 1

        # Extract current features
        current_features = self._extract_features(df, current_idx)

        if len(current_features) == 0:
            return 0, 1

        # Get current RSI
        rsi = df.iloc[current_idx]['rsi'] if 'rsi' in df.columns else 50

        # Calculate confidence scores based on evolved patterns
        buy_confidence = 0.0
        sell_confidence = 0.0

        # RSI-based signals with evolved weights
        if 'rsi_long' in self.feature_importance:
            weight = self.feature_importance['rsi_long']
            if rsi < 40:
                buy_confidence += weight * (40 - rsi) / 40

        if 'rsi_short' in self.feature_importance:
            weight = self.feature_importance['rsi_short']
            if rsi > 60:
                sell_confidence += weight * (rsi - 60) / 40

        # Pattern success rate influence
        if self.pattern_success_rate['buy_oversold']:
            recent_success = np.mean(self.pattern_success_rate['buy_oversold'][-5:])
            buy_confidence *= (1 + recent_success)

        if self.pattern_success_rate['sell_overbought']:
            recent_success = np.mean(self.pattern_success_rate['sell_overbought'][-5:])
            sell_confidence *= (1 + recent_success)

        # Determine action (LOWERED THRESHOLDS FOR MORE AGGRESSIVE TRADING)
        if current_position == 0:  # No position
            if buy_confidence > 0.05:  # Much lower threshold
                # Determine size based on confidence
                if buy_confidence > 0.3:
                    return 1, 4  # Buy 4x
                elif buy_confidence > 0.15:
                    return 1, 2  # Buy 2x
                else:
                    return 1, 1  # Buy 1x
        else:  # Have position
            if sell_confidence > 0.05:  # Much lower threshold
                # Determine sell size based on confidence
                if sell_confidence > 0.3:
                    return 2, 4  # Sell 4x
                elif sell_confidence > 0.15:
                    return 2, 2  # Sell 2x
                else:
                    return 2, 1  # Sell 1x

        return 0, 1  # Hold

    def run_rolling_analysis(
        self,
        df: pd.DataFrame,
        plot: bool = False
    ) -> Dict:
        """
        Run complete rolling window analysis.

        Args:
            df: Full dataframe with price and indicators
            plot: Whether to create visualizations

        Returns:
            Summary statistics
        """
        print(f"Running rolling window analysis...")
        print(f"Window size: {self.window_size} candles")
        print(f"Step size: {self.step_size} candles")
        print(f"Total windows: {(len(df) - self.window_size) // self.step_size}")

        all_trades = []
        window_count = 0

        # Roll through data
        for start_idx in range(0, len(df) - self.window_size, self.step_size):
            end_idx = start_idx + self.window_size

            # Analyze this window
            trades = self.analyze_window(df, start_idx, end_idx)

            if trades:
                all_trades.extend(trades)

                # Analyze patterns in this window
                patterns = self.analyze_patterns(trades, df)
                self.correlation_history.append(patterns)

                # Update evolving weights
                self.update_weights(patterns)

                window_count += 1

        self.rolling_trades = all_trades

        # Summary statistics
        summary = {
            'total_windows': window_count,
            'total_trades': len(all_trades),
            'avg_trades_per_window': len(all_trades) / window_count if window_count > 0 else 0,
            'avg_return': np.mean([t.return_pct for t in all_trades]) if all_trades else 0,
            'best_return': max([t.return_pct for t in all_trades]) if all_trades else 0,
            'long_trades': len([t for t in all_trades if t.trade_type == 'long']),
            'short_trades': len([t for t in all_trades if t.trade_type == 'short']),
        }

        # Size distribution
        for mult in [1, 2, 4]:
            count = len([t for t in all_trades if t.size_multiplier == mult])
            summary[f'size_{mult}x_count'] = count
            if count > 0:
                avg_ret = np.mean([t.return_pct for t in all_trades if t.size_multiplier == mult])
                summary[f'size_{mult}x_avg_return'] = avg_ret

        print(f"\n✓ Rolling analysis complete!")
        print(f"  Total trades found: {summary['total_trades']}")
        print(f"  Average return: {summary['avg_return']:.2f}%")
        print(f"  Trades per window: {summary['avg_trades_per_window']:.1f}")

        return summary

    def plot_rolling_trades(
        self,
        df: pd.DataFrame,
        start_idx: int = 0,
        n_candles: int = 500,
        save_path: Optional[str] = None
    ):
        """
        Plot rolling window with identified trades.

        Args:
            df: Full dataframe
            start_idx: Start index for plotting
            n_candles: Number of candles to plot
            save_path: Optional path to save figure
        """
        end_idx = min(start_idx + n_candles, len(df))
        plot_df = df.iloc[start_idx:end_idx]

        # Filter trades in this range
        trades_in_range = [t for t in self.rolling_trades
                          if start_idx <= t.entry_idx < end_idx]

        fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

        # Plot 1: Price with trades
        ax1 = axes[0]
        ax1.plot(plot_df.index, plot_df['close'], 'b-', linewidth=1, alpha=0.7, label='Close Price')

        for trade in trades_in_range:
            color = 'green' if trade.trade_type == 'long' else 'red'
            marker = '^' if trade.trade_type == 'long' else 'v'
            size = 100 * trade.size_multiplier

            # Entry
            ax1.scatter(df.iloc[trade.entry_idx].name, trade.entry_price,
                       color=color, marker=marker, s=size, zorder=5, alpha=0.7)

            # Exit
            ax1.scatter(df.iloc[trade.exit_idx].name, trade.exit_price,
                       color=color, marker='x', s=size, zorder=5, alpha=0.7)

            # Connection
            ax1.plot([df.iloc[trade.entry_idx].name, df.iloc[trade.exit_idx].name],
                    [trade.entry_price, trade.exit_price],
                    color=color, alpha=0.3, linestyle='--', linewidth=1)

        ax1.set_ylabel('Price (USD)', fontsize=12)
        ax1.set_title('Rolling Window Optimal Trades (Size: ▲/▼ = 1x/2x/4x)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Plot 2: RSI with entry points
        ax2 = axes[1]
        if 'rsi' in plot_df.columns:
            ax2.plot(plot_df.index, plot_df['rsi'], 'purple', linewidth=1)
            ax2.axhline(y=30, color='g', linestyle='--', alpha=0.5)
            ax2.axhline(y=70, color='r', linestyle='--', alpha=0.5)

            for trade in trades_in_range:
                color = 'green' if trade.trade_type == 'long' else 'red'
                rsi_val = df.iloc[trade.entry_idx]['rsi']
                ax2.scatter(df.iloc[trade.entry_idx].name, rsi_val,
                           color=color, s=50, zorder=5, alpha=0.7)

        ax2.set_ylabel('RSI', fontsize=12)
        ax2.set_title('RSI with Trade Entry Points', fontsize=12)
        ax2.grid(True, alpha=0.3)

        # Plot 3: Pattern evolution
        ax3 = axes[2]
        if self.correlation_history:
            windows = range(len(self.correlation_history))
            avg_returns = [h.get('avg_return', 0) for h in self.correlation_history]

            ax3.plot(windows, avg_returns, 'b-', linewidth=2, label='Avg Return per Window')
            ax3.axhline(y=np.mean(avg_returns), color='r', linestyle='--',
                       label=f'Mean: {np.mean(avg_returns):.2f}%')

            ax3.set_xlabel('Window Number', fontsize=12)
            ax3.set_ylabel('Avg Return (%)', fontsize=12)
            ax3.set_title('Pattern Evolution Across Windows', fontsize=12)
            ax3.grid(True, alpha=0.3)
            ax3.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        plt.show()


if __name__ == "__main__":
    # Example usage
    print("Rolling Window Plotter/Tracer - Example")
    print("="*80)

    # This would normally load real data
    # For demo, create sample
    n = 1000
    dates = pd.date_range(start='2025-01-01', periods=n, freq='5min')
    prices = 2000 + np.cumsum(np.random.randn(n) * 10)

    df = pd.DataFrame({
        'close': prices,
        'high': prices * 1.01,
        'low': prices * 0.99,
        'volume': np.random.uniform(1000, 5000, n)
    }, index=dates)

    # Add RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    df = df.dropna()

    # Run rolling analysis
    tracer = RollingWindowTracer(window_size=200, step_size=50)
    summary = tracer.run_rolling_analysis(df)

    print("\nSummary:", summary)
