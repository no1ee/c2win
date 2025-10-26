"""
Enhanced Rolling Window Tracer with Robust Statistical Analysis

Uses multiple ML models for pattern recognition:
- Random Forest
- XGBoost
- Linear Regression (Ridge/Lasso)
- Time Series Analysis
- Ensemble voting

Applies learned patterns aggressively to match Simple RSI performance.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.signal import argrelextrema
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')


@dataclass
class EnhancedTrade:
    """Trade with enhanced statistical features."""
    window_idx: int
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    trade_type: str
    return_pct: float
    size_multiplier: int
    entry_features: np.ndarray
    statistical_confidence: float = 0.0
    model_votes: Dict[str, float] = None


class EnhancedRollingWindowTracer:
    """
    Enhanced rolling window tracer with robust statistical analysis.

    Uses multiple ML models to learn patterns and predict aggressively.
    """

    def __init__(
        self,
        window_size: int = 288,
        step_size: int = 12,
        min_profit_pct: float = 0.3,
        max_holding_period: int = 144,
        commission_rate: float = 0.001
    ):
        self.window_size = window_size
        self.step_size = step_size
        self.min_profit_pct = min_profit_pct
        self.max_holding_period = max_holding_period
        self.commission_rate = commission_rate

        # Enhanced storage
        self.rolling_trades: List[EnhancedTrade] = []
        self.pattern_history: List[Dict] = []

        # Multiple ML models
        self.models = {
            'random_forest': None,
            'xgboost': None,
            'ridge': None,
            'lasso': None
        }

        # Statistical patterns
        self.learned_patterns = {
            'long_entry_rsi_mean': 0,
            'long_entry_rsi_std': 0,
            'short_entry_rsi_mean': 0,
            'short_entry_rsi_std': 0,
            'optimal_hold_time': 0,
            'size_4x_threshold': 0,
            'size_2x_threshold': 0
        }

        # Model voting system
        self.ensemble_weights = {
            'random_forest': 0.3,
            'xgboost': 0.3,
            'ridge': 0.2,
            'lasso': 0.2
        }

        # Time series features
        self.ts_features = {
            'momentum_3': [],
            'momentum_5': [],
            'momentum_10': [],
            'volatility_5': [],
            'volatility_10': []
        }

    def analyze_window(
        self,
        df: pd.DataFrame,
        window_start: int,
        window_end: int
    ) -> List[EnhancedTrade]:
        """Analyze window to find optimal trades."""
        window_df = df.iloc[window_start:window_end].copy()
        prices = window_df['close'].values

        smoothed = pd.Series(prices).rolling(window=5, center=True).mean().bfill().ffill()
        local_min = argrelextrema(smoothed.values, np.less, order=3)[0]
        local_max = argrelextrema(smoothed.values, np.greater, order=3)[0]

        trades = []

        # Find long trades
        for entry_idx in local_min:
            if entry_idx >= len(prices) - 5:
                continue

            entry_price = prices[entry_idx]
            best_exit_idx = None
            best_return = -np.inf

            for exit_idx in range(entry_idx + 1, min(entry_idx + self.max_holding_period, len(prices))):
                exit_price = prices[exit_idx]
                gross_return = (exit_price / entry_price - 1) * 100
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
                entry_features = self._extract_enhanced_features(df, global_entry_idx)

                trade = EnhancedTrade(
                    window_idx=window_start,
                    entry_idx=global_entry_idx,
                    exit_idx=window_start + best_exit_idx,
                    entry_price=entry_price,
                    exit_price=prices[best_exit_idx],
                    trade_type='long',
                    return_pct=best_return,
                    size_multiplier=size_mult,
                    entry_features=entry_features,
                    model_votes={}
                )
                trades.append(trade)

        # Find short trades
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
                entry_features = self._extract_enhanced_features(df, global_entry_idx)

                trade = EnhancedTrade(
                    window_idx=window_start,
                    entry_idx=global_entry_idx,
                    exit_idx=window_start + best_exit_idx,
                    entry_price=entry_price,
                    exit_price=prices[best_exit_idx],
                    trade_type='short',
                    return_pct=best_return,
                    size_multiplier=size_mult,
                    entry_features=entry_features,
                    model_votes={}
                )
                trades.append(trade)

        return trades

    def _extract_enhanced_features(self, df: pd.DataFrame, idx: int) -> np.ndarray:
        """Extract enhanced features including time series components."""
        features = []

        if idx < 10 or idx >= len(df):
            return np.zeros(20)  # Return empty feature vector

        # Basic features
        row = df.iloc[idx]
        features.extend([
            row['close'],
            row.get('rsi', 50),
            row.get('macd', 0),
            row.get('macd_diff', 0),
            row.get('atr', 0),
            row.get('volatility', 0),
            row.get('momentum', 0)
        ])

        # Time series momentum features
        close_prices = df['close'].iloc[max(0, idx-10):idx+1].values
        if len(close_prices) > 3:
            momentum_3 = (close_prices[-1] / close_prices[-3] - 1) if close_prices[-3] != 0 else 0
            momentum_5 = (close_prices[-1] / close_prices[-5] - 1) if len(close_prices) > 5 and close_prices[-5] != 0 else 0
            momentum_10 = (close_prices[-1] / close_prices[0] - 1) if close_prices[0] != 0 else 0
        else:
            momentum_3 = momentum_5 = momentum_10 = 0

        features.extend([momentum_3, momentum_5, momentum_10])

        # Volatility features
        if len(close_prices) > 5:
            returns = np.diff(close_prices) / close_prices[:-1]
            vol_5 = np.std(returns[-5:]) if len(returns) >= 5 else 0
            vol_10 = np.std(returns) if len(returns) > 0 else 0
        else:
            vol_5 = vol_10 = 0

        features.extend([vol_5, vol_10])

        # RSI deviation from typical levels
        rsi = row.get('rsi', 50)
        rsi_dev_oversold = max(0, 30 - rsi)  # How oversold
        rsi_dev_overbought = max(0, rsi - 70)  # How overbought

        features.extend([rsi_dev_oversold, rsi_dev_overbought])

        # Price position in Bollinger Bands
        if 'bb_upper' in df.columns and 'bb_lower' in df.columns:
            bb_upper = row.get('bb_upper', row['close'])
            bb_lower = row.get('bb_lower', row['close'])
            bb_range = bb_upper - bb_lower if bb_upper != bb_lower else 1
            bb_position = (row['close'] - bb_lower) / bb_range if bb_range != 0 else 0.5
        else:
            bb_position = 0.5

        features.append(bb_position)

        # Volume relative to average
        features.append(row.get('volume_ratio', 1.0))

        # MACD trend
        features.append(1 if row.get('macd_diff', 0) > 0 else -1)

        # Recent price action
        if idx > 0:
            prev_close = df.iloc[idx-1]['close']
            price_change = (row['close'] / prev_close - 1) if prev_close != 0 else 0
        else:
            price_change = 0

        features.append(price_change)

        # Pad to consistent length
        while len(features) < 20:
            features.append(0)

        return np.array(features[:20])

    def train_statistical_models(self, df: pd.DataFrame):
        """Train multiple ML models on discovered patterns."""
        if len(self.rolling_trades) < 50:
            print(f"Not enough trades ({len(self.rolling_trades)}) to train models, need at least 50")
            return

        print(f"\nTraining statistical models on {len(self.rolling_trades)} trades...")

        # Prepare dataset
        X = []
        y_action = []  # 0=hold, 1=buy, 2=sell
        y_size = []    # 1, 2, or 4

        for trade in self.rolling_trades:
            X.append(trade.entry_features)
            y_action.append(1 if trade.trade_type == 'long' else 2)
            y_size.append(trade.size_multiplier)

        X = np.array(X)
        y_action = np.array(y_action)
        y_size = np.array(y_size)

        # Remap labels to [0, 1] for binary classification (1->0, 2->1)
        y_action_binary = y_action - 1

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_action_binary, test_size=0.2, random_state=42
        )

        # Train Random Forest
        print("  Training Random Forest...")
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.models['random_forest'].fit(X_train, y_train)
        rf_score = self.models['random_forest'].score(X_test, y_test)
        print(f"    Accuracy: {rf_score:.4f}")

        # Train XGBoost
        print("  Training XGBoost...")
        self.models['xgboost'] = xgb.XGBClassifier(
            max_depth=6,
            n_estimators=100,
            learning_rate=0.1,
            random_state=42
        )
        self.models['xgboost'].fit(X_train, y_train)
        xgb_score = self.models['xgboost'].score(X_test, y_test)
        print(f"    Accuracy: {xgb_score:.4f}")

        # Train Ridge Regression (for continuous prediction)
        print("  Training Ridge Regression...")
        self.models['ridge'] = Ridge(alpha=1.0)
        self.models['ridge'].fit(X_train, y_train)
        ridge_score = self.models['ridge'].score(X_test, y_test)
        print(f"    R² Score: {ridge_score:.4f}")

        # Train Lasso Regression
        print("  Training Lasso Regression...")
        self.models['lasso'] = Lasso(alpha=0.1)
        self.models['lasso'].fit(X_train, y_train)
        lasso_score = self.models['lasso'].score(X_test, y_test)
        print(f"    R² Score: {lasso_score:.4f}")

        # Update ensemble weights based on performance
        total_score = rf_score + xgb_score + abs(ridge_score) + abs(lasso_score)
        self.ensemble_weights['random_forest'] = rf_score / total_score
        self.ensemble_weights['xgboost'] = xgb_score / total_score
        self.ensemble_weights['ridge'] = abs(ridge_score) / total_score
        self.ensemble_weights['lasso'] = abs(lasso_score) / total_score

        print(f"\n  Ensemble weights updated:")
        for model, weight in self.ensemble_weights.items():
            print(f"    {model}: {weight:.4f}")

    def learn_optimal_patterns(self, df: pd.DataFrame):
        """Extract statistical patterns from optimal trades."""
        if len(self.rolling_trades) == 0:
            return

        long_trades = [t for t in self.rolling_trades if t.trade_type == 'long']
        short_trades = [t for t in self.rolling_trades if t.trade_type == 'short']

        # Learn RSI patterns
        if long_trades:
            long_rsis = [df.iloc[t.entry_idx]['rsi'] for t in long_trades
                        if 'rsi' in df.columns and t.entry_idx < len(df)]
            if long_rsis:
                self.learned_patterns['long_entry_rsi_mean'] = np.mean(long_rsis)
                self.learned_patterns['long_entry_rsi_std'] = np.std(long_rsis)

        if short_trades:
            short_rsis = [df.iloc[t.entry_idx]['rsi'] for t in short_trades
                         if 'rsi' in df.columns and t.entry_idx < len(df)]
            if short_rsis:
                self.learned_patterns['short_entry_rsi_mean'] = np.mean(short_rsis)
                self.learned_patterns['short_entry_rsi_std'] = np.std(short_rsis)

        # Learn optimal holding time
        hold_times = [t.exit_idx - t.entry_idx for t in self.rolling_trades]
        self.learned_patterns['optimal_hold_time'] = int(np.median(hold_times))

        # Learn size thresholds
        size_4x_returns = [t.return_pct for t in self.rolling_trades if t.size_multiplier == 4]
        size_2x_returns = [t.return_pct for t in self.rolling_trades if t.size_multiplier == 2]

        if size_4x_returns:
            self.learned_patterns['size_4x_threshold'] = np.percentile(size_4x_returns, 25)
        if size_2x_returns:
            self.learned_patterns['size_2x_threshold'] = np.percentile(size_2x_returns, 25)

        print(f"\nLearned Patterns:")
        print(f"  Long entry RSI: {self.learned_patterns['long_entry_rsi_mean']:.1f} ± {self.learned_patterns['long_entry_rsi_std']:.1f}")
        print(f"  Short entry RSI: {self.learned_patterns['short_entry_rsi_mean']:.1f} ± {self.learned_patterns['short_entry_rsi_std']:.1f}")
        print(f"  Optimal hold time: {self.learned_patterns['optimal_hold_time']} candles")

    def predict_aggressive(
        self,
        df: pd.DataFrame,
        current_idx: int,
        current_position: float = 0
    ) -> Tuple[int, int]:
        """
        Aggressive prediction using learned patterns AND ensemble models.

        Matches Simple RSI aggressiveness but uses ML-learned thresholds.
        """
        if current_idx >= len(df):
            return 0, 1

        features = self._extract_enhanced_features(df, current_idx)
        rsi = df.iloc[current_idx]['rsi'] if 'rsi' in df.columns else 50

        # Get ensemble predictions
        ensemble_action = 0
        ensemble_confidence = 0

        if all(model is not None for model in self.models.values()):
            features_2d = features.reshape(1, -1)

            # Get predictions from all models
            votes = {}

            try:
                rf_pred = self.models['random_forest'].predict(features_2d)[0]
                rf_proba = np.max(self.models['random_forest'].predict_proba(features_2d))
                votes['random_forest'] = (rf_pred, rf_proba)
            except:
                votes['random_forest'] = (0, 0)

            try:
                xgb_pred = self.models['xgboost'].predict(features_2d)[0]
                xgb_proba = np.max(self.models['xgboost'].predict_proba(features_2d))
                votes['xgboost'] = (xgb_pred, xgb_proba)
            except:
                votes['xgboost'] = (0, 0)

            try:
                ridge_pred = self.models['ridge'].predict(features_2d)[0]
                # Clamp to [0, 1] range for binary classification
                ridge_pred_clamped = np.clip(ridge_pred, 0, 1)
                votes['ridge'] = (int(np.round(ridge_pred_clamped)), abs(ridge_pred_clamped - np.round(ridge_pred_clamped)))
            except:
                votes['ridge'] = (0, 0)

            try:
                lasso_pred = self.models['lasso'].predict(features_2d)[0]
                # Clamp to [0, 1] range for binary classification
                lasso_pred_clamped = np.clip(lasso_pred, 0, 1)
                votes['lasso'] = (int(np.round(lasso_pred_clamped)), abs(lasso_pred_clamped - np.round(lasso_pred_clamped)))
            except:
                votes['lasso'] = (0, 0)

            # Weighted ensemble voting
            weighted_vote = 0
            total_weight = 0
            for model_name, (pred, conf) in votes.items():
                weight = self.ensemble_weights.get(model_name, 0.25)
                weighted_vote += pred * weight * conf
                total_weight += weight * conf

            if total_weight > 0:
                ensemble_action = int(np.round(weighted_vote / total_weight))
                ensemble_confidence = total_weight

        # Use learned RSI thresholds (AGGRESSIVE like Simple RSI)
        long_rsi_mean = self.learned_patterns.get('long_entry_rsi_mean', 40)
        short_rsi_mean = self.learned_patterns.get('short_entry_rsi_mean', 60)

        # AGGRESSIVE EXECUTION (matching Simple RSI)
        if current_position == 0:  # No position - look to buy

            # Combine ensemble + learned patterns
            buy_signal = False
            size = 1

            # Very aggressive thresholds matching Simple RSI
            # ensemble_action: 0=buy, 1=sell (binary encoding)
            if rsi < 20 or (rsi < long_rsi_mean - 15 and ensemble_action == 0):
                buy_signal = True
                size = 4  # Buy 4x
            elif rsi < 30 or (rsi < long_rsi_mean - 5 and ensemble_action == 0):
                buy_signal = True
                size = 2  # Buy 2x
            elif rsi < 40 or (rsi < long_rsi_mean + 5 and ensemble_action == 0):
                buy_signal = True
                size = 1  # Buy 1x

            if buy_signal:
                return 1, size

        else:  # Have position - look to sell

            sell_signal = False
            size = 1

            # Very aggressive thresholds matching Simple RSI
            # ensemble_action: 0=buy, 1=sell (binary encoding)
            if rsi > 80 or (rsi > short_rsi_mean + 15 and ensemble_action == 1):
                sell_signal = True
                size = 4  # Sell 4x
            elif rsi > 70 or (rsi > short_rsi_mean + 5 and ensemble_action == 1):
                sell_signal = True
                size = 2  # Sell 2x
            elif rsi > 60 or (rsi > short_rsi_mean - 5 and ensemble_action == 1):
                sell_signal = True
                size = 1  # Sell 1x

            if sell_signal:
                return 2, size

        return 0, 1  # Hold

    def run_enhanced_analysis(
        self,
        df: pd.DataFrame
    ) -> Dict:
        """Run complete enhanced rolling window analysis."""
        print(f"Running enhanced rolling window analysis...")
        print(f"Window size: {self.window_size} candles")
        print(f"Step size: {self.step_size} candles")

        all_trades = []
        window_count = 0

        # Roll through data
        for start_idx in range(0, len(df) - self.window_size, self.step_size):
            end_idx = start_idx + self.window_size
            trades = self.analyze_window(df, start_idx, end_idx)

            if trades:
                all_trades.extend(trades)
                window_count += 1

        self.rolling_trades = all_trades

        print(f"\n✓ Found {len(all_trades)} optimal trades across {window_count} windows")

        # Learn patterns from discovered trades
        self.learn_optimal_patterns(df)

        # Train statistical models
        self.train_statistical_models(df)

        return {
            'total_trades': len(all_trades),
            'total_windows': window_count,
            'avg_return': np.mean([t.return_pct for t in all_trades]) if all_trades else 0
        }


if __name__ == "__main__":
    print("Enhanced Rolling Window Tracer - Demo")
    print("="*80)
    print("Uses Random Forest, XGBoost, Ridge, Lasso, and Time Series Analysis")
    print("="*80)
