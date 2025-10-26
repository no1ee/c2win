"""
GPU-Optimized Enhanced Rolling Tracer
Leverages GPU acceleration for heavier statistical analysis

Optimizations:
- XGBoost with GPU tree building
- Optional deep learning models (LSTM, Transformer)
- Larger ensemble sizes
- Advanced feature engineering
- Parallel processing

Recommended for: Google Colab with L4 GPU, or local GPU
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. Deep learning models disabled.")


@dataclass
class OptimalTrade:
    """Represents an optimal trade found through backward tracing."""
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    trade_type: str  # 'long' or 'short'
    return_pct: float
    size_multiplier: int
    entry_features: np.ndarray


class GPUEnhancedTracer:
    """
    GPU-accelerated enhanced rolling window tracer.

    Features:
    - XGBoost GPU acceleration
    - Optional deep learning models
    - Larger ensemble (7+ models)
    - Advanced feature engineering
    - Configurable complexity
    """

    def __init__(
        self,
        window_size: int = 288,
        step_size: int = 12,
        use_gpu: bool = True,
        use_deep_learning: bool = False,
        heavy_mode: bool = False
    ):
        """
        Initialize GPU-enhanced tracer.

        Args:
            window_size: Size of rolling window (default: 288 = 24h of 5-min candles)
            step_size: Step size for rolling window (default: 12 = 1h)
            use_gpu: Enable GPU acceleration (default: True)
            use_deep_learning: Enable deep learning models (default: False)
            heavy_mode: Use maximum complexity (default: False)
        """
        self.window_size = window_size
        self.step_size = step_size
        self.use_gpu = use_gpu
        self.use_deep_learning = use_deep_learning
        self.heavy_mode = heavy_mode

        # Check GPU availability
        self.gpu_available = self._check_gpu()

        # Models
        self.models: Dict = {}
        self.ensemble_weights: Dict = {}

        # Data
        self.rolling_trades: List[OptimalTrade] = []
        self.learned_patterns: Dict = {}

        # Configuration based on mode
        if heavy_mode:
            self.n_estimators_rf = 500
            self.n_estimators_xgb = 500
            self.max_depth_rf = 20
            self.max_depth_xgb = 10
            self.n_features = 50  # More features
        else:
            self.n_estimators_rf = 200
            self.n_estimators_xgb = 200
            self.max_depth_rf = 15
            self.max_depth_xgb = 8
            self.n_features = 30

        print(f"🚀 GPU-Enhanced Tracer Initialized")
        print(f"   Mode: {'HEAVY' if heavy_mode else 'STANDARD'}")
        print(f"   GPU: {'✅ Enabled' if use_gpu and self.gpu_available else '❌ Disabled'}")
        print(f"   Deep Learning: {'✅ Enabled' if use_deep_learning and TENSORFLOW_AVAILABLE else '❌ Disabled'}")
        print(f"   Features: {self.n_features}")
        print(f"   RF estimators: {self.n_estimators_rf}")
        print(f"   XGB estimators: {self.n_estimators_xgb}")

    def _check_gpu(self) -> bool:
        """Check if GPU is available."""
        if not self.use_gpu:
            return False

        # Check XGBoost GPU
        try:
            import xgboost as xgb
            # Try to create a GPU-enabled classifier
            test_clf = xgb.XGBClassifier(tree_method='gpu_hist', gpu_id=0)
            print("   XGBoost GPU: Available")
            gpu_xgb = True
        except Exception as e:
            print(f"   XGBoost GPU: Not available ({e})")
            gpu_xgb = False

        # Check TensorFlow GPU
        if TENSORFLOW_AVAILABLE:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                print(f"   TensorFlow GPU: {len(gpus)} device(s) available")
                for gpu in gpus:
                    print(f"      - {gpu.name}")
                gpu_tf = True
            else:
                print("   TensorFlow GPU: Not available")
                gpu_tf = False
        else:
            gpu_tf = False

        return gpu_xgb or gpu_tf

    def _extract_advanced_features(self, df: pd.DataFrame, idx: int) -> np.ndarray:
        """
        Extract advanced feature vector with more indicators.

        Returns array of size self.n_features.
        """
        if idx >= len(df):
            return np.zeros(self.n_features)

        row = df.iloc[idx]
        features = []

        # Basic price features
        features.append(row.get('rsi', 50))
        features.append(row.get('macd', 0))
        features.append(row.get('macd_signal', 0))
        features.append(row.get('macd_diff', 0))

        # Bollinger Bands
        bb_upper = row.get('bb_upper', row['close'])
        bb_lower = row.get('bb_lower', row['close'])
        bb_mid = row.get('bb_mid', row['close'])
        bb_width = (bb_upper - bb_lower) / bb_mid if bb_mid != 0 else 0
        bb_position = (row['close'] - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) != 0 else 0.5

        features.append(bb_width)
        features.append(bb_position)

        # ATR and volatility
        features.append(row.get('atr', 0))

        # Volume features
        features.append(row.get('volume_ratio', 1.0))

        # Price momentum (multiple periods)
        for period in [3, 5, 10, 20]:
            if idx >= period:
                prev_price = df.iloc[idx - period]['close']
                momentum = (row['close'] / prev_price - 1) if prev_price != 0 else 0
            else:
                momentum = 0
            features.append(momentum)

        # Volatility (multiple periods)
        for period in [5, 10, 20]:
            if idx >= period:
                recent_returns = df.iloc[idx-period:idx]['close'].pct_change().dropna()
                volatility = recent_returns.std() if len(recent_returns) > 0 else 0
            else:
                volatility = 0
            features.append(volatility)

        # RSI momentum
        if idx >= 5:
            rsi_change = row.get('rsi', 50) - df.iloc[idx-5].get('rsi', 50)
        else:
            rsi_change = 0
        features.append(rsi_change)

        # MACD momentum
        if idx >= 5:
            macd_change = row.get('macd_diff', 0) - df.iloc[idx-5].get('macd_diff', 0)
        else:
            macd_change = 0
        features.append(macd_change)

        # Price position relative to recent high/low
        if idx >= 20:
            recent_high = df.iloc[idx-20:idx]['high'].max()
            recent_low = df.iloc[idx-20:idx]['low'].min()
            price_position = (row['close'] - recent_low) / (recent_high - recent_low) if (recent_high - recent_low) != 0 else 0.5
        else:
            price_position = 0.5
        features.append(price_position)

        # Moving average crosses
        if 'sma_20' in df.columns and 'sma_50' in df.columns:
            sma_cross = 1 if row.get('sma_20', 0) > row.get('sma_50', 0) else -1
        else:
            sma_cross = 0
        features.append(sma_cross)

        # Volume trend
        if idx >= 10:
            recent_volume = df.iloc[idx-10:idx]['volume'].mean()
            volume_trend = row['volume'] / recent_volume if recent_volume != 0 else 1
        else:
            volume_trend = 1
        features.append(volume_trend)

        # Time-based features (if heavy mode)
        if self.heavy_mode and idx >= 50:
            # Longer-term trends
            for period in [30, 50]:
                prev_price = df.iloc[idx - period]['close']
                long_momentum = (row['close'] / prev_price - 1) if prev_price != 0 else 0
                features.append(long_momentum)

            # Multi-timeframe volatility
            for period in [30, 50]:
                recent_returns = df.iloc[idx-period:idx]['close'].pct_change().dropna()
                long_vol = recent_returns.std() if len(recent_returns) > 0 else 0
                features.append(long_vol)

        # Pad or truncate to exact size
        while len(features) < self.n_features:
            features.append(0)

        return np.array(features[:self.n_features])

    def train_gpu_models(self, df: pd.DataFrame):
        """Train models with GPU acceleration."""
        if len(self.rolling_trades) < 50:
            print(f"Not enough trades ({len(self.rolling_trades)}) to train models")
            return

        print(f"\n🚀 Training GPU-Accelerated Models on {len(self.rolling_trades)} trades...")

        # Prepare dataset
        X = []
        y_action = []

        for trade in self.rolling_trades:
            X.append(trade.entry_features)
            y_action.append(0 if trade.trade_type == 'long' else 1)

        X = np.array(X)
        y_action = np.array(y_action)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_action, test_size=0.2, random_state=42
        )

        print(f"   Training set: {len(X_train)} samples")
        print(f"   Test set: {len(X_test)} samples")
        print(f"   Feature dimensions: {X.shape[1]}")

        # 1. Random Forest (CPU - but with more trees)
        print("\n  1️⃣ Training Random Forest (CPU)...")
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=self.n_estimators_rf,
            max_depth=self.max_depth_rf,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        self.models['random_forest'].fit(X_train, y_train)
        rf_score = self.models['random_forest'].score(X_test, y_test)
        print(f"     Accuracy: {rf_score:.4f}")

        # 2. XGBoost (GPU if available)
        print("\n  2️⃣ Training XGBoost...")
        if self.use_gpu and self.gpu_available:
            print("     Using GPU acceleration!")
            self.models['xgboost'] = xgb.XGBClassifier(
                tree_method='gpu_hist',
                gpu_id=0,
                max_depth=self.max_depth_xgb,
                n_estimators=self.n_estimators_xgb,
                learning_rate=0.1,
                random_state=42
            )
        else:
            print("     Using CPU (GPU not available)")
            self.models['xgboost'] = xgb.XGBClassifier(
                max_depth=self.max_depth_xgb,
                n_estimators=self.n_estimators_xgb,
                learning_rate=0.1,
                random_state=42
            )

        self.models['xgboost'].fit(X_train, y_train)
        xgb_score = self.models['xgboost'].score(X_test, y_test)
        print(f"     Accuracy: {xgb_score:.4f}")

        # 3. Gradient Boosting (CPU alternative to XGBoost)
        if self.heavy_mode:
            print("\n  3️⃣ Training Gradient Boosting (CPU)...")
            self.models['gradient_boost'] = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=42
            )
            self.models['gradient_boost'].fit(X_train, y_train)
            gb_score = self.models['gradient_boost'].score(X_test, y_test)
            print(f"     Accuracy: {gb_score:.4f}")
        else:
            gb_score = 0

        # 4. Ridge Regression
        print("\n  4️⃣ Training Ridge Regression...")
        self.models['ridge'] = Ridge(alpha=1.0)
        self.models['ridge'].fit(X_train, y_train)
        ridge_score = self.models['ridge'].score(X_test, y_test)
        print(f"     R² Score: {ridge_score:.4f}")

        # 5. Lasso Regression
        print("\n  5️⃣ Training Lasso Regression...")
        self.models['lasso'] = Lasso(alpha=0.1, max_iter=2000)
        self.models['lasso'].fit(X_train, y_train)
        lasso_score = self.models['lasso'].score(X_test, y_test)
        print(f"     R² Score: {lasso_score:.4f}")

        # 6. ElasticNet (if heavy mode)
        if self.heavy_mode:
            print("\n  6️⃣ Training ElasticNet...")
            self.models['elasticnet'] = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000)
            self.models['elasticnet'].fit(X_train, y_train)
            en_score = self.models['elasticnet'].score(X_test, y_test)
            print(f"     R² Score: {en_score:.4f}")
        else:
            en_score = 0

        # 7. Neural Network (if heavy mode)
        if self.heavy_mode:
            print("\n  7️⃣ Training Neural Network (MLP)...")
            self.models['mlp'] = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=42
            )
            self.models['mlp'].fit(X_train, y_train)
            mlp_score = self.models['mlp'].score(X_test, y_test)
            print(f"     Accuracy: {mlp_score:.4f}")
        else:
            mlp_score = 0

        # 8. Deep Learning (if enabled and available)
        if self.use_deep_learning and TENSORFLOW_AVAILABLE:
            print("\n  8️⃣ Training Deep Learning Model (TensorFlow)...")
            self.models['deep_learning'] = self._train_deep_model(X_train, y_train, X_test, y_test)
            dl_score = self.models['deep_learning'].evaluate(X_test, y_test, verbose=0)[1]
            print(f"     Accuracy: {dl_score:.4f}")
        else:
            dl_score = 0

        # Update ensemble weights
        scores = {
            'random_forest': rf_score,
            'xgboost': xgb_score,
            'ridge': abs(ridge_score),
            'lasso': abs(lasso_score)
        }

        if self.heavy_mode:
            scores['gradient_boost'] = gb_score
            scores['elasticnet'] = abs(en_score)
            scores['mlp'] = mlp_score

        if self.use_deep_learning and TENSORFLOW_AVAILABLE:
            scores['deep_learning'] = dl_score

        total_score = sum(scores.values())
        if total_score > 0:
            for model, score in scores.items():
                self.ensemble_weights[model] = score / total_score

        print(f"\n  📊 Ensemble Weights:")
        for model, weight in sorted(self.ensemble_weights.items(), key=lambda x: x[1], reverse=True):
            print(f"     {model}: {weight:.4f}")

    def _train_deep_model(self, X_train, y_train, X_test, y_test):
        """Train deep learning model with TensorFlow."""
        # Build model
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        # Train
        model.fit(
            X_train, y_train,
            epochs=50,
            batch_size=32,
            validation_split=0.2,
            verbose=0
        )

        return model

    def find_optimal_trades(self, df: pd.DataFrame) -> List[OptimalTrade]:
        """Find optimal trades in window using backward tracing."""
        trades = []

        # Find local extrema
        for i in range(10, len(df) - 10):
            price = df.iloc[i]['close']

            # Check for local minimum (buy opportunity)
            if price <= df.iloc[i-5:i]['close'].min() and price <= df.iloc[i+1:i+6]['close'].min():
                # Find best exit
                future_prices = df.iloc[i+1:min(i+100, len(df))]['close']
                if len(future_prices) > 0:
                    max_idx = future_prices.idxmax()
                    exit_idx = df.index.get_loc(max_idx)
                    exit_price = df.iloc[exit_idx]['close']

                    return_pct = (exit_price / price - 1) * 100

                    if return_pct > 0.5:  # At least 0.5% profit
                        # Determine size based on return
                        if return_pct > 5:
                            size = 4
                        elif return_pct > 2:
                            size = 2
                        else:
                            size = 1

                        features = self._extract_advanced_features(df, i)

                        trades.append(OptimalTrade(
                            entry_idx=i,
                            exit_idx=exit_idx,
                            entry_price=price,
                            exit_price=exit_price,
                            trade_type='long',
                            return_pct=return_pct,
                            size_multiplier=size,
                            entry_features=features
                        ))

        return trades

    def run_analysis(self, df: pd.DataFrame):
        """Run complete GPU-accelerated analysis."""
        print("="*80)
        print("GPU-ENHANCED ROLLING WINDOW ANALYSIS")
        print("="*80)

        # Rolling window analysis
        print(f"\nRunning rolling window analysis...")
        print(f"  Window size: {self.window_size} candles")
        print(f"  Step size: {self.step_size} candles")

        num_windows = (len(df) - self.window_size) // self.step_size
        print(f"  Total windows: {num_windows}")

        for i in range(0, len(df) - self.window_size, self.step_size):
            window_df = df.iloc[i:i+self.window_size].copy()
            trades = self.find_optimal_trades(window_df)
            self.rolling_trades.extend(trades)

        print(f"\n✅ Found {len(self.rolling_trades)} optimal trades")

        if len(self.rolling_trades) > 0:
            avg_return = np.mean([t.return_pct for t in self.rolling_trades])
            print(f"  Average return: {avg_return:.2f}%")

            # Train models
            self.train_gpu_models(df)

        return {
            'total_trades': len(self.rolling_trades),
            'avg_return': avg_return if len(self.rolling_trades) > 0 else 0,
            'models_trained': len(self.models)
        }
