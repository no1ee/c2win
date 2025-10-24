"""
Generate synthetic ETH-USD price data for testing when internet is not available.
Creates realistic-looking cryptocurrency price movements with trends and volatility.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_crypto_price_data(
    n_candles: int = 2000,  # ~20 days of 15-min candles
    initial_price: float = 2000.0,
    trend: float = 0.00001,  # Per-candle trend
    volatility: float = 0.005,  # Per-candle volatility (0.5%)
    seed: int = 42,
    interval: str = '15min'
) -> pd.DataFrame:
    """
    Generate synthetic cryptocurrency price data with realistic patterns.

    Args:
        n_candles: Number of candles to generate
        initial_price: Starting price
        trend: Per-candle trend (drift)
        volatility: Per-candle volatility
        seed: Random seed for reproducibility
        interval: Candle interval ('15min', '1h', '1d')

    Returns:
        DataFrame with OHLCV data
    """
    np.random.seed(seed)

    # Generate timestamps for 15-minute candles
    end_date = datetime.now()
    start_date = end_date - timedelta(minutes=n_candles * 15)
    timestamps = pd.date_range(start=start_date, end=end_date, freq='15min')[:n_candles]

    # Generate price path using geometric Brownian motion
    returns = np.random.normal(trend, volatility, n_candles)

    # Add some regime changes (bull/bear markets) - less frequent in 15-min data
    regime_changes = np.random.choice([0, 1, -1], size=n_candles, p=[0.95, 0.025, 0.025])
    returns = returns + regime_changes * 0.005

    # Calculate close prices
    price_multipliers = np.exp(np.cumsum(returns))
    close_prices = initial_price * price_multipliers

    # Generate OHLCV data
    data = []
    for i, (timestamp, close) in enumerate(zip(timestamps, close_prices)):
        # Generate realistic intraday range
        daily_vol = abs(np.random.normal(0, volatility * close * 0.5))

        # High and Low
        high = close + np.random.uniform(0, daily_vol)
        low = close - np.random.uniform(0, daily_vol)

        # Open (close from yesterday with some gap)
        if i == 0:
            open_price = close * (1 + np.random.normal(0, 0.005))
        else:
            gap = np.random.normal(0, 0.01)
            open_price = close_prices[i-1] * (1 + gap)

        # Ensure OHLC relationships are valid
        high = max(high, open_price, close)
        low = min(low, open_price, close)

        # Volume (higher volume on big moves)
        price_change = abs(close / open_price - 1) if open_price != 0 else 0
        base_volume = np.random.uniform(1e6, 5e6)
        volume = base_volume * (1 + price_change * 10)

        data.append({
            'timestamp': timestamp,
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        })

    df = pd.DataFrame(data)
    df.set_index('timestamp', inplace=True)

    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators to the dataframe."""
    df = df.copy()

    # Simple Moving Averages
    df['sma_7'] = df['close'].rolling(window=7).mean()
    df['sma_25'] = df['close'].rolling(window=25).mean()
    df['sma_99'] = df['close'].rolling(window=99).mean()

    # Exponential Moving Averages
    df['ema_12'] = df['close'].ewm(span=12, adjust=False).mean()
    df['ema_26'] = df['close'].ewm(span=26, adjust=False).mean()

    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_diff'] = df['macd'] - df['macd_signal']

    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    df['bb_middle'] = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
    df['bb_lower'] = df['bb_middle'] - (bb_std * 2)

    # ATR
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df['atr'] = true_range.rolling(14).mean()

    # Volume indicators
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_sma']

    # Price momentum
    df['momentum'] = df['close'].pct_change(periods=10)

    # Volatility
    df['volatility'] = df['close'].pct_change().rolling(window=20).std()

    return df


if __name__ == "__main__":
    # Generate sample data (15-minute candles)
    print("Generating synthetic ETH-USD 15-minute candle data...")
    n_candles = 2880  # 30 days * 96 candles per day
    df = generate_crypto_price_data(n_candles=n_candles, initial_price=2000.0)
    df = add_technical_indicators(df)

    # Save to CSV
    df.to_csv('data/eth_usd_synthetic_15min.csv')
    print(f"Generated {len(df)} 15-minute candles (~{len(df)/96:.1f} days)")
    print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"Final price: ${df['close'].iloc[-1]:.2f}")
    print(f"Time range: {df.index[0]} to {df.index[-1]}")
    print("Data saved to data/eth_usd_synthetic_15min.csv")
