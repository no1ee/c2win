"""
Real market data loader for ETH/USD trading pair.
Downloads and manages historical cryptocurrency data.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import ccxt
from typing import Optional, Tuple
import pickle


class ETHDataLoader:
    """Download and manage real Ethereum-USD historical data."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.cache_file = os.path.join(data_dir, "eth_usd_cache.pkl")

    def download_from_yahoo(
        self,
        start_date: str = "2020-01-01",
        end_date: Optional[str] = None,
        interval: str = "1h"
    ) -> pd.DataFrame:
        """
        Download ETH-USD data from Yahoo Finance.

        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format (None = today)
            interval: Data interval ('1m', '5m', '15m', '1h', '1d', etc.)

        Returns:
            DataFrame with OHLCV data
        """
        print(f"Downloading ETH-USD data from Yahoo Finance...")
        print(f"Period: {start_date} to {end_date or 'today'}, Interval: {interval}")

        ticker = yf.Ticker("ETH-USD")

        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        df = ticker.history(
            start=start_date,
            end=end_date,
            interval=interval
        )

        if df.empty:
            raise ValueError("No data downloaded. Check date range and interval.")

        # Standardize column names
        df.columns = [col.lower() for col in df.columns]

        # Ensure we have required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Missing required columns. Got: {df.columns.tolist()}")

        print(f"Downloaded {len(df)} records from {df.index[0]} to {df.index[-1]}")

        return df

    def download_from_binance(
        self,
        timeframe: str = "1h",
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Download recent ETH-USD data from Binance.

        Args:
            timeframe: Candlestick timeframe ('1m', '5m', '1h', '1d', etc.)
            limit: Number of most recent candles to fetch (max 1000)

        Returns:
            DataFrame with OHLCV data
        """
        print(f"Downloading ETH-USDT data from Binance...")
        print(f"Timeframe: {timeframe}, Limit: {limit} candles")

        exchange = ccxt.binance()

        # Fetch OHLCV data
        ohlcv = exchange.fetch_ohlcv(
            symbol='ETH/USDT',
            timeframe=timeframe,
            limit=limit
        )

        # Convert to DataFrame
        df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )

        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)

        print(f"Downloaded {len(df)} records from {df.index[0]} to {df.index[-1]}")

        return df

    def download_and_cache(
        self,
        source: str = "yahoo",
        force_refresh: bool = False,
        **kwargs
    ) -> pd.DataFrame:
        """
        Download data and cache it locally.

        Args:
            source: Data source ('yahoo' or 'binance')
            force_refresh: Force re-download even if cache exists
            **kwargs: Arguments passed to download function

        Returns:
            DataFrame with OHLCV data
        """
        # Check cache
        if not force_refresh and os.path.exists(self.cache_file):
            print("Loading data from cache...")
            with open(self.cache_file, 'rb') as f:
                cache = pickle.load(f)

            # Check if cache is recent (less than 1 day old)
            cache_age = datetime.now() - cache['timestamp']
            if cache_age < timedelta(days=1):
                print(f"Using cached data (age: {cache_age})")
                return cache['data']
            else:
                print(f"Cache expired (age: {cache_age}), refreshing...")

        # Download fresh data
        if source.lower() == "yahoo":
            df = self.download_from_yahoo(**kwargs)
        elif source.lower() == "binance":
            df = self.download_from_binance(**kwargs)
        else:
            raise ValueError(f"Unknown source: {source}. Use 'yahoo' or 'binance'")

        # Save to cache
        cache = {
            'timestamp': datetime.now(),
            'data': df,
            'source': source
        }
        with open(self.cache_file, 'wb') as f:
            pickle.dump(cache, f)

        print(f"Data cached to {self.cache_file}")

        # Also save as CSV for inspection
        csv_file = os.path.join(self.data_dir, f"eth_usd_{source}.csv")
        df.to_csv(csv_file)
        print(f"Data saved to {csv_file}")

        return df

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to the dataframe.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with additional indicator columns
        """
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

        # ATR (Average True Range)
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

    def prepare_training_data(
        self,
        df: pd.DataFrame,
        train_split: float = 0.8,
        add_indicators: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepare data for training and testing.

        Args:
            df: Raw OHLCV DataFrame
            train_split: Fraction of data to use for training
            add_indicators: Whether to add technical indicators

        Returns:
            Tuple of (train_df, test_df)
        """
        if add_indicators:
            df = self.add_technical_indicators(df)

        # Remove NaN values created by indicators
        df = df.dropna()

        # Split into train and test
        split_idx = int(len(df) * train_split)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        print(f"\nData split:")
        print(f"Training: {len(train_df)} records ({train_df.index[0]} to {train_df.index[-1]})")
        print(f"Testing: {len(test_df)} records ({test_df.index[0]} to {test_df.index[-1]})")

        return train_df, test_df

    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """Get summary statistics of the data."""
        return {
            'total_records': len(df),
            'date_range': (df.index[0], df.index[-1]),
            'price_range': (df['close'].min(), df['close'].max()),
            'avg_volume': df['volume'].mean(),
            'total_return': ((df['close'].iloc[-1] / df['close'].iloc[0]) - 1) * 100,
            'volatility': df['close'].pct_change().std() * 100,
        }


if __name__ == "__main__":
    # Example usage
    loader = ETHDataLoader()

    # Download 2 years of hourly data from Yahoo Finance
    df = loader.download_and_cache(
        source="yahoo",
        start_date="2023-01-01",
        interval="1h",
        force_refresh=False
    )

    # Prepare for training
    train_df, test_df = loader.prepare_training_data(df)

    # Print summary
    print("\n" + "="*50)
    print("DATA SUMMARY")
    print("="*50)
    summary = loader.get_data_summary(df)
    for key, value in summary.items():
        print(f"{key}: {value}")
