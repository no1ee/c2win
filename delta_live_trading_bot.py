"""
Live Trading Bot: Delta Exchange + Enhanced Rolling Window Strategy

Integrates the Enhanced Rolling Window strategy with Delta Exchange API
to trade EVAAUSD automatically based on ML predictions.

REQUIREMENTS:
1. IP address whitelisted on Delta Exchange
2. API key with trading permissions
3. Sufficient balance in account
4. Historical data for training

WARNING: This bot places REAL orders with REAL money!
"""

import sys
sys.path.insert(0, '/home/user/c2win')

from src.exchange.delta_client import DeltaExchangeClient
from src.analysis.enhanced_rolling_tracer import EnhancedRollingTracer
from src.environment.data_loader import DataLoader
import time
import pandas as pd
from datetime import datetime
import os


class DeltaLiveTradingBot:
    """
    Live trading bot that combines:
    - Enhanced Rolling Window ML strategy
    - Delta Exchange API execution
    - Internal position tracking
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        symbol: str = "EVAAUSD",
        position_size: float = 100,
        training_window_hours: int = 24,
        update_interval_minutes: int = 5,
        max_position_size: float = 1000
    ):
        """
        Initialize live trading bot.

        Args:
            api_key: Delta Exchange API key
            api_secret: Delta Exchange API secret
            symbol: Trading symbol (default: EVAAUSD)
            position_size: Base position size per trade
            training_window_hours: Hours of data for rolling window
            update_interval_minutes: How often to check for new signals
            max_position_size: Maximum total position size
        """
        print("=" * 80)
        print("DELTA LIVE TRADING BOT - INITIALIZING")
        print("=" * 80)

        # Initialize Delta Exchange client
        print("\n1. Connecting to Delta Exchange...")
        self.client = DeltaExchangeClient(
            api_key=api_key,
            api_secret=api_secret,
            base_url="https://api.india.delta.exchange",
            use_milliseconds=True
        )
        print("   ✓ Connected")

        # Initialize strategy
        print("\n2. Initializing Enhanced Rolling Window strategy...")
        window_size = training_window_hours * 12  # 5-min candles in training window
        self.tracer = EnhancedRollingTracer(
            window_size=window_size,
            step_size=12  # Update every hour
        )
        print(f"   ✓ Strategy initialized (window: {training_window_hours}h)")

        # Settings
        self.symbol = symbol
        self.position_size = position_size
        self.update_interval = update_interval_minutes * 60  # Convert to seconds
        self.max_position_size = max_position_size

        # State
        self.running = False
        self.data = None
        self.last_signal = None
        self.trade_count = 0

        print(f"\n3. Bot configuration:")
        print(f"   Symbol: {self.symbol}")
        print(f"   Base position size: {self.position_size}")
        print(f"   Update interval: {update_interval_minutes} minutes")
        print(f"   Max position size: {self.max_position_size}")
        print("\n" + "=" * 80)

    def load_historical_data(self, days: int = 7):
        """
        Load historical data for training.

        Args:
            days: Number of days of historical data
        """
        print(f"\nLoading {days} days of historical data...")

        # Use DataLoader to get real ETH-USD data (as proxy for training)
        # In production, you'd fetch EVAAUSD data from Delta Exchange
        data_loader = DataLoader(interval='5m')

        # Try to load cached data first
        try:
            data_loader.load_from_cache()
            df = data_loader.df
            print(f"✓ Loaded {len(df)} candles from cache")
        except:
            print("  Fetching new data...")
            data_loader.download_and_cache(source='yahoo', force_refresh=True)
            df = data_loader.df
            print(f"✓ Downloaded {len(df)} candles")

        # Keep only recent data
        df = df.tail(days * 288)  # 288 5-min candles per day
        self.data = df

        return df

    def train_strategy(self):
        """Train the Enhanced Rolling Window strategy on historical data."""
        print("\nTraining strategy on historical data...")

        if self.data is None or len(self.data) < self.tracer.window_size:
            raise ValueError(f"Need at least {self.tracer.window_size} candles for training")

        # Run enhanced analysis
        summary = self.tracer.run_enhanced_analysis(self.data)

        print(f"\n✓ Strategy trained successfully!")
        print(f"  Optimal trades found: {len(self.tracer.rolling_trades)}")
        print(f"  Models trained: {len(self.tracer.models)}")
        print(f"  Learned patterns: {len(self.tracer.learned_patterns)}")

        return summary

    def get_current_market_data(self):
        """
        Get current market data from Delta Exchange.

        In production, this would fetch real-time EVAAUSD data.
        For now, we'll simulate by using the latest historical data.
        """
        # TODO: Replace with real Delta Exchange ticker/candle data
        # ticker = self.client.get_ticker(self.symbol)
        # return ticker

        # For now, use latest historical data
        if self.data is not None and len(self.data) > 0:
            return self.data.iloc[-1]
        return None

    def get_signal(self):
        """
        Get trading signal from Enhanced Rolling Window strategy.

        Returns:
            Tuple of (action, size_multiplier)
            - action: 0=hold, 1=buy, 2=sell
            - size_multiplier: 1, 2, or 4
        """
        if self.data is None or len(self.data) < self.tracer.window_size:
            return 0, 1

        # Get current position
        position = self.client.get_position(self.symbol)
        current_position = 0 if position is None else position.size

        # Get signal from strategy
        current_idx = len(self.data) - 1
        action, size_multiplier = self.tracer.predict_aggressive(
            self.data,
            current_idx,
            current_position
        )

        return action, size_multiplier

    def execute_signal(self, action: int, size_multiplier: int):
        """
        Execute trading signal on Delta Exchange.

        Args:
            action: 0=hold, 1=buy, 2=sell
            size_multiplier: 1, 2, or 4
        """
        if action == 0:
            return None

        # Calculate order size
        order_size = self.position_size * size_multiplier

        # Check max position size
        current_position = self.client.get_position(self.symbol)
        if current_position:
            if current_position.side == 'buy' and action == 1:
                if current_position.size + order_size > self.max_position_size:
                    print(f"  ⚠️  Skipping: Would exceed max position size")
                    return None
            elif current_position.side == 'sell' and action == 2:
                if current_position.size + order_size > self.max_position_size:
                    print(f"  ⚠️  Skipping: Would exceed max position size")
                    return None

        # Execute order
        side = 'buy' if action == 1 else 'sell'
        print(f"\n{'='*60}")
        print(f"  EXECUTING SIGNAL: {side.upper()} {order_size} {self.symbol}")
        print(f"  Size multiplier: {size_multiplier}x")
        print(f"{'='*60}")

        try:
            response = self.client.place_market_order(
                symbol=self.symbol,
                side=side,
                size=order_size
            )

            self.trade_count += 1
            print(f"  ✓ Order executed successfully (Trade #{self.trade_count})")

            # Show position summary
            summary = self.client.get_position_summary()
            print(f"  Open positions: {summary['open_positions']}")
            print(f"  Total realized PnL: ${summary['total_realized_pnl']:.2f}")

            return response

        except Exception as e:
            print(f"  ✗ Order execution failed: {e}")
            return None

    def run_once(self):
        """Run one iteration of the bot (check signal, execute if needed)."""
        print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Checking for signal...")

        # Get signal
        action, size_multiplier = self.get_signal()

        # Log signal
        signal_name = ['HOLD', 'BUY', 'SELL'][action]
        print(f"  Signal: {signal_name} ({size_multiplier}x)")

        # Execute if not hold
        if action != 0:
            # Check if this is a different signal than last time
            if (action, size_multiplier) != self.last_signal:
                self.execute_signal(action, size_multiplier)
                self.last_signal = (action, size_multiplier)
            else:
                print(f"  Skipping: Same signal as last iteration")
        else:
            self.last_signal = None

        # Show current position
        position = self.client.get_position(self.symbol)
        if position:
            print(f"  Current position: {position.side} {position.size} @ ${position.entry_price:.4f}")
        else:
            print(f"  Current position: FLAT")

    def run(self, max_iterations: Optional[int] = None):
        """
        Run the trading bot continuously.

        Args:
            max_iterations: Max iterations to run (None = infinite)
        """
        print("\n" + "=" * 80)
        print("STARTING LIVE TRADING BOT")
        print("=" * 80)
        print(f"\n⚠️  WARNING: This bot will place REAL orders!")
        print(f"Press Ctrl+C to stop\n")

        self.running = True
        iteration = 0

        try:
            while self.running:
                iteration += 1

                if max_iterations and iteration > max_iterations:
                    print(f"\nReached max iterations ({max_iterations}), stopping...")
                    break

                # Run one iteration
                self.run_once()

                # Wait for next update
                print(f"\nWaiting {self.update_interval/60:.1f} minutes until next check...")
                time.sleep(self.update_interval)

        except KeyboardInterrupt:
            print("\n\n" + "=" * 80)
            print("BOT STOPPED BY USER")
            print("=" * 80)

        finally:
            self.running = False
            self.print_final_summary()

    def print_final_summary(self):
        """Print final trading summary."""
        print("\n" + "=" * 80)
        print("FINAL SUMMARY")
        print("=" * 80)

        summary = self.client.get_position_summary()

        print(f"\nTotal trades executed: {self.trade_count}")
        print(f"Open positions: {summary['open_positions']}")
        print(f"Closed trades: {summary['closed_trades']}")
        print(f"Total realized PnL: ${summary['total_realized_pnl']:.2f}")

        if summary['open_positions'] > 0:
            print(f"\nOpen positions:")
            for symbol, pos_data in summary['positions'].items():
                print(f"  {symbol}: {pos_data['side']} {pos_data['size']} @ ${pos_data['entry_price']:.4f}")

        print("\n" + "=" * 80)


def main():
    """Main entry point."""
    print("\n")
    print("=" * 80)
    print("DELTA EXCHANGE LIVE TRADING BOT")
    print("Enhanced Rolling Window Strategy + Delta Exchange API")
    print("=" * 80)
    print("\n⚠️  WARNING: This bot places REAL orders with REAL money!")
    print("\nPrerequisites:")
    print("  1. IP address whitelisted on Delta Exchange")
    print("  2. API key has trading permissions")
    print("  3. Sufficient balance in account")
    print("\n" + "=" * 80)

    # API credentials
    API_KEY = "bon0v6zL7kgb0mB35oiahkMIqk7jEl"
    API_SECRET = "WxAVlnCJNVKVVma9Ew4b8PElVPEwlvDNAJ0U18zPQCaawx6TMXK5zvDQmzkP"

    # Or use environment variables for security
    # API_KEY = os.getenv('DELTA_API_KEY')
    # API_SECRET = os.getenv('DELTA_API_SECRET')

    # Initialize bot
    bot = DeltaLiveTradingBot(
        api_key=API_KEY,
        api_secret=API_SECRET,
        symbol="EVAAUSD",
        position_size=100,  # Base size: 100 EVAA
        training_window_hours=24,  # 24-hour rolling window
        update_interval_minutes=5,  # Check every 5 minutes
        max_position_size=1000  # Max 1000 EVAA
    )

    # Load historical data
    bot.load_historical_data(days=7)

    # Train strategy
    bot.train_strategy()

    # Confirmation prompt
    print("\n" + "=" * 80)
    print("⚠️  FINAL WARNING ⚠️")
    print("=" * 80)
    print("This bot will start placing REAL orders on Delta Exchange.")
    print("Make sure you:")
    print("  1. Have whitelisted your IP")
    print("  2. Have tested with small amounts first")
    print("  3. Understand the risks involved")
    print("\n" + "=" * 80)

    confirm = input("\nType 'START' to begin live trading: ")
    if confirm != 'START':
        print("Bot not started. Exiting...")
        return

    # Run bot (use max_iterations for testing, None for continuous)
    bot.run(max_iterations=5)  # Run 5 iterations for testing
    # bot.run()  # Run continuously until Ctrl+C


if __name__ == "__main__":
    main()
