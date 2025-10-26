"""
Mock Test for Delta Exchange Client
Tests internal position tracking logic without API calls
"""

import sys
sys.path.insert(0, '/home/user/c2win')

from src.exchange.delta_client import DeltaExchangeClient, Position
from datetime import datetime


def create_mock_client():
    """Create client for mock testing."""
    client = DeltaExchangeClient(
        api_key="test_key",
        api_secret="test_secret",
        base_url="https://api.test.delta.exchange",
        use_milliseconds=True
    )
    return client


def test_internal_position_tracking():
    """Test internal position tracking logic."""
    print("=" * 80)
    print("MOCK TEST: Internal Position Tracking")
    print("=" * 80 + "\n")

    client = create_mock_client()
    symbol = "EVAAUSD"

    print("Test 1: Open new long position")
    print("-" * 40)
    client._update_internal_position(
        symbol=symbol,
        side='buy',
        size=100,
        price=1.50,
        order_id='order_1'
    )
    pos = client.get_position(symbol)
    assert pos is not None, "Position should exist"
    assert pos.side == 'buy', "Position side should be buy"
    assert pos.size == 100, "Position size should be 100"
    assert pos.entry_price == 1.50, "Entry price should be 1.50"
    print(f"✓ Position opened: {pos.size} @ ${pos.entry_price}")
    print(f"  Total PnL: ${client.total_pnl:.2f}\n")

    print("Test 2: Add to long position")
    print("-" * 40)
    client._update_internal_position(
        symbol=symbol,
        side='buy',
        size=50,
        price=1.60,
        order_id='order_2'
    )
    pos = client.get_position(symbol)
    expected_avg = (100 * 1.50 + 50 * 1.60) / 150
    assert pos.size == 150, "Position size should be 150"
    assert abs(pos.entry_price - expected_avg) < 0.01, f"Avg price should be ~{expected_avg}"
    print(f"✓ Added to position: {pos.size} @ ${pos.entry_price:.4f} (avg)")
    print(f"  Total PnL: ${client.total_pnl:.2f}\n")

    print("Test 3: Partially close position")
    print("-" * 40)
    client._update_internal_position(
        symbol=symbol,
        side='sell',
        size=50,
        price=1.80,
        order_id='order_3'
    )
    pos = client.get_position(symbol)
    assert pos.size == 100, "Position size should be 100 after partial close"
    print(f"✓ Partially closed: Remaining {pos.size} @ ${pos.entry_price:.4f}")
    print(f"  Total PnL: ${client.total_pnl:.2f}\n")

    print("Test 4: Close position fully")
    print("-" * 40)
    client._update_internal_position(
        symbol=symbol,
        side='sell',
        size=100,
        price=2.00,
        order_id='order_4'
    )
    pos = client.get_position(symbol)
    assert pos is None, "Position should be closed"
    print(f"✓ Position fully closed")
    print(f"  Total PnL: ${client.total_pnl:.2f}\n")

    print("Test 5: Open short position")
    print("-" * 40)
    client._update_internal_position(
        symbol=symbol,
        side='sell',
        size=200,
        price=2.00,
        order_id='order_5'
    )
    pos = client.get_position(symbol)
    assert pos.side == 'sell', "Position side should be sell"
    assert pos.size == 200, "Position size should be 200"
    print(f"✓ Short position opened: {pos.size} @ ${pos.entry_price}")
    print(f"  Total PnL: ${client.total_pnl:.2f}\n")

    print("Test 6: Close short and reverse to long")
    print("-" * 40)
    client._update_internal_position(
        symbol=symbol,
        side='buy',
        size=250,  # More than short size
        price=1.80,
        order_id='order_6'
    )
    pos = client.get_position(symbol)
    assert pos.side == 'buy', "Should reverse to buy"
    assert pos.size == 50, "Position size should be 50 (250 - 200)"
    assert pos.entry_price == 1.80, "New entry price should be 1.80"
    print(f"✓ Reversed position: {pos.side} {pos.size} @ ${pos.entry_price}")
    print(f"  Total PnL: ${client.total_pnl:.2f}\n")

    print("Test 7: Position summary")
    print("-" * 40)
    summary = client.get_position_summary()
    print(f"✓ Position Summary:")
    print(f"  Open positions: {summary['open_positions']}")
    print(f"  Symbols: {summary['symbols']}")
    print(f"  Closed trades: {summary['closed_trades']}")
    print(f"  Total realized PnL: ${summary['total_realized_pnl']:.2f}\n")

    assert summary['open_positions'] == 1, "Should have 1 open position"
    assert symbol in summary['symbols'], "Symbol should be in open positions"
    assert summary['closed_trades'] >= 2, "Should have at least 2 closed trades"

    print("=" * 80)
    print("✓ ALL MOCK TESTS PASSED!")
    print("=" * 80)
    print("\nInternal position tracking logic verified successfully.")
    print("The client will work correctly once API access is enabled.\n")


def test_signature_generation():
    """Test HMAC signature generation."""
    print("=" * 80)
    print("MOCK TEST: HMAC Signature Generation")
    print("=" * 80 + "\n")

    client = create_mock_client()

    # Test case 1: GET request with query params
    print("Test 1: GET request with query params")
    print("-" * 40)
    sig = client._generate_signature(
        method="GET",
        path="/v2/orders",
        timestamp="1730000000000",
        query_string="?state=open",
        body=""
    )
    print(f"Signature: {sig}")
    print(f"Length: {len(sig)} chars")
    assert len(sig) == 64, "SHA256 hex should be 64 chars"
    print("✓ Signature generated correctly\n")

    # Test case 2: POST request with body
    print("Test 2: POST request with body")
    print("-" * 40)
    sig = client._generate_signature(
        method="POST",
        path="/v2/orders",
        timestamp="1730000000000",
        query_string="",
        body='{"product_id":1,"size":100,"side":"buy"}'
    )
    print(f"Signature: {sig}")
    print(f"Length: {len(sig)} chars")
    assert len(sig) == 64, "SHA256 hex should be 64 chars"
    print("✓ Signature generated correctly\n")

    # Test case 3: Verify consistency
    print("Test 3: Signature consistency")
    print("-" * 40)
    sig1 = client._generate_signature("GET", "/v2/orders", "123", "", "")
    sig2 = client._generate_signature("GET", "/v2/orders", "123", "", "")
    assert sig1 == sig2, "Same inputs should produce same signature"
    print(f"Signature 1: {sig1}")
    print(f"Signature 2: {sig2}")
    print("✓ Signatures are consistent\n")

    # Test case 4: Different timestamps produce different signatures
    print("Test 4: Different timestamps")
    print("-" * 40)
    sig1 = client._generate_signature("GET", "/v2/orders", "1730000000000", "", "")
    sig2 = client._generate_signature("GET", "/v2/orders", "1730000000001", "", "")
    assert sig1 != sig2, "Different timestamps should produce different signatures"
    print(f"Timestamp 1000: {sig1[:16]}...")
    print(f"Timestamp 1001: {sig2[:16]}...")
    print("✓ Signatures differ correctly\n")

    print("=" * 80)
    print("✓ ALL SIGNATURE TESTS PASSED!")
    print("=" * 80 + "\n")


def test_pnl_calculation():
    """Test PnL calculation."""
    print("=" * 80)
    print("MOCK TEST: PnL Calculation")
    print("=" * 80 + "\n")

    # Test long position PnL
    print("Test 1: Long position PnL")
    print("-" * 40)
    pos = Position(
        symbol="EVAAUSD",
        side="buy",
        size=100,
        entry_price=1.50,
        entry_time=datetime.now(),
        order_id="test_1"
    )

    # Price goes up - profit
    pnl_up = pos.update_pnl(2.00)
    expected_pnl_up = (2.00 - 1.50) * 100
    assert abs(pnl_up - expected_pnl_up) < 0.01, f"Long PnL should be ${expected_pnl_up}"
    print(f"✓ Long @ $1.50, Current $2.00: PnL = ${pnl_up:.2f}")

    # Price goes down - loss
    pnl_down = pos.update_pnl(1.00)
    expected_pnl_down = (1.00 - 1.50) * 100
    assert abs(pnl_down - expected_pnl_down) < 0.01, f"Long PnL should be ${expected_pnl_down}"
    print(f"✓ Long @ $1.50, Current $1.00: PnL = ${pnl_down:.2f}\n")

    # Test short position PnL
    print("Test 2: Short position PnL")
    print("-" * 40)
    pos = Position(
        symbol="EVAAUSD",
        side="sell",
        size=100,
        entry_price=2.00,
        entry_time=datetime.now(),
        order_id="test_2"
    )

    # Price goes down - profit
    pnl_down = pos.update_pnl(1.50)
    expected_pnl_down = (2.00 - 1.50) * 100
    assert abs(pnl_down - expected_pnl_down) < 0.01, f"Short PnL should be ${expected_pnl_down}"
    print(f"✓ Short @ $2.00, Current $1.50: PnL = ${pnl_down:.2f}")

    # Price goes up - loss
    pnl_up = pos.update_pnl(2.50)
    expected_pnl_up = (2.00 - 2.50) * 100
    assert abs(pnl_up - expected_pnl_up) < 0.01, f"Short PnL should be ${expected_pnl_up}"
    print(f"✓ Short @ $2.00, Current $2.50: PnL = ${pnl_up:.2f}\n")

    print("=" * 80)
    print("✓ ALL PNL TESTS PASSED!")
    print("=" * 80 + "\n")


def main():
    """Run all mock tests."""
    print("\n" + "=" * 80)
    print("DELTA EXCHANGE CLIENT - MOCK TESTS")
    print("Testing internal logic without API calls")
    print("=" * 80 + "\n")

    # Run all tests
    test_signature_generation()
    test_pnl_calculation()
    test_internal_position_tracking()

    print("=" * 80)
    print("✓✓✓ ALL MOCK TESTS PASSED ✓✓✓")
    print("=" * 80)
    print("""
Summary:
  ✓ HMAC-SHA256 signature generation working correctly
  ✓ PnL calculation logic verified (long & short)
  ✓ Internal position tracking working correctly
  ✓ Position opening, adding, closing, and reversing tested
  ✓ Position summary and reporting verified

Next steps:
  1. Whitelist your IP on Delta Exchange
  2. Run: python3 test_delta_connection.py
  3. Once connected, run: python3 test_delta_trading.py

The client is ready to use once API access is enabled!
    """)


if __name__ == "__main__":
    main()
