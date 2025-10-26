"""
Delta Exchange Trading Tests
Run this after your IP is whitelisted

Tests order placement, position tracking, and closing positions
"""

import sys
sys.path.insert(0, '/home/user/c2win')

from src.exchange.delta_client import DeltaExchangeClient
import json
import time


def setup_client():
    """Initialize Delta Exchange client."""
    API_KEY = "bon0v6zL7kgb0mB35oiahkMIqk7jEl"
    API_SECRET = "WxAVlnCJNVKVVma9Ew4b8PElVPEwlvDNAJ0U18zPQCaawx6TMXK5zvDQmzkP"
    BASE_URL = "https://api.india.delta.exchange"

    client = DeltaExchangeClient(
        api_key=API_KEY,
        api_secret=API_SECRET,
        base_url=BASE_URL,
        use_milliseconds=True
    )

    return client


def test_1_check_balance(client):
    """Test 1: Check account balance."""
    print("=" * 80)
    print("TEST 1: Check Account Balance")
    print("=" * 80)

    try:
        balance = client.get_balance()
        print("✓ Balance retrieved successfully")
        print(json.dumps(balance, indent=2))
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_2_find_evaausd(client):
    """Test 2: Find EVAAUSD product."""
    print("\n" + "=" * 80)
    print("TEST 2: Find EVAAUSD Product")
    print("=" * 80)

    try:
        eva_product = client.get_product('EVAAUSD')
        if eva_product:
            print("✓ EVAAUSD found!")
            print(f"  Product ID: {eva_product.get('id')}")
            print(f"  Symbol: {eva_product.get('symbol')}")
            print(f"  Tick size: {eva_product.get('tick_size')}")
            print(f"  Contract size: {eva_product.get('contract_value')}")
            return eva_product
        else:
            print("✗ EVAAUSD not found")
            print("\nSearching for EVA products...")
            products = client.get_products()
            eva_products = [p for p in products if 'EVA' in p.get('symbol', '').upper()]
            if eva_products:
                print(f"Found {len(eva_products)} EVA products:")
                for p in eva_products[:5]:
                    print(f"  - {p['symbol']} (ID: {p['id']})")
            return None
    except Exception as e:
        print(f"✗ Failed: {e}")
        return None


def test_3_place_small_buy_order(client, symbol='EVAAUSD', size=10):
    """Test 3: Place small buy order."""
    print("\n" + "=" * 80)
    print(f"TEST 3: Place Small Buy Order ({size} {symbol})")
    print("=" * 80)

    print(f"\n⚠️  WARNING: This will place a REAL order for {size} {symbol}")
    print("Make sure you have sufficient balance!\n")

    confirm = input("Type 'YES' to proceed: ")
    if confirm != 'YES':
        print("Skipped by user")
        return None

    try:
        print(f"\nPlacing market buy order: {size} {symbol}...")
        response = client.place_market_order(
            symbol=symbol,
            side='buy',
            size=size
        )

        print("✓ Order placed successfully!")
        print(json.dumps(response, indent=2))

        # Check position
        position = client.get_position(symbol)
        if position:
            print(f"\n✓ Position opened:")
            print(f"  Side: {position.side}")
            print(f"  Size: {position.size}")
            print(f"  Entry price: {position.entry_price}")
            print(f"  Order ID: {position.order_id}")

        return response

    except Exception as e:
        print(f"✗ Failed: {e}")
        return None


def test_4_check_position(client, symbol='EVAAUSD'):
    """Test 4: Check current position."""
    print("\n" + "=" * 80)
    print(f"TEST 4: Check Position ({symbol})")
    print("=" * 80)

    try:
        position = client.get_position(symbol)
        if position:
            print(f"✓ Position found:")
            print(f"  Symbol: {position.symbol}")
            print(f"  Side: {position.side}")
            print(f"  Size: {position.size}")
            print(f"  Entry price: ${position.entry_price:.4f}")
            print(f"  Entry time: {position.entry_time}")

            # Get current price for PnL
            ticker = client.get_ticker(symbol)
            current_price = ticker.get('result', {}).get('mark_price', position.entry_price)
            pnl = position.update_pnl(float(current_price))
            print(f"  Current price: ${current_price:.4f}")
            print(f"  Unrealized PnL: ${pnl:.2f}")

            return position
        else:
            print(f"✓ No open position for {symbol}")
            return None

    except Exception as e:
        print(f"✗ Failed: {e}")
        return None


def test_5_partial_close(client, symbol='EVAAUSD'):
    """Test 5: Partially close position."""
    print("\n" + "=" * 80)
    print(f"TEST 5: Partially Close Position ({symbol})")
    print("=" * 80)

    position = client.get_position(symbol)
    if not position:
        print("✗ No position to close")
        return None

    # Close half the position
    close_size = position.size / 2
    print(f"\nCurrent position: {position.size} {symbol} ({position.side})")
    print(f"Will close: {close_size:.2f} {symbol}")

    confirm = input("\nType 'YES' to proceed: ")
    if confirm != 'YES':
        print("Skipped by user")
        return None

    try:
        opposite_side = 'sell' if position.side == 'buy' else 'buy'
        print(f"\nPlacing market {opposite_side} order: {close_size:.2f} {symbol}...")

        response = client.place_market_order(
            symbol=symbol,
            side=opposite_side,
            size=close_size
        )

        print("✓ Partial close successful!")
        print(json.dumps(response, indent=2))

        # Check updated position
        updated_position = client.get_position(symbol)
        if updated_position:
            print(f"\n✓ Remaining position:")
            print(f"  Size: {updated_position.size}")
            print(f"  Entry price: ${updated_position.entry_price:.4f}")

        # Show PnL summary
        summary = client.get_position_summary()
        print(f"\n✓ PnL Summary:")
        print(f"  Total realized PnL: ${summary['total_realized_pnl']:.2f}")

        return response

    except Exception as e:
        print(f"✗ Failed: {e}")
        return None


def test_6_close_position_fully(client, symbol='EVAAUSD'):
    """Test 6: Close position fully."""
    print("\n" + "=" * 80)
    print(f"TEST 6: Close Position Fully ({symbol})")
    print("=" * 80)

    position = client.get_position(symbol)
    if not position:
        print("✓ No position to close (already flat)")
        return None

    print(f"\nCurrent position: {position.size} {symbol} ({position.side})")

    confirm = input("\nType 'YES' to close position: ")
    if confirm != 'YES':
        print("Skipped by user")
        return None

    try:
        print(f"\nClosing position...")
        response = client.close_position_manually(symbol)

        print("✓ Position closed successfully!")
        print(json.dumps(response, indent=2))

        # Verify position is gone
        final_position = client.get_position(symbol)
        if final_position is None:
            print("\n✓ Position fully closed")

        # Final PnL summary
        summary = client.get_position_summary()
        print(f"\n✓ Final PnL Summary:")
        print(f"  Total realized PnL: ${summary['total_realized_pnl']:.2f}")
        print(f"  Total closed trades: {summary['closed_trades']}")

        return response

    except Exception as e:
        print(f"✗ Failed: {e}")
        return None


def test_7_position_summary(client):
    """Test 7: Get position summary."""
    print("\n" + "=" * 80)
    print("TEST 7: Position Summary")
    print("=" * 80)

    try:
        summary = client.get_position_summary()
        print("✓ Position summary:")
        print(json.dumps(summary, indent=2))
        return summary
    except Exception as e:
        print(f"✗ Failed: {e}")
        return None


def main():
    """Run all trading tests."""
    print("\n" + "=" * 80)
    print("DELTA EXCHANGE TRADING TESTS")
    print("⚠️  WARNING: These tests place REAL orders with REAL money!")
    print("=" * 80)
    print("\nPrerequisites:")
    print("  ✓ IP address whitelisted on Delta Exchange")
    print("  ✓ API key has trading permissions")
    print("  ✓ Sufficient balance in account")
    print("\n" + "=" * 80 + "\n")

    # Initialize client
    print("Initializing client...")
    client = setup_client()

    # Run tests
    tests_run = []

    # Test 1: Balance
    if test_1_check_balance(client):
        tests_run.append("Balance ✓")
    else:
        print("\n✗ Cannot proceed without balance access")
        print("Please verify:")
        print("  1. IP address is whitelisted")
        print("  2. API credentials are correct")
        return

    # Test 2: Find product
    eva_product = test_2_find_evaausd(client)
    if eva_product:
        tests_run.append("Product Discovery ✓")
    else:
        print("\n✗ Cannot proceed without EVAAUSD")
        return

    # Test 3: Buy order (optional - requires confirmation)
    buy_response = test_3_place_small_buy_order(client, 'EVAAUSD', size=10)
    if buy_response:
        tests_run.append("Buy Order ✓")

        time.sleep(2)  # Wait for order to settle

        # Test 4: Check position
        if test_4_check_position(client, 'EVAAUSD'):
            tests_run.append("Position Check ✓")

        # Test 5: Partial close (optional - requires confirmation)
        partial_response = test_5_partial_close(client, 'EVAAUSD')
        if partial_response:
            tests_run.append("Partial Close ✓")

        time.sleep(2)  # Wait for order to settle

        # Test 6: Full close (optional - requires confirmation)
        close_response = test_6_close_position_fully(client, 'EVAAUSD')
        if close_response:
            tests_run.append("Full Close ✓")

    # Test 7: Summary
    if test_7_position_summary(client):
        tests_run.append("Summary ✓")

    # Final summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    for test in tests_run:
        print(f"  {test}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
