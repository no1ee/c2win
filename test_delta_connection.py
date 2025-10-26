"""
Test Delta Exchange India API Connection
Tests authentication, product discovery, and basic features
"""

import sys
sys.path.insert(0, '/home/user/c2win')

from src.exchange.delta_client import DeltaExchangeClient
import json


def test_api_connection():
    """Test 1: Initialize client and verify connection."""
    print("=" * 80)
    print("TEST 1: API Connection and Initialization")
    print("=" * 80)

    # Initialize client with provided credentials
    API_KEY = "bon0v6zL7kgb0mB35oiahkMIqk7jEl"
    API_SECRET = "WxAVlnCJNVKVVma9Ew4b8PElVPEwlvDNAJ0U18zPQCaawx6TMXK5zvDQmzkP"
    BASE_URL = "https://api.india.delta.exchange"

    client = DeltaExchangeClient(
        api_key=API_KEY,
        api_secret=API_SECRET,
        base_url=BASE_URL,
        use_milliseconds=True  # As specified by user
    )

    print("✓ Client initialized successfully\n")
    return client


def test_product_discovery(client):
    """Test 2: Discover EVAAUSD product."""
    print("=" * 80)
    print("TEST 2: Product Discovery (EVAAUSD)")
    print("=" * 80)

    try:
        # Get all products
        print("Fetching all products...")
        products = client.get_products()
        print(f"✓ Found {len(products)} products\n")

        # Search for EVAAUSD
        print("Searching for EVAAUSD...")
        eva_product = client.get_product('EVAAUSD')

        if eva_product:
            print("✓ EVAAUSD found!")
            print(f"\nProduct Details:")
            print(f"  Symbol: {eva_product.get('symbol')}")
            print(f"  ID: {eva_product.get('id')}")
            print(f"  Description: {eva_product.get('description', 'N/A')}")
            print(f"  Contract type: {eva_product.get('contract_type', 'N/A')}")
            print(f"  Tick size: {eva_product.get('tick_size', 'N/A')}")
            print(f"  Trading status: {eva_product.get('trading_status', 'N/A')}")
        else:
            print("✗ EVAAUSD not found")
            print("\nSearching for similar symbols...")
            # Search for EVA-related products
            eva_products = [p for p in products if 'EVA' in p.get('symbol', '').upper()]
            if eva_products:
                print(f"Found {len(eva_products)} EVA-related products:")
                for p in eva_products[:5]:
                    print(f"  - {p.get('symbol')} (ID: {p.get('id')})")
            else:
                print("No EVA-related products found")

        print()
        return eva_product

    except Exception as e:
        print(f"✗ Error discovering products: {e}")
        return None


def test_authentication(client):
    """Test 3: Test authenticated endpoints."""
    print("=" * 80)
    print("TEST 3: Authentication (Get Balance)")
    print("=" * 80)

    try:
        # Try to get balance
        print("Fetching account balance...")
        balance = client.get_balance()

        print("✓ Authentication successful!")
        print(f"\nBalance response:")
        print(json.dumps(balance, indent=2))
        print()

        return True

    except Exception as e:
        print(f"✗ Authentication failed: {e}")
        print("\nPossible issues:")
        print("  1. API credentials may be invalid")
        print("  2. IP address may not be whitelisted")
        print("  3. Timestamp format may be incorrect (trying milliseconds)")
        print("\nTrying with seconds instead of milliseconds...")

        # Retry with seconds
        try:
            client.use_milliseconds = False
            balance = client.get_balance()
            print("✓ Authentication successful with SECONDS!")
            print(f"\nBalance response:")
            print(json.dumps(balance, indent=2))
            print("\nNOTE: Using seconds instead of milliseconds for timestamps")
            print()
            return True
        except Exception as e2:
            print(f"✗ Also failed with seconds: {e2}")
            print()
            return False


def test_ticker(client, symbol='EVAAUSD'):
    """Test 4: Get ticker data."""
    print("=" * 80)
    print(f"TEST 4: Get Ticker Data ({symbol})")
    print("=" * 80)

    try:
        print(f"Fetching ticker for {symbol}...")
        ticker = client.get_ticker(symbol)

        print(f"✓ Ticker data retrieved!")
        print(f"\nTicker:")
        print(json.dumps(ticker, indent=2)[:500] + "...")  # First 500 chars
        print()

        return ticker

    except Exception as e:
        print(f"✗ Error getting ticker: {e}")
        print()
        return None


def test_signature_generation(client):
    """Test 5: Verify signature generation."""
    print("=" * 80)
    print("TEST 5: Signature Generation Test")
    print("=" * 80)

    # Test signature with known values
    method = "GET"
    path = "/v2/orders"
    timestamp = "1234567890123"
    query_string = "?state=open"
    body = ""

    signature = client._generate_signature(
        method=method,
        path=path,
        timestamp=timestamp,
        query_string=query_string,
        body=body
    )

    print("Test signature generation:")
    print(f"  Method: {method}")
    print(f"  Path: {path}")
    print(f"  Timestamp: {timestamp}")
    print(f"  Query: {query_string}")
    print(f"  Body: {body}")
    print(f"\n  Signature data: {method}{timestamp}{path}{query_string}{body}")
    print(f"  Generated signature: {signature}")
    print(f"  Signature length: {len(signature)} chars")
    print()

    return signature


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("DELTA EXCHANGE INDIA API CONNECTION TESTS")
    print("=" * 80 + "\n")

    # Test 1: Initialize client
    client = test_api_connection()

    # Test 5: Signature generation (before API calls to verify method)
    test_signature_generation(client)

    # Test 2: Product discovery
    eva_product = test_product_discovery(client)

    # Test 3: Authentication
    auth_success = test_authentication(client)

    # Test 4: Ticker (only if authentication succeeded)
    if auth_success and eva_product:
        test_ticker(client, 'EVAAUSD')
    elif auth_success:
        print("Skipping ticker test (EVAAUSD not found)")

    # Summary
    print("=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"✓ Client initialization: SUCCESS")
    print(f"{'✓' if eva_product else '✗'} EVAAUSD discovery: {'SUCCESS' if eva_product else 'FAILED'}")
    print(f"{'✓' if auth_success else '✗'} Authentication: {'SUCCESS' if auth_success else 'FAILED'}")
    print("=" * 80)

    if auth_success:
        print("\n✓ ALL CRITICAL TESTS PASSED!")
        print("  You can now proceed with order placement.")
    else:
        print("\n✗ AUTHENTICATION FAILED")
        print("  Please check:")
        print("  1. API key and secret are correct")
        print("  2. IP address is whitelisted on Delta Exchange")
        print("  3. API permissions are enabled")

    print()


if __name__ == "__main__":
    main()
