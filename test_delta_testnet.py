"""
Test Delta Exchange India TESTNET API
Using testnet to verify API structure before production
"""

import sys
sys.path.insert(0, '/home/user/c2win')

from src.exchange.delta_client import DeltaExchangeClient
import json


def test_testnet_connection():
    """Test connection to India testnet."""
    print("=" * 80)
    print("TESTING DELTA EXCHANGE INDIA TESTNET")
    print("=" * 80)

    # Use testnet URL
    TESTNET_URL = "https://cdn-ind.testnet.deltaex.org"

    # Production credentials (may not work on testnet)
    API_KEY = "bon0v6zL7kgb0mB35oiahkMIqk7jEl"
    API_SECRET = "WxAVlnCJNVKVVma9Ew4b8PElVPEwlvDNAJ0U18zPQCaawx6TMXK5zvDQmzkP"

    print("\n1. Testing with MILLISECOND timestamps...")
    print(f"   URL: {TESTNET_URL}")

    client = DeltaExchangeClient(
        api_key=API_KEY,
        api_secret=API_SECRET,
        base_url=TESTNET_URL,
        use_milliseconds=True
    )

    # Try public endpoint first
    try:
        print("\n2. Testing public endpoint (products)...")
        products = client.get_products()
        print(f"   ✓ SUCCESS! Found {len(products)} products")

        # Show first few products
        print(f"\n   First 5 products:")
        for i, p in enumerate(products[:5]):
            print(f"     {i+1}. {p.get('symbol', 'N/A')} (ID: {p.get('id', 'N/A')})")

        # Search for EVA
        eva_products = [p for p in products if 'EVA' in p.get('symbol', '').upper()]
        if eva_products:
            print(f"\n   Found {len(eva_products)} EVA products:")
            for p in eva_products:
                print(f"     - {p.get('symbol')} (ID: {p.get('id')})")

    except Exception as e:
        print(f"   ✗ FAILED: {e}")

    # Try authenticated endpoint
    try:
        print("\n3. Testing authenticated endpoint (balance)...")
        balance = client.get_balance()
        print(f"   ✓ SUCCESS! Authentication works")
        print(f"   Balance: {json.dumps(balance, indent=2)[:200]}...")

    except Exception as e:
        print(f"   ✗ FAILED: {e}")
        print(f"   (This is expected if using production keys on testnet)")

    print("\n" + "=" * 80)


def test_production_ip_whitelist():
    """Check if IP whitelisting is the issue."""
    print("=" * 80)
    print("PRODUCTION API - IP WHITELIST CHECK")
    print("=" * 80)

    print("""
    The 403 'Access denied' error on production suggests:

    1. IP WHITELIST REQUIRED
       - Delta Exchange requires IP whitelisting for API access
       - You need to add your server IP to the whitelist
       - This is done in your Delta Exchange account settings

    2. HOW TO WHITELIST YOUR IP:
       a) Log in to https://www.delta.exchange/app/account/api
       b) Go to API settings
       c) Add your server's public IP address
       d) Enable required permissions (trading, reading)

    3. TESTNET ALTERNATIVE:
       - Create a testnet account at https://testnet.delta.exchange
       - Generate testnet API keys
       - Use testnet URL: https://cdn-ind.testnet.deltaex.org
       - No IP whitelist required for testnet

    4. API PERMISSIONS:
       Make sure your API key has these permissions:
       - Read balance
       - Place orders
       - Cancel orders
       - Read positions
    """)

    print("=" * 80)


def test_api_structure():
    """Test different API endpoint structures."""
    print("=" * 80)
    print("API STRUCTURE DIAGNOSTIC")
    print("=" * 80)

    import requests

    endpoints_to_test = [
        ("India Production", "https://api.india.delta.exchange/v2/products"),
        ("India Testnet", "https://cdn-ind.testnet.deltaex.org/v2/products"),
        ("Global Production", "https://api.delta.exchange/v2/products"),
        ("India Production (no v2)", "https://api.india.delta.exchange/products"),
    ]

    print("\nTesting which endpoints are accessible (public only):\n")

    for name, url in endpoints_to_test:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                count = len(data.get('result', []))
                print(f"  ✓ {name}: SUCCESS ({count} products)")
            else:
                print(f"  ✗ {name}: HTTP {response.status_code}")
        except Exception as e:
            print(f"  ✗ {name}: {str(e)[:50]}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    print("\n")
    test_testnet_connection()
    print("\n")
    test_api_structure()
    print("\n")
    test_production_ip_whitelist()
    print()
