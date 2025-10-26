# Delta Exchange India API Setup Guide

## Current Status

✅ **Implemented:**
- Delta Exchange API client with HMAC-SHA256 authentication
- Millisecond timestamp support
- Internal position tracking (no `position.close()` method)
- Order placement methods (market & limit orders)
- Position management with PnL tracking

⚠️ **Issue: IP Whitelisting Required**
- All API endpoints (even public ones) return 403 "Access denied"
- Delta Exchange requires IP whitelisting for API access

## How to Enable API Access

### Step 1: Whitelist Your IP Address

1. **Get Your Server's Public IP:**
   ```bash
   curl ifconfig.me
   ```

2. **Log in to Delta Exchange:**
   - Go to: https://www.delta.exchange/app/account/api
   - Navigate to API Settings

3. **Add IP to Whitelist:**
   - Add your server's public IP address
   - Click "Save"

### Step 2: Verify API Permissions

Make sure your API key has these permissions enabled:
- ✅ Read balance
- ✅ Place orders
- ✅ Cancel orders
- ✅ Read positions
- ✅ Read orders

### Step 3: Test Connection

After whitelisting your IP, run:
```bash
python3 test_delta_connection.py
```

Expected output:
```
✓ Client initialization: SUCCESS
✓ EVAAUSD discovery: SUCCESS
✓ Authentication: SUCCESS
```

## API Client Usage

### Basic Setup

```python
from src.exchange.delta_client import DeltaExchangeClient

# Initialize client
client = DeltaExchangeClient(
    api_key="your_api_key",
    api_secret="your_api_secret",
    base_url="https://api.india.delta.exchange",
    use_milliseconds=True  # Use millisecond timestamps
)
```

### Trading EVAAUSD

#### 1. Check Product Details

```python
# Get EVAAUSD product info
eva_product = client.get_product('EVAAUSD')
print(f"Product ID: {eva_product['id']}")
print(f"Tick size: {eva_product['tick_size']}")
```

#### 2. Place Market Order

```python
# Buy 100 EVAA
response = client.place_market_order(
    symbol='EVAAUSD',
    side='buy',
    size=100
)
print(f"Order placed: {response}")
```

#### 3. Place Limit Order

```python
# Sell 100 EVAA at $1.50
response = client.place_limit_order(
    symbol='EVAAUSD',
    side='sell',
    size=100,
    limit_price=1.50,
    time_in_force='gtc'  # Good till cancel
)
```

#### 4. Check Position

```python
# Get current position
position = client.get_position('EVAAUSD')
if position:
    print(f"Side: {position.side}")
    print(f"Size: {position.size}")
    print(f"Entry price: {position.entry_price}")
```

#### 5. Close Position (Manual)

```python
# Close position with market order
response = client.close_position_manually('EVAAUSD')

# Or close with limit order
response = client.close_position_manually('EVAAUSD', close_price=1.60)
```

#### 6. Get Position Summary

```python
summary = client.get_position_summary()
print(f"Open positions: {summary['open_positions']}")
print(f"Total PnL: ${summary['total_realized_pnl']:.2f}")
```

## Internal Position Tracking

The client **does NOT use** Delta Exchange's `position.close()` method. Instead, it:

1. **Tracks positions internally** using Python data structures
2. **Closes positions** by placing opposite orders
3. **Calculates PnL** automatically when positions are closed

### How It Works

```python
# Buy 100 EVAA
client.place_market_order('EVAAUSD', 'buy', 100)
# Internal: Opens long position of 100 @ $1.50

# Sell 50 EVAA (partial close)
client.place_market_order('EVAAUSD', 'sell', 50)
# Internal: Reduces position to 50, calculates partial PnL

# Sell 50 EVAA (full close)
client.place_market_order('EVAAUSD', 'sell', 50)
# Internal: Closes position fully, adds to total PnL
```

### Position States

- **Opening:** Buy/sell creates new position
- **Adding:** Same-side order increases position (averages entry price)
- **Reducing:** Opposite-side order reduces position (realizes PnL)
- **Closing:** Opposite-side order >= position size closes fully

## HMAC Signature Generation

The client automatically generates HMAC-SHA256 signatures for all authenticated requests.

### Signature Format

```
signature = HMAC-SHA256(
    secret,
    method + timestamp + path + query_string + body
)
```

### Example

```python
# For: GET /v2/orders?state=open
method = "GET"
timestamp = "1730000000000"  # milliseconds
path = "/v2/orders"
query = "?state=open"
body = ""

message = "GET" + "1730000000000" + "/v2/orders" + "?state=open" + ""
signature = HMAC-SHA256(api_secret, message)
```

### Headers Sent

```python
{
    'api-key': 'your_api_key',
    'timestamp': '1730000000000',
    'signature': 'generated_signature_hex',
    'Content-Type': 'application/json',
    'User-Agent': 'delta-python-client'
}
```

## Advanced Features

### Get Account Balance

```python
balance = client.get_balance()
print(balance)
```

### Get Open Orders

```python
# Get all open orders
orders = client.get_orders(state='open')

# Get open orders for specific product
eva_product = client.get_product('EVAAUSD')
orders = client.get_orders(product_id=eva_product['id'], state='open')
```

### Cancel Orders

```python
# Cancel specific order
client.cancel_order(order_id=12345)

# Cancel all orders
client.cancel_all_orders()

# Cancel all orders for specific product
eva_product = client.get_product('EVAAUSD')
client.cancel_all_orders(product_id=eva_product['id'])
```

### Get Ticker Data

```python
ticker = client.get_ticker('EVAAUSD')
print(f"Current price: {ticker['mark_price']}")
```

## Timestamp Format

The user specified **millisecond timestamps**, so the client uses:

```python
timestamp = int(time.time() * 1000)  # Milliseconds since epoch
```

If you need to switch to seconds:

```python
client.use_milliseconds = False
```

## Troubleshooting

### Error: 403 Forbidden / Access Denied

**Solution:** Whitelist your IP address (see Step 1 above)

### Error: Invalid Signature

**Solutions:**
1. Check API secret is correct
2. Try switching timestamp format:
   ```python
   client.use_milliseconds = False  # Try seconds instead
   ```
3. Verify system time is synchronized

### Error: Product Not Found

```python
# List all available products
products = client.get_products()
for p in products:
    if 'EVA' in p['symbol']:
        print(f"{p['symbol']} (ID: {p['id']})")
```

### Error: Insufficient Balance

Check your balance:
```python
balance = client.get_balance()
print(balance)
```

## Testing Checklist

Before live trading:

- [ ] IP address whitelisted
- [ ] API permissions enabled
- [ ] Test connection successful (`test_delta_connection.py`)
- [ ] EVAAUSD product found
- [ ] Authentication working
- [ ] Test small market order
- [ ] Verify position tracking
- [ ] Test closing position
- [ ] Check PnL calculation

## File Structure

```
/home/user/c2win/
├── src/
│   └── exchange/
│       └── delta_client.py          # Main API client
├── test_delta_connection.py         # Connection tests
├── test_delta_testnet.py            # Testnet diagnostic
├── test_delta_trading.py            # Trading tests (run after IP whitelist)
└── DELTA_EXCHANGE_SETUP.md          # This file
```

## Next Steps

1. **Whitelist your IP** on Delta Exchange
2. **Run connection test:** `python3 test_delta_connection.py`
3. **Test small trades:** `python3 test_delta_trading.py`
4. **Integrate with strategy:** See integration examples below

## Integration with Existing Trading Environment

### Option 1: Use with Enhanced Rolling Window

```python
from src.exchange.delta_client import DeltaExchangeClient
from src.analysis.enhanced_rolling_tracer import EnhancedRollingTracer

# Initialize
client = DeltaExchangeClient(api_key=..., api_secret=...)
tracer = EnhancedRollingTracer(window_size=288, step_size=12)

# Get signal
action, size = tracer.predict_aggressive(df, current_idx, current_position)

# Execute on Delta Exchange
if action == 1:  # Buy
    client.place_market_order('EVAAUSD', 'buy', size * 100)
elif action == 2:  # Sell
    client.place_market_order('EVAAUSD', 'sell', size * 100)
```

### Option 2: Create Live Trading Bot

See `test_delta_trading.py` for complete example.

## Security Notes

⚠️ **IMPORTANT:**

1. **Never commit API keys** to version control
2. **Use environment variables:**
   ```python
   import os
   API_KEY = os.getenv('DELTA_API_KEY')
   API_SECRET = os.getenv('DELTA_API_SECRET')
   ```
3. **Set minimal permissions** on your API key
4. **Monitor positions regularly**
5. **Start with small sizes** to test

## Support

- Delta Exchange India Support: https://www.delta.exchange/support
- API Documentation: https://docs.delta.exchange
- Community: https://community.delta.exchange
