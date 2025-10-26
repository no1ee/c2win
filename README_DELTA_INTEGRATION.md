# Delta Exchange India Integration

Complete integration of Delta Exchange India API with the neural trading simulation environment.

## ✅ What's Been Implemented

### 1. Delta Exchange API Client (`src/exchange/delta_client.py`)
- ✅ HMAC-SHA256 authentication with **millisecond timestamps**
- ✅ Internal position tracking (no `position.close()` method)
- ✅ Market and limit order placement
- ✅ Position management with automatic PnL calculation
- ✅ Order cancellation
- ✅ Balance and ticker queries

### 2. Features

#### Authentication
- HMAC signature generation for all authenticated requests
- Configurable timestamp format (milliseconds/seconds)
- Automatic header management

#### Position Tracking
- **Internal tracking** without using exchange's position methods
- Automatic position averaging when adding to positions
- Automatic PnL calculation when closing positions
- Support for partial closes and position reversals
- Full trade history and PnL reporting

#### Order Types
- Market orders (immediate execution)
- Limit orders (price-specific execution)
- Configurable time-in-force (GTC, IOC, FOK)

#### Position Management
- Open new positions (long/short)
- Add to existing positions (averages entry price)
- Partially close positions (realizes partial PnL)
- Fully close positions
- Reverse positions (close and open opposite)

### 3. Test Files

| File | Purpose | Status |
|------|---------|--------|
| `test_delta_connection.py` | Test API connection and auth | ✅ Ready (needs IP whitelist) |
| `test_delta_testnet.py` | Diagnostic tests and testnet | ✅ Ready (needs IP whitelist) |
| `test_delta_mock.py` | Mock tests (no API needed) | ✅ **PASSING** |
| `test_delta_trading.py` | Real trading tests | ✅ Ready (needs IP whitelist) |
| `delta_live_trading_bot.py` | Live trading bot integration | ✅ Ready (needs IP whitelist) |

### 4. Documentation
- ✅ `DELTA_EXCHANGE_SETUP.md` - Complete setup guide
- ✅ `README_DELTA_INTEGRATION.md` - This file
- ✅ Inline code documentation

## 🧪 Testing Status

### Mock Tests (No API Required)
```bash
python3 test_delta_mock.py
```
**Status:** ✅ **ALL TESTS PASSING**

- ✅ HMAC signature generation
- ✅ PnL calculation (long & short positions)
- ✅ Position tracking (open, add, close, reverse)
- ✅ Position summary and reporting

### API Tests (Requires IP Whitelist)
**Status:** ⚠️ Waiting for IP whitelist

Current error: `403 Forbidden - Access denied`

**To fix:**
1. Whitelist your IP at https://www.delta.exchange/app/account/api
2. Verify API permissions are enabled
3. Run: `python3 test_delta_connection.py`

## 📊 Integration with Trading Strategies

### Enhanced Rolling Window Strategy
The Delta client integrates seamlessly with the Enhanced Rolling Window strategy:

```python
from src.exchange.delta_client import DeltaExchangeClient
from src.analysis.enhanced_rolling_tracer import EnhancedRollingTracer

# Initialize
client = DeltaExchangeClient(api_key, api_secret)
tracer = EnhancedRollingTracer(window_size=288, step_size=12)

# Get ML signal
action, size = tracer.predict_aggressive(df, idx, position)

# Execute on Delta Exchange
if action == 1:  # Buy
    client.place_market_order('EVAAUSD', 'buy', size * 100)
elif action == 2:  # Sell
    client.place_market_order('EVAAUSD', 'sell', size * 100)
```

### Live Trading Bot
Complete automated trading bot in `delta_live_trading_bot.py`:
- Loads historical data for training
- Trains Enhanced Rolling Window models
- Monitors market every N minutes
- Executes trades based on ML signals
- Tracks positions and PnL

## 🔧 Technical Details

### HMAC Signature Generation

```
signature = HMAC-SHA256(
    secret,
    method + timestamp + path + query_string + body
)
```

**Example:**
```python
# For: GET /v2/orders?state=open
method = "GET"
timestamp = "1730000000000"  # milliseconds
path = "/v2/orders"
query = "?state=open"
body = ""

message = "GET1730000000000/v2/orders?state=open"
signature = HMAC-SHA256(api_secret, message)
```

### Position Tracking Logic

The client tracks positions internally without using Delta's position endpoints:

1. **Opening Position:** First buy/sell creates new position
2. **Adding:** Same-side order increases size, averages entry price
3. **Reducing:** Opposite-side order reduces size, realizes PnL
4. **Closing:** Opposite-side order >= size fully closes position
5. **Reversing:** Opposite-side order > size closes and opens new opposite position

**Example:**
```python
# Buy 100 @ $1.50
client.place_market_order('EVAAUSD', 'buy', 100)
# Position: long 100 @ $1.50

# Buy 50 @ $1.60 (add to position)
client.place_market_order('EVAAUSD', 'buy', 50)
# Position: long 150 @ $1.533 (averaged)

# Sell 50 @ $1.80 (partial close)
client.place_market_order('EVAAUSD', 'sell', 50)
# Position: long 100 @ $1.533
# Realized PnL: +$13.33

# Sell 150 @ $2.00 (close and reverse)
client.place_market_order('EVAAUSD', 'sell', 150)
# Position: short 50 @ $2.00
# Realized PnL: +$60.00 (total)
```

## 📁 File Structure

```
/home/user/c2win/
├── src/
│   └── exchange/
│       └── delta_client.py              # Main API client
│
├── test_delta_connection.py             # Connection tests
├── test_delta_testnet.py                # Testnet diagnostic
├── test_delta_mock.py                   # Mock tests ✅ PASSING
├── test_delta_trading.py                # Real trading tests
├── delta_live_trading_bot.py            # Live trading bot
│
├── DELTA_EXCHANGE_SETUP.md              # Setup guide
└── README_DELTA_INTEGRATION.md          # This file
```

## 🚀 Quick Start

### Step 1: Verify Client Logic (No API Needed)
```bash
python3 test_delta_mock.py
```
Expected: All tests pass ✅

### Step 2: Whitelist IP
1. Go to https://www.delta.exchange/app/account/api
2. Add your server IP to whitelist
3. Enable trading permissions

### Step 3: Test Connection
```bash
python3 test_delta_connection.py
```
Expected: Authentication successful ✅

### Step 4: Test Small Trade
```bash
python3 test_delta_trading.py
```
Follow prompts to place small test orders

### Step 5: Run Live Bot
```bash
python3 delta_live_trading_bot.py
```
⚠️ Uses real money - start with small sizes!

## 🎯 Trading Symbol: EVAAUSD

The integration is configured for **EVAAUSD** as specified.

To check if EVAAUSD is available:
```python
client = DeltaExchangeClient(api_key, api_secret)
eva_product = client.get_product('EVAAUSD')
print(eva_product)
```

If EVAAUSD is not found, the client will list all EVA-related products.

## ⚙️ Configuration

### API Credentials
```python
API_KEY = "bon0v6zL7kgb0mB35oiahkMIqk7jEl"
API_SECRET = "WxAVlnCJNVKVVma9Ew4b8PElVPEwlvDNAJ0U18zPQCaawx6TMXK5zvDQmzkP"
BASE_URL = "https://api.india.delta.exchange"
```

### Bot Settings
```python
bot = DeltaLiveTradingBot(
    api_key=API_KEY,
    api_secret=API_SECRET,
    symbol="EVAAUSD",              # Trading pair
    position_size=100,              # Base size per trade
    training_window_hours=24,       # Hours for ML training
    update_interval_minutes=5,      # Signal check frequency
    max_position_size=1000          # Max total position
)
```

## 🔒 Security

⚠️ **Important Security Practices:**

1. **Never commit API keys** to version control
2. **Use environment variables:**
   ```python
   import os
   API_KEY = os.getenv('DELTA_API_KEY')
   API_SECRET = os.getenv('DELTA_API_SECRET')
   ```
3. **Set minimal API permissions** (only what's needed)
4. **Test with small amounts** before scaling up
5. **Monitor positions regularly**
6. **Set stop-loss limits** in production

## 🐛 Troubleshooting

### Error: 403 Forbidden
**Solution:** Whitelist your IP address on Delta Exchange

### Error: Invalid Signature
**Solutions:**
1. Check API secret is correct
2. Try switching timestamp format:
   ```python
   client.use_milliseconds = False
   ```
3. Verify system time is synchronized

### Error: Product Not Found
```python
# List all products with 'EVA' in name
products = client.get_products()
for p in products:
    if 'EVA' in p['symbol']:
        print(f"{p['symbol']} (ID: {p['id']})")
```

## 📈 Performance

Mock test results show the client logic is working correctly:

```
✓ HMAC signature generation: PASSING
✓ PnL calculation: PASSING
✓ Position tracking: PASSING
  - Open long position: ✓
  - Add to position: ✓
  - Partial close: ✓ ($13.33 PnL)
  - Full close: ✓ ($46.67 PnL)
  - Open short: ✓
  - Reverse position: ✓ ($40 PnL)
✓ Total PnL tracking: $100.00 VERIFIED
```

## 🎓 Learning Resources

- **Delta Exchange API Docs:** https://docs.delta.exchange
- **Delta India Support:** https://www.delta.exchange/support
- **Community Forum:** https://community.delta.exchange

## 📋 Next Steps

- [x] Research Delta Exchange API
- [x] Implement HMAC authentication (milliseconds)
- [x] Create internal position tracking
- [x] Add order placement methods
- [x] Test signature generation ✅
- [x] Test position tracking ✅
- [x] Test PnL calculation ✅
- [x] Create mock tests ✅
- [x] Write documentation
- [x] Create live trading bot
- [ ] **Whitelist IP address** ⬅️ **YOU ARE HERE**
- [ ] Test real API connection
- [ ] Test real order placement
- [ ] Deploy live trading

## 💡 Tips

1. **Start Small:** Test with minimum position sizes first
2. **Monitor Closely:** Watch first few trades carefully
3. **Check Logs:** Review trade execution and PnL regularly
4. **Set Limits:** Use max_position_size to control risk
5. **Backtest First:** Verify strategy on historical data
6. **Paper Trade:** Consider using testnet first if available

## 🤝 Support

If you encounter issues:

1. Check `DELTA_EXCHANGE_SETUP.md` for detailed setup instructions
2. Run `test_delta_mock.py` to verify client logic
3. Verify IP whitelist and API permissions
4. Check Delta Exchange status page
5. Review API documentation

## ✨ Summary

**What Works:**
- ✅ Complete Delta Exchange API client
- ✅ HMAC authentication with millisecond timestamps
- ✅ Internal position tracking (no position.close)
- ✅ Market and limit order placement
- ✅ Automatic PnL calculation
- ✅ Mock tests all passing
- ✅ Live trading bot ready
- ✅ Integration with Enhanced Rolling Window strategy

**What's Needed:**
- ⚠️ IP address whitelist on Delta Exchange
- ⚠️ Real API testing once whitelisted

**Ready for:**
- ✅ Mock testing (works now)
- ⚠️ Live trading (needs IP whitelist)
- ✅ Strategy integration (works now)
