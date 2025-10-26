# Quick Start Guide

Get up and running in 5 minutes!

## For Your Own Device

### Step 1: Clone Repository
```bash
git clone https://github.com/no1ee/c2win.git
cd c2win
```

### Step 2: Install Dependencies

**Minimal Install** (Recommended - Delta Exchange trading only):
```bash
pip install -r requirements-minimal.txt
```

**Full Install** (All features including neural networks):
```bash
pip install -r requirements.txt
```

### Step 3: Test Installation
```bash
python3 test_delta_mock.py
```

**Expected output:**
```
✓ HMAC signature generation: PASSING
✓ PnL calculation: PASSING
✓ Position tracking: PASSING
Total PnL: $100.00 VERIFIED
```

### Step 4: Configure API Keys
```bash
# Copy template
cp .env.example .env

# Edit with your credentials
nano .env
```

Add your Delta Exchange API keys:
```
DELTA_API_KEY=your_key_here
DELTA_API_SECRET=your_secret_here
```

### Step 5: Whitelist IP on Delta Exchange

1. Get your IP: `curl ifconfig.me`
2. Go to https://www.delta.exchange/app/account/api
3. Add your IP to whitelist
4. Enable trading permissions

### Step 6: Test Connection
```bash
python3 test_delta_connection.py
```

**Expected:**
```
✓ Client initialization: SUCCESS
✓ EVAAUSD discovery: SUCCESS
✓ Authentication: SUCCESS
```

### Step 7: Start Trading
```bash
python3 delta_live_trading_bot.py
```

---

## What You Get

✅ **Delta Exchange API Client** - Full HMAC authentication
✅ **Enhanced Rolling Window Strategy** - ML-powered trading (158% return in backtests)
✅ **Internal Position Tracking** - No exchange position methods needed
✅ **Live Trading Bot** - Automated execution
✅ **Complete Test Suite** - Verify everything works

---

## File Structure

```
c2win/
├── requirements.txt              # Full installation
├── requirements-minimal.txt      # Minimal installation ⭐
├── .env.example                  # API key template
├── INSTALL.md                    # Detailed guide
├── QUICKSTART.md                 # This file
│
├── test_delta_mock.py            # Test without API ⭐
├── test_delta_connection.py      # Test API connection
├── test_delta_trading.py         # Test real trades
│
├── delta_live_trading_bot.py     # Live trading bot ⭐
│
└── src/exchange/delta_client.py  # API client
```

---

## Installation Sizes

| Package | Size | Features |
|---------|------|----------|
| **Minimal** | ~200MB | Delta trading bot, ML strategy |
| **Full** | ~2GB | + Neural networks, deep learning |

---

## Troubleshooting

### Tests fail immediately
```bash
# Make sure you're in the right directory
cd c2win

# Verify Python version
python3 --version  # Should be 3.11+

# Reinstall dependencies
pip install -r requirements-minimal.txt
```

### 403 Forbidden error
- Whitelist your IP on Delta Exchange
- Check API keys are correct
- Verify API permissions enabled

### Module not found
```bash
# Install missing package
pip install <package-name>

# Or reinstall all
pip install -r requirements-minimal.txt
```

---

## Next Steps

📖 **Detailed Guide:** See [INSTALL.md](INSTALL.md)
🔧 **Delta Setup:** See [DELTA_EXCHANGE_SETUP.md](DELTA_EXCHANGE_SETUP.md)
📚 **Integration:** See [README_DELTA_INTEGRATION.md](README_DELTA_INTEGRATION.md)

---

## Support

- **Issues:** Check GitHub issues
- **Delta Support:** https://www.delta.exchange/support
- **Documentation:** All `.md` files in repo

---

**Ready to trade!** 🚀
