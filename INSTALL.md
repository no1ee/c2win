# Installation Guide

Complete guide for setting up the Neural Trading Simulation + Delta Exchange integration on your own device.

## Table of Contents
1. [System Requirements](#system-requirements)
2. [Quick Start](#quick-start)
3. [Detailed Installation](#detailed-installation)
4. [Configuration](#configuration)
5. [Verification](#verification)
6. [Troubleshooting](#troubleshooting)

---

## System Requirements

- **Python:** 3.11 or higher
- **OS:** Linux, macOS, or Windows
- **RAM:** 4GB minimum, 8GB recommended
- **Disk Space:** 2GB free space
- **Network:** Stable internet connection

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/no1ee/c2win.git
cd c2win
```

### 2. Install Dependencies

**Option A: Full Installation (All Features)**
```bash
pip install -r requirements.txt
```

**Option B: Minimal Installation (Delta Exchange Only)**
```bash
pip install -r requirements-minimal.txt
```

### 3. Configure API Keys

```bash
# Copy example environment file
cp .env.example .env

# Edit with your credentials
nano .env  # or use any text editor
```

### 4. Verify Installation

```bash
# Run mock tests (no API needed)
python3 test_delta_mock.py
```

**Expected Output:**
```
✓ ALL MOCK TESTS PASSED
✓ HMAC signature generation: PASSING
✓ PnL calculation: PASSING
✓ Position tracking: PASSING
```

---

## Detailed Installation

### Step 1: Install Python 3.11+

#### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip
```

#### macOS
```bash
brew install python@3.11
```

#### Windows
Download from [python.org](https://www.python.org/downloads/)

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python3.11 -m venv venv

# Activate it
source venv/bin/activate  # Linux/macOS
# OR
venv\Scripts\activate     # Windows
```

### Step 3: Clone Repository

```bash
# Clone via HTTPS
git clone https://github.com/no1ee/c2win.git
cd c2win

# OR clone via SSH
git clone git@github.com:no1ee/c2win.git
cd c2win
```

### Step 4: Install Dependencies

#### Option A: Full Installation

Includes all features (neural networks, deep learning, full backtesting):

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** This may take 5-10 minutes depending on your connection.

#### Option B: Minimal Installation

Only for Delta Exchange trading bot (faster, smaller):

```bash
pip install --upgrade pip
pip install -r requirements-minimal.txt
```

**Packages included:**
- numpy, pandas (data processing)
- scikit-learn, xgboost (ML models)
- requests (API client)
- yfinance (market data)
- ta (technical indicators)
- gymnasium (trading environment)

### Step 5: Install TA-Lib (Optional)

TA-Lib is optional but provides faster technical indicators.

#### Linux
```bash
# Install dependencies
sudo apt-get install build-essential wget

# Download and install TA-Lib
cd /tmp
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz
cd ta-lib/
./configure --prefix=/usr
make
sudo make install

# Install Python wrapper
pip install TA-Lib
```

#### macOS
```bash
brew install ta-lib
pip install TA-Lib
```

#### Windows
Download pre-built wheel from [here](https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib)

---

## Configuration

### 1. Delta Exchange API Keys

#### Get Your API Keys
1. Log in to [Delta Exchange](https://www.delta.exchange)
2. Go to: **Account → API Settings**
3. Create new API key with permissions:
   - ✅ Read balance
   - ✅ Place orders
   - ✅ Cancel orders
   - ✅ Read positions

#### Whitelist Your IP
1. Get your public IP:
   ```bash
   curl ifconfig.me
   ```
2. Add this IP to the API whitelist on Delta Exchange
3. **Important:** If using VPS/server, whitelist that IP

### 2. Configure Environment Variables

```bash
# Copy example file
cp .env.example .env

# Edit with your details
nano .env
```

**Edit `.env` file:**
```bash
DELTA_API_KEY=your_actual_api_key_here
DELTA_API_SECRET=your_actual_api_secret_here
DELTA_BASE_URL=https://api.india.delta.exchange

TRADING_SYMBOL=EVAAUSD
BASE_POSITION_SIZE=100
MAX_POSITION_SIZE=1000
UPDATE_INTERVAL_MINUTES=5
```

### 3. Update Code to Use Environment Variables (Optional)

Edit `delta_live_trading_bot.py`:

```python
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv('DELTA_API_KEY')
API_SECRET = os.getenv('DELTA_API_SECRET')
```

---

## Verification

### Test 1: Mock Tests (No API Required)

```bash
python3 test_delta_mock.py
```

**Expected:**
```
✓ HMAC signature generation: PASSING
✓ PnL calculation: PASSING
✓ Position tracking: PASSING
Total PnL: $100.00 VERIFIED
```

### Test 2: API Connection (Requires IP Whitelist)

```bash
python3 test_delta_connection.py
```

**Expected:**
```
✓ Client initialization: SUCCESS
✓ EVAAUSD discovery: SUCCESS
✓ Authentication: SUCCESS
```

**If you get 403 errors:**
- Verify IP is whitelisted
- Check API keys are correct
- Ensure API permissions are enabled

### Test 3: Strategy Backtest

```bash
python3 test_enhanced_rolling.py
```

**Expected:**
```
Enhanced Rolling Window: 158.04% return
Simple RSI: 60.90% return
✓ Enhanced strategy wins!
```

---

## Directory Structure

```
c2win/
├── src/
│   ├── analysis/              # Trading strategies
│   │   ├── enhanced_rolling_tracer.py
│   │   └── backward_tracer.py
│   ├── environment/           # Trading environment
│   │   ├── trading_env.py
│   │   └── data_loader.py
│   └── exchange/              # Exchange integrations
│       └── delta_client.py    # Delta Exchange API
│
├── test_delta_mock.py         # Mock tests
├── test_delta_connection.py   # Connection tests
├── test_delta_trading.py      # Trading tests
├── delta_live_trading_bot.py  # Live trading bot
│
├── requirements.txt           # Full dependencies
├── requirements-minimal.txt   # Minimal dependencies
├── .env.example              # Environment template
├── .env                      # Your credentials (not in git)
│
├── INSTALL.md                # This file
├── DELTA_EXCHANGE_SETUP.md   # Delta Exchange guide
└── README_DELTA_INTEGRATION.md
```

---

## Troubleshooting

### Issue: `pip install` fails

**Solution:**
```bash
# Upgrade pip
pip install --upgrade pip

# Try with --user flag
pip install --user -r requirements.txt

# Or use conda
conda install --file requirements.txt
```

### Issue: `ModuleNotFoundError`

**Solution:**
```bash
# Verify you're in the virtual environment
which python  # Should show venv path

# Reinstall dependencies
pip install -r requirements.txt
```

### Issue: `403 Forbidden` when testing API

**Solution:**
1. Verify IP whitelist on Delta Exchange
2. Check API key is correct
3. Ensure API permissions are enabled
4. Wait 5 minutes after whitelisting

### Issue: `ImportError: ta-lib`

TA-Lib is optional. Either:

**Option 1:** Install TA-Lib (see Step 5 above)

**Option 2:** Remove from requirements:
```bash
pip uninstall ta-lib
```

The code will fall back to the `ta` library.

### Issue: Tests fail with network errors

**Solution:**
```bash
# Test internet connection
curl https://api.india.delta.exchange/v2/products

# If blocked, check firewall
sudo ufw allow 443/tcp
```

### Issue: `PermissionError` when installing

**Solution:**
```bash
# Use --user flag
pip install --user -r requirements.txt

# Or use sudo (not recommended)
sudo pip install -r requirements.txt
```

---

## Running on Different Platforms

### Linux (Ubuntu/Debian)

```bash
# Full setup
sudo apt update
sudo apt install python3.11 python3.11-venv git
git clone https://github.com/no1ee/c2win.git
cd c2win
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements-minimal.txt
python3 test_delta_mock.py
```

### macOS

```bash
# Install Homebrew if needed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Setup
brew install python@3.11 git
git clone https://github.com/no1ee/c2win.git
cd c2win
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements-minimal.txt
python3 test_delta_mock.py
```

### Windows

```powershell
# Download Python 3.11 from python.org
# Install Git from git-scm.com

# Setup
git clone https://github.com/no1ee/c2win.git
cd c2win
python -m venv venv
venv\Scripts\activate
pip install -r requirements-minimal.txt
python test_delta_mock.py
```

### VPS/Server (Production)

```bash
# Example: DigitalOcean, AWS, Linode
ssh user@your-server-ip

# Install dependencies
sudo apt update
sudo apt install python3.11 python3.11-venv git -y

# Clone and setup
git clone https://github.com/no1ee/c2win.git
cd c2win
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements-minimal.txt

# Configure
cp .env.example .env
nano .env  # Add your API keys

# Test
python3 test_delta_connection.py

# Run in background
nohup python3 delta_live_trading_bot.py > trading.log 2>&1 &

# Or use screen/tmux
screen -S trading
python3 delta_live_trading_bot.py
# Ctrl+A, D to detach
```

---

## Next Steps

After successful installation:

1. ✅ **Verify tests pass:** `python3 test_delta_mock.py`
2. ⚠️ **Whitelist IP** on Delta Exchange
3. ✅ **Test connection:** `python3 test_delta_connection.py`
4. ✅ **Test small trade:** `python3 test_delta_trading.py`
5. 🚀 **Start trading bot:** `python3 delta_live_trading_bot.py`

---

## Security Checklist

Before running live:

- [ ] `.env` file is not committed to git
- [ ] API keys have minimal required permissions
- [ ] IP whitelist is configured correctly
- [ ] Tested with small position sizes first
- [ ] Set `MAX_POSITION_SIZE` appropriately
- [ ] Monitor first few trades manually
- [ ] Have stop-loss strategy in place

---

## Getting Help

- **Documentation:** See `DELTA_EXCHANGE_SETUP.md`
- **Issues:** Check GitHub issues
- **Delta Support:** https://www.delta.exchange/support

---

## Update Instructions

To update to latest version:

```bash
cd c2win
git pull origin main
pip install -r requirements.txt --upgrade
python3 test_delta_mock.py  # Verify
```

---

**Installation complete! Ready to trade.** 🚀
