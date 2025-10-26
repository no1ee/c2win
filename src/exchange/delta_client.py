"""
Delta Exchange India API Client
Implements HMAC authentication with millisecond timestamps
Internal position tracking without using position.close method
"""

import hashlib
import hmac
import time
import requests
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Position:
    """Internal position tracking"""
    symbol: str
    side: str  # 'buy' or 'sell'
    size: float
    entry_price: float
    entry_time: datetime
    order_id: str

    @property
    def pnl(self) -> float:
        """Calculate unrealized PnL (requires current price)"""
        return 0.0  # To be updated with current price

    def update_pnl(self, current_price: float) -> float:
        """Update and return PnL based on current price"""
        if self.side == 'buy':
            return (current_price - self.entry_price) * self.size
        else:  # sell
            return (self.entry_price - current_price) * self.size


class DeltaExchangeClient:
    """
    Delta Exchange India API Client

    Features:
    - HMAC-SHA256 authentication with millisecond timestamps
    - Internal position tracking
    - Order placement only (no position.close method)
    - Automatic signature generation
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str = "https://api.india.delta.exchange",
        use_milliseconds: bool = True
    ):
        """
        Initialize Delta Exchange client.

        Args:
            api_key: Your API key
            api_secret: Your API secret
            base_url: API base URL (default: India production)
            use_milliseconds: Use millisecond timestamps (default: True)
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url.rstrip('/')
        self.use_milliseconds = use_milliseconds

        # Internal position tracking
        self.positions: Dict[str, Position] = {}
        self.closed_positions: List[Position] = []
        self.total_pnl = 0.0

        # Session for connection pooling
        self.session = requests.Session()

        print(f"✓ Delta Exchange client initialized")
        print(f"  Base URL: {self.base_url}")
        print(f"  Timestamp format: {'milliseconds' if use_milliseconds else 'seconds'}")

    def _get_timestamp(self) -> str:
        """Get current timestamp in required format."""
        if self.use_milliseconds:
            return str(int(time.time() * 1000))
        else:
            return str(int(time.time()))

    def _generate_signature(
        self,
        method: str,
        path: str,
        timestamp: str,
        query_string: str = "",
        body: str = ""
    ) -> str:
        """
        Generate HMAC-SHA256 signature.

        Signature = HMAC-SHA256(secret, method + timestamp + path + query_string + body)

        Args:
            method: HTTP method (GET, POST, etc.)
            path: Request path (e.g., '/v2/orders')
            timestamp: Timestamp string
            query_string: Query parameters (e.g., '?product_id=1')
            body: Request body as JSON string

        Returns:
            Hex-encoded signature
        """
        message = method + timestamp + path + query_string + body
        signature = hmac.new(
            self.api_secret.encode('utf-8'),
            message.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        return signature

    def _make_request(
        self,
        method: str,
        path: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None
    ) -> Dict:
        """
        Make authenticated API request.

        Args:
            method: HTTP method
            path: API endpoint path
            params: Query parameters
            data: Request body data

        Returns:
            Response JSON as dictionary
        """
        timestamp = self._get_timestamp()

        # Build query string
        query_string = ""
        if params:
            query_string = "?" + "&".join(f"{k}={v}" for k, v in params.items())

        # Build request body
        body = ""
        if data:
            body = json.dumps(data, separators=(',', ':'))

        # Generate signature
        signature = self._generate_signature(
            method=method.upper(),
            path=path,
            timestamp=timestamp,
            query_string=query_string,
            body=body
        )

        # Build headers
        headers = {
            'api-key': self.api_key,
            'timestamp': timestamp,
            'signature': signature,
            'User-Agent': 'delta-python-client',
            'Content-Type': 'application/json'
        }

        # Make request
        url = self.base_url + path + query_string

        try:
            if method.upper() == 'GET':
                response = self.session.get(url, headers=headers, timeout=10)
            elif method.upper() == 'POST':
                response = self.session.post(url, headers=headers, data=body, timeout=10)
            elif method.upper() == 'PUT':
                response = self.session.put(url, headers=headers, data=body, timeout=10)
            elif method.upper() == 'DELETE':
                response = self.session.delete(url, headers=headers, timeout=10)
            else:
                raise ValueError(f"Unsupported HTTP method: {method}")

            # Check for errors
            response.raise_for_status()

            # Return JSON response
            return response.json()

        except requests.exceptions.RequestException as e:
            print(f"✗ API request failed: {e}")
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_data = e.response.json()
                    print(f"  Error details: {error_data}")
                except:
                    print(f"  Response text: {e.response.text}")
            raise

    # ============================================
    # Public API Methods (No authentication)
    # ============================================

    def get_products(self) -> List[Dict]:
        """Get list of all trading products."""
        response = self.session.get(f"{self.base_url}/v2/products")
        response.raise_for_status()
        result = response.json()
        return result.get('result', [])

    def get_product(self, symbol: str) -> Optional[Dict]:
        """
        Get product details by symbol.

        Args:
            symbol: Product symbol (e.g., 'EVAAUSD')

        Returns:
            Product details or None if not found
        """
        products = self.get_products()
        for product in products:
            if product.get('symbol') == symbol:
                return product
        return None

    def get_ticker(self, symbol: str) -> Dict:
        """
        Get current ticker data for a symbol.

        Args:
            symbol: Product symbol

        Returns:
            Ticker data including price, volume, etc.
        """
        product = self.get_product(symbol)
        if not product:
            raise ValueError(f"Product {symbol} not found")

        product_id = product['id']
        response = self.session.get(f"{self.base_url}/v2/products/{product_id}")
        response.raise_for_status()
        return response.json()

    # ============================================
    # Authenticated API Methods
    # ============================================

    def get_balance(self) -> Dict:
        """Get account balance."""
        return self._make_request('GET', '/v2/wallet/balances')

    def get_orders(self, product_id: Optional[int] = None, state: str = 'open') -> List[Dict]:
        """
        Get orders.

        Args:
            product_id: Filter by product ID (optional)
            state: Order state ('open', 'closed', 'all')

        Returns:
            List of orders
        """
        params = {'state': state}
        if product_id:
            params['product_id'] = product_id

        response = self._make_request('GET', '/v2/orders', params=params)
        return response.get('result', [])

    def place_market_order(
        self,
        symbol: str,
        side: str,
        size: float
    ) -> Dict:
        """
        Place a market order.

        Args:
            symbol: Product symbol (e.g., 'EVAAUSD')
            side: 'buy' or 'sell'
            size: Order size

        Returns:
            Order response
        """
        # Get product ID
        product = self.get_product(symbol)
        if not product:
            raise ValueError(f"Product {symbol} not found")

        product_id = product['id']

        # Place order
        order_data = {
            'product_id': product_id,
            'size': size,
            'side': side,
            'order_type': 'market_order',
            'time_in_force': 'ioc'  # Immediate or cancel
        }

        response = self._make_request('POST', '/v2/orders', data=order_data)

        # Track position internally
        if response.get('success'):
            order_result = response.get('result', {})
            self._update_internal_position(
                symbol=symbol,
                side=side,
                size=size,
                price=order_result.get('average_fill_price', 0),
                order_id=str(order_result.get('id', ''))
            )

        return response

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        size: float,
        limit_price: float,
        time_in_force: str = 'gtc'
    ) -> Dict:
        """
        Place a limit order.

        Args:
            symbol: Product symbol
            side: 'buy' or 'sell'
            size: Order size
            limit_price: Limit price
            time_in_force: 'gtc' (good till cancel), 'ioc' (immediate or cancel), 'fok' (fill or kill)

        Returns:
            Order response
        """
        # Get product ID
        product = self.get_product(symbol)
        if not product:
            raise ValueError(f"Product {symbol} not found")

        product_id = product['id']

        # Place order
        order_data = {
            'product_id': product_id,
            'size': size,
            'side': side,
            'order_type': 'limit_order',
            'limit_price': str(limit_price),
            'time_in_force': time_in_force
        }

        response = self._make_request('POST', '/v2/orders', data=order_data)

        # For limit orders, only track if filled immediately
        if response.get('success'):
            order_result = response.get('result', {})
            if order_result.get('state') == 'filled':
                self._update_internal_position(
                    symbol=symbol,
                    side=side,
                    size=size,
                    price=order_result.get('average_fill_price', limit_price),
                    order_id=str(order_result.get('id', ''))
                )

        return response

    def cancel_order(self, order_id: int) -> Dict:
        """
        Cancel an order.

        Args:
            order_id: Order ID to cancel

        Returns:
            Cancellation response
        """
        return self._make_request('DELETE', f'/v2/orders/{order_id}')

    def cancel_all_orders(self, product_id: Optional[int] = None) -> Dict:
        """
        Cancel all orders.

        Args:
            product_id: Cancel only orders for this product (optional)

        Returns:
            Cancellation response
        """
        params = {}
        if product_id:
            params['product_id'] = product_id

        return self._make_request('DELETE', '/v2/orders/all', params=params)

    # ============================================
    # Internal Position Tracking
    # ============================================

    def _update_internal_position(
        self,
        symbol: str,
        side: str,
        size: float,
        price: float,
        order_id: str
    ):
        """
        Update internal position tracking.

        This method handles position logic without using exchange's position.close().
        It manually tracks buys and sells to calculate net position.

        Args:
            symbol: Product symbol
            side: 'buy' or 'sell'
            size: Order size
            price: Execution price
            order_id: Order ID
        """
        current_pos = self.positions.get(symbol)

        if current_pos is None:
            # New position
            self.positions[symbol] = Position(
                symbol=symbol,
                side=side,
                size=size,
                entry_price=price,
                entry_time=datetime.now(),
                order_id=order_id
            )
            print(f"✓ Opened {side} position: {size} {symbol} @ {price}")

        else:
            # Existing position - check if closing or adding
            if current_pos.side != side:
                # Closing position (opposite side)
                if size >= current_pos.size:
                    # Fully closing
                    pnl = current_pos.update_pnl(price)
                    self.total_pnl += pnl
                    self.closed_positions.append(current_pos)
                    del self.positions[symbol]
                    print(f"✓ Closed {current_pos.side} position: {current_pos.size} {symbol}")
                    print(f"  PnL: ${pnl:.2f} (Total: ${self.total_pnl:.2f})")

                    # If size > current_pos.size, open new position in opposite direction
                    if size > current_pos.size:
                        remaining_size = size - current_pos.size
                        self.positions[symbol] = Position(
                            symbol=symbol,
                            side=side,
                            size=remaining_size,
                            entry_price=price,
                            entry_time=datetime.now(),
                            order_id=order_id
                        )
                        print(f"✓ Opened new {side} position: {remaining_size} {symbol} @ {price}")
                else:
                    # Partially closing
                    current_pos.size -= size
                    partial_pnl = size * (price - current_pos.entry_price) if current_pos.side == 'buy' else size * (current_pos.entry_price - price)
                    self.total_pnl += partial_pnl
                    print(f"✓ Partially closed {current_pos.side} position: -{size} {symbol}")
                    print(f"  Partial PnL: ${partial_pnl:.2f} (Remaining size: {current_pos.size})")
            else:
                # Adding to position (same side) - average entry price
                total_cost = (current_pos.size * current_pos.entry_price) + (size * price)
                current_pos.size += size
                current_pos.entry_price = total_cost / current_pos.size
                print(f"✓ Added to {side} position: +{size} {symbol} (Total: {current_pos.size} @ avg {current_pos.entry_price:.2f})")

    def get_position(self, symbol: str) -> Optional[Position]:
        """
        Get current position for a symbol.

        Args:
            symbol: Product symbol

        Returns:
            Position object or None if no position
        """
        return self.positions.get(symbol)

    def get_all_positions(self) -> Dict[str, Position]:
        """Get all current positions."""
        return self.positions.copy()

    def get_position_summary(self) -> Dict:
        """
        Get summary of all positions and PnL.

        Returns:
            Dictionary with position summary
        """
        return {
            'open_positions': len(self.positions),
            'symbols': list(self.positions.keys()),
            'closed_trades': len(self.closed_positions),
            'total_realized_pnl': self.total_pnl,
            'positions': {
                symbol: {
                    'side': pos.side,
                    'size': pos.size,
                    'entry_price': pos.entry_price,
                    'entry_time': pos.entry_time.isoformat()
                }
                for symbol, pos in self.positions.items()
            }
        }

    def close_position_manually(
        self,
        symbol: str,
        close_price: Optional[float] = None
    ) -> Dict:
        """
        Close position by placing an opposite market order.

        This does NOT use the exchange's position.close() method.
        Instead, it places a market order in the opposite direction.

        Args:
            symbol: Product symbol
            close_price: Use limit order at this price (optional, default: market order)

        Returns:
            Order response
        """
        position = self.positions.get(symbol)
        if not position:
            raise ValueError(f"No open position for {symbol}")

        # Place opposite order
        opposite_side = 'sell' if position.side == 'buy' else 'buy'

        if close_price:
            return self.place_limit_order(
                symbol=symbol,
                side=opposite_side,
                size=position.size,
                limit_price=close_price
            )
        else:
            return self.place_market_order(
                symbol=symbol,
                side=opposite_side,
                size=position.size
            )
