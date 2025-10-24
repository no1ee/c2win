"""
Portfolio and position management for trading simulation.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Position:
    """Represents a trading position."""
    type: str  # 'long' or 'short'
    size: float  # Quantity
    entry_price: float
    entry_time: datetime
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

    def unrealized_pnl(self, current_price: float) -> float:
        """Calculate unrealized P&L."""
        if self.type == 'long':
            return (current_price - self.entry_price) * self.size
        else:  # short
            return (self.entry_price - current_price) * self.size

    def unrealized_pnl_pct(self, current_price: float) -> float:
        """Calculate unrealized P&L percentage."""
        pnl = self.unrealized_pnl(current_price)
        capital = self.entry_price * self.size
        return (pnl / capital) * 100 if capital != 0 else 0


@dataclass
class Trade:
    """Represents a completed trade."""
    type: str
    size: float
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    pnl: float
    pnl_pct: float
    commission: float


class Portfolio:
    """Manages trading portfolio with positions and P&L tracking."""

    def __init__(
        self,
        initial_balance: float = 10000.0,
        commission_rate: float = 0.001,  # 0.1%
        leverage: float = 1.0
    ):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.commission_rate = commission_rate
        self.leverage = leverage

        self.positions: List[Position] = []
        self.trade_history: List[Trade] = []

        # Performance tracking
        self.equity_curve: List[float] = [initial_balance]
        self.balance_history: List[float] = [initial_balance]

        # Statistics
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_commission = 0.0

    @property
    def total_position_size(self) -> float:
        """Total size of all positions."""
        return sum(p.size for p in self.positions)

    @property
    def long_position_size(self) -> float:
        """Total size of long positions."""
        return sum(p.size for p in self.positions if p.type == 'long')

    @property
    def short_position_size(self) -> float:
        """Total size of short positions."""
        return sum(p.size for p in self.positions if p.type == 'short')

    @property
    def net_position(self) -> float:
        """Net position (long - short)."""
        return self.long_position_size - self.short_position_size

    def unrealized_pnl(self, current_price: float) -> float:
        """Total unrealized P&L across all positions."""
        return sum(p.unrealized_pnl(current_price) for p in self.positions)

    def equity(self, current_price: float) -> float:
        """Current equity (balance + unrealized P&L)."""
        return self.balance + self.unrealized_pnl(current_price)

    def available_capital(self, current_price: float) -> float:
        """Capital available for new trades."""
        # Account for margin used by existing positions
        margin_used = sum(p.size * p.entry_price / self.leverage for p in self.positions)
        return self.equity(current_price) - margin_used

    def can_open_position(
        self,
        position_type: str,
        size: float,
        price: float
    ) -> bool:
        """Check if we have enough capital to open a position."""
        required_capital = (size * price) / self.leverage
        commission = size * price * self.commission_rate
        return self.available_capital(price) >= (required_capital + commission)

    def open_position(
        self,
        position_type: str,
        size: float,
        price: float,
        timestamp: datetime
    ) -> bool:
        """
        Open a new position.

        Args:
            position_type: 'long' or 'short'
            size: Position size (quantity)
            price: Entry price
            timestamp: Entry timestamp

        Returns:
            True if position opened successfully
        """
        if size <= 0:
            return False

        if not self.can_open_position(position_type, size, price):
            return False

        # Calculate commission
        commission = size * price * self.commission_rate
        self.balance -= commission
        self.total_commission += commission

        # Create position
        position = Position(
            type=position_type,
            size=size,
            entry_price=price,
            entry_time=timestamp
        )

        self.positions.append(position)
        return True

    def close_position(
        self,
        position_idx: int,
        close_price: float,
        timestamp: datetime,
        size: Optional[float] = None
    ) -> Optional[Trade]:
        """
        Close a position (fully or partially).

        Args:
            position_idx: Index of position to close
            close_price: Exit price
            timestamp: Exit timestamp
            size: Size to close (None = close entire position)

        Returns:
            Trade object if successful, None otherwise
        """
        if position_idx >= len(self.positions):
            return None

        position = self.positions[position_idx]

        # Determine close size
        if size is None or size >= position.size:
            close_size = position.size
            full_close = True
        else:
            close_size = size
            full_close = False

        # Calculate P&L
        if position.type == 'long':
            pnl = (close_price - position.entry_price) * close_size
        else:  # short
            pnl = (position.entry_price - close_price) * close_size

        # Calculate commission
        commission = close_size * close_price * self.commission_rate
        net_pnl = pnl - commission

        # Update balance
        self.balance += net_pnl + (close_size * position.entry_price)
        self.total_commission += commission

        # Calculate P&L percentage
        capital = position.entry_price * close_size
        pnl_pct = (pnl / capital) * 100 if capital != 0 else 0

        # Create trade record
        trade = Trade(
            type=position.type,
            size=close_size,
            entry_price=position.entry_price,
            exit_price=close_price,
            entry_time=position.entry_time,
            exit_time=timestamp,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            commission=commission
        )

        self.trade_history.append(trade)
        self.total_trades += 1

        if net_pnl > 0:
            self.winning_trades += 1
        elif net_pnl < 0:
            self.losing_trades += 1

        # Update or remove position
        if full_close:
            self.positions.pop(position_idx)
        else:
            position.size -= close_size

        return trade

    def close_all_positions(
        self,
        price: float,
        timestamp: datetime
    ) -> List[Trade]:
        """Close all open positions."""
        trades = []
        while self.positions:
            trade = self.close_position(0, price, timestamp)
            if trade:
                trades.append(trade)
        return trades

    def update(self, current_price: float):
        """Update portfolio state."""
        equity = self.equity(current_price)
        self.equity_curve.append(equity)
        self.balance_history.append(self.balance)

    def get_performance_metrics(self) -> Dict:
        """Calculate comprehensive performance metrics."""
        if not self.trade_history:
            return {
                'total_return': 0.0,
                'total_return_pct': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'max_drawdown_pct': 0.0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'avg_win': 0.0,
                'avg_loss': 0.0,
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'total_commission': self.total_commission
            }

        # Basic returns
        total_return = self.equity_curve[-1] - self.initial_balance
        total_return_pct = (total_return / self.initial_balance) * 100

        # Drawdown calculation
        equity_array = np.array(self.equity_curve)
        running_max = np.maximum.accumulate(equity_array)
        drawdown = running_max - equity_array
        max_drawdown = np.max(drawdown)
        max_drawdown_pct = (max_drawdown / np.max(running_max)) * 100 if np.max(running_max) > 0 else 0

        # Sharpe ratio (assuming daily returns)
        returns = np.diff(equity_array) / equity_array[:-1]
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if len(returns) > 0 and np.std(returns) > 0 else 0

        # Win/loss statistics
        wins = [t.pnl for t in self.trade_history if t.pnl > 0]
        losses = [abs(t.pnl) for t in self.trade_history if t.pnl < 0]

        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        win_rate = (self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0

        total_wins = sum(wins)
        total_losses = sum(losses)
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')

        return {
            'total_return': total_return,
            'total_return_pct': total_return_pct,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'total_commission': self.total_commission
        }

    def reset(self):
        """Reset portfolio to initial state."""
        self.balance = self.initial_balance
        self.positions = []
        self.trade_history = []
        self.equity_curve = [self.initial_balance]
        self.balance_history = [self.initial_balance]
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_commission = 0.0
