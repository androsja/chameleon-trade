import unittest
from unittest.mock import MagicMock, patch
import sys
import os

# Ensure the src directory is in the import path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.execution.alpaca_executor import AlpacaExecutor

class TestAlpacaExecutor(unittest.TestCase):
    
    @patch('src.execution.alpaca_executor.TradingClient')
    def setUp(self, mock_trading_client):
        # Instantiate executor with mock TradingClient
        self.mock_client = mock_trading_client.return_value
        self.executor = AlpacaExecutor(daily_loss_limit_pct=0.02)
        
    def test_check_daily_loss_limit_normal(self):
        """Test daily loss limit check when loss is within threshold."""
        # 1% gain
        mock_account = MagicMock()
        mock_account.equity = 10100.0
        mock_account.last_equity = 10000.0
        self.mock_client.get_account.return_value = mock_account
        
        limit_breached = self.executor.check_daily_loss_limit()
        self.assertFalse(limit_breached)

    def test_check_daily_loss_limit_breach(self):
        """Test daily loss limit check when loss exceeds threshold (-3% loss, limit is -2%)."""
        # 3% loss
        mock_account = MagicMock()
        mock_account.equity = 9700.0
        mock_account.last_equity = 10000.0
        self.mock_client.get_account.return_value = mock_account
        
        limit_breached = self.executor.check_daily_loss_limit()
        self.assertTrue(limit_breached)

    def test_has_open_position_existing(self):
        """Test has_open_position returns True when position is already open."""
        mock_pos1 = MagicMock()
        mock_pos1.symbol = "AAPL"
        mock_pos2 = MagicMock()
        mock_pos2.symbol = "MSFT"
        self.mock_client.get_all_positions.return_value = [mock_pos1, mock_pos2]
        
        self.assertTrue(self.executor.has_open_position("AAPL"))
        self.assertTrue(self.executor.has_open_position("MSFT"))
        self.assertFalse(self.executor.has_open_position("TSLA"))

    def test_place_bracket_order_success(self):
        """Test bracket order is placed successfully when guardrails are satisfied."""
        # Setup mocks to pass all guardrails
        # 1. No loss limit breach
        mock_account = MagicMock()
        mock_account.equity = 10000.0
        mock_account.last_equity = 10000.0
        self.mock_client.get_account.return_value = mock_account
        
        # 2. No open positions for AAPL
        mock_pos = MagicMock()
        mock_pos.symbol = "MSFT"
        self.mock_client.get_all_positions.return_value = [mock_pos]
        
        # 3. Order submission response
        mock_order = MagicMock()
        mock_order.id = "order-1234"
        self.mock_client.submit_order.return_value = mock_order
        
        order = self.executor.place_bracket_order(
            symbol="AAPL",
            qty=10,
            stop_loss_price=170.0,
            take_profit_price=210.0
        )
        
        self.assertIsNotNone(order)
        self.assertEqual(order.id, "order-1234")
        self.mock_client.submit_order.assert_called_once()

    def test_place_bracket_order_blocked_by_position(self):
        """Test bracket order is blocked when a position in that ticker already exists."""
        # Mocks
        mock_account = MagicMock()
        mock_account.equity = 10000.0
        mock_account.last_equity = 10000.0
        self.mock_client.get_account.return_value = mock_account
        
        # Open position in AAPL exists
        mock_pos = MagicMock()
        mock_pos.symbol = "AAPL"
        self.mock_client.get_all_positions.return_value = [mock_pos]
        
        order = self.executor.place_bracket_order(
            symbol="AAPL",
            qty=10,
            stop_loss_price=170.0,
            take_profit_price=210.0
        )
        
        self.assertIsNone(order)
        self.mock_client.submit_order.assert_not_called()

    def test_kill_switch(self):
        """Test that emergency kill switch cancels orders and liquidates positions."""
        self.mock_client.cancel_orders.return_value = [MagicMock(), MagicMock()]
        self.mock_client.close_all_positions.return_value = [MagicMock(), MagicMock(), MagicMock()]
        
        summary = self.executor.kill_switch()
        
        self.assertEqual(summary["canceled_orders"], 2)
        self.assertEqual(summary["closed_positions"], 3)
        self.mock_client.cancel_orders.assert_called_once()
        self.mock_client.close_all_positions.assert_called_once_with(cancel_orders=True)

if __name__ == "__main__":
    unittest.main()
