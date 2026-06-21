import unittest
from unittest.mock import patch, MagicMock
import sys
import os

# Ensure the src directory is in the import path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.main import main

class TestMainEntryPoint(unittest.TestCase):

    @patch('src.main.run_historical_backtest')
    def test_main_calls_backtest(self, mock_backtest):
        """Test that the main CLI entry point dispatches to backtest mode by default."""
        test_args = ['main.py', '--mode', 'backtest', '--symbols', 'AAPL,NU', '--index', 'SPY']
        with patch.object(sys, 'argv', test_args):
            main()
            mock_backtest.assert_called_once_with(
                symbols=['AAPL', 'NU'],
                index_symbol='SPY',
                train_size=252,
                test_size=21,
                sentiment_file="",
                initial_capital=100000.0,
                start_date_str="",
                end_date_str="",
                max_positions=5
            )

    @patch('src.main.run_live_trading_cycle')
    def test_main_calls_live_trade(self, mock_trade):
        """Test that the main CLI entry point dispatches to live trading cycle mode."""
        test_args = ['main.py', '--mode', 'trade', '--symbols', 'PAYO', '--loss-limit', '0.05']
        with patch.object(sys, 'argv', test_args):
            main()
            mock_trade.assert_called_once_with(
                symbols=['PAYO'],
                index_symbol='SPY',
                train_size=252,
                loss_limit=0.05,
                sentiment_file=""
            )

if __name__ == "__main__":
    unittest.main()
