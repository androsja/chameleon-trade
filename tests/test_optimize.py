import unittest
from unittest.mock import patch, MagicMock
import sys
import os
import pandas as pd
import numpy as np

# Ensure the src directory is in the import path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.backtest.optimize import run_parameter_optimization

class TestParameterOptimization(unittest.TestCase):
    def setUp(self):
        # Generate mock historical data for SPY, AAPL, NU, PAYO
        self.symbols = ["SPY", "AAPL", "NU", "PAYO"]
        self.dates = pd.date_range(start="2024-01-01", periods=320, freq="B")
        
        index = pd.MultiIndex.from_product([self.symbols, self.dates], names=["symbol", "timestamp"])
        df = pd.DataFrame(index=index)
        
        np.random.seed(42)
        df['close'] = 100.0
        df['open'] = 100.0
        df['high'] = 101.0
        df['low'] = 99.0
        df['volume'] = 1000000.0
        
        for sym in self.symbols:
            ret = np.random.normal(0.0005, 0.01, len(self.dates))
            prices = 100.0 * np.exp(np.cumsum(ret))
            df.loc[(sym, slice(None)), 'close'] = prices
            df.loc[(sym, slice(None)), 'open'] = prices * (1.0 + np.random.normal(0, 0.001, len(self.dates)))
            df.loc[(sym, slice(None)), 'high'] = prices * 1.01
            df.loc[(sym, slice(None)), 'low'] = prices * 0.99
            
        self.df_mock = df.sort_index(level=1)

    @patch('src.backtest.optimize.AlpacaDataIngestor')
    def test_run_parameter_optimization_executes(self, mock_ingestor_class):
        """Test that run_parameter_optimization runs through all configurations using mock data."""
        # Setup mock ingestor instance and get_daily_historical_data return value
        mock_ingestor_inst = mock_ingestor_class.return_value
        mock_ingestor_inst.get_daily_historical_data.return_value = self.df_mock
        
        # We patch standard output or run optimization script directly
        try:
            run_parameter_optimization(
                symbols=["AAPL", "NU", "PAYO"],
                index_symbol="SPY"
            )
            success = True
        except Exception as e:
            print(f"Optimization script crashed: {e}")
            success = False
            
        self.assertTrue(success)
        
        # Verify optimization CSV file was created in tmp
        tmp_csv = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tmp", "optimization_results.csv"))
        self.assertTrue(os.path.exists(tmp_csv))

if __name__ == "__main__":
    unittest.main()
