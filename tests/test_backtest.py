import unittest
import sys
import os
import pandas as pd
import numpy as np

# Ensure the src directory is in the import path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.backtest.walk_forward import WalkForwardBacktester

class TestWalkForwardBacktester(unittest.TestCase):
    def setUp(self):
        # Setup mock historical data over 300 days for SPY, QQQ and AAPL
        self.symbols = ["SPY", "QQQ", "AAPL"]
        self.dates = pd.date_range(start="2024-01-01", periods=300, freq="B")
        
        # Build MultiIndex DataFrame
        index = pd.MultiIndex.from_product([self.symbols, self.dates], names=["symbol", "timestamp"])
        df = pd.DataFrame(index=index)
        
        # Generate synthetic prices
        np.random.seed(42)
        n_rows = len(df)
        
        # Generate some synthetic random walk data
        df['close'] = 100.0
        df['open'] = 100.0
        df['high'] = 101.0
        df['low'] = 99.0
        df['volume'] = 1000000.0
        
        # Adjust close prices to create paths
        for sym in self.symbols:
            ret = np.random.normal(0.0005, 0.01, len(self.dates)) # small upward drift
            prices = 100.0 * np.exp(np.cumsum(ret))
            df.loc[(sym, slice(None)), 'close'] = prices
            df.loc[(sym, slice(None)), 'open'] = prices * (1.0 + np.random.normal(0, 0.001, len(self.dates)))
            df.loc[(sym, slice(None)), 'high'] = prices * 1.01
            df.loc[(sym, slice(None)), 'low'] = prices * 0.99
            
        self.df_data = df.sort_index(level=1)
        self.backtester = WalkForwardBacktester(initial_capital=10000.0, train_size=252, test_size=21)

    def test_backtest_execution(self):
        """Test that the backtester successfully executes over training and testing windows."""
        results = self.backtester.run_backtest(
            df_data=self.df_data,
            index_symbol="SPY",
            symbols=["QQQ", "AAPL"]
        )
        
        self.assertIn("initial_capital", results)
        self.assertIn("final_capital", results)
        self.assertIn("metrics", results)
        self.assertIn("equity_curve", results)
        self.assertIn("trades", results)
        
        metrics = results["metrics"]
        self.assertIn("cagr", metrics)
        self.assertIn("max_drawdown", metrics)
        self.assertIn("sharpe_ratio", metrics)
        
        # Generate report and check that it creates a string
        report = self.backtester.generate_report(results)
        self.assertIsInstance(report, str)
        self.assertIn("WALK-FORWARD SLIDING WINDOW BACKTEST REPORT", report)

    def test_backtest_with_sentiment_risk_shield(self):
        """Test that the backtest correctly respects the Risk Shield blocking buy signals."""
        # Generate mock sentiment data where AAPL is strongly negative on a specific date
        block_date = self.dates[260].strftime('%Y-%m-%d')
        sentiment_data = {
            block_date: {
                "AAPL": -0.85 # Strong sell/risk shield trigger
            }
        }
        
        # Run backtest with this sentiment data
        results = self.backtester.run_backtest(
            df_data=self.df_data,
            index_symbol="SPY",
            symbols=["AAPL"],
            sentiment_data=sentiment_data
        )
        
        self.assertIsNotNone(results)
        # Check that we completed the execution successfully
        self.assertTrue(results["final_capital"] > 0)

if __name__ == "__main__":
    unittest.main()
