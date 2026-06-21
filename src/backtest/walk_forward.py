import os
import logging
from datetime import datetime
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from sklearn.model_selection import TimeSeriesSplit

from src.models.regime_ml import RegimeClassifier
from src.strategy.momentum import MomentumStrategy
from src.strategy.reversion import MeanReversionStrategy
from src.strategy.risk import RiskManager
from src.nlp.sentiment import NewsSentimentAnalyzer

logger = logging.getLogger(__name__)

class WalkForwardBacktester:
    """
    Module 4: Walk-Forward Validation (Rigorous Backtesting).
    Implements a sliding window walk-forward backtest framework to evaluate
    the machine learning regime classifier and multi-strategy logic on historical data.
    """
    def __init__(self, 
                 initial_capital: float = 100000.0, 
                 train_size: int = 252, 
                 test_size: int = 21,
                 ema_fast: int = 9,
                 ema_slow: int = 21,
                 rsi_limit: float = 65,
                 rsi_period: int = 14,
                 rsi_oversold: float = 35,
                 sl_multiplier: float = 2.0,
                 tp_multiplier: float = 3.0,
                 max_positions: int = 5):
        self.initial_capital = initial_capital
        self.train_size = train_size
        self.test_size = test_size
        self.max_positions = max_positions
        
        # Initialize components with passed configuration parameters
        self.regime_classifier = RegimeClassifier()
        self.momentum_strat = MomentumStrategy(ema_fast=ema_fast, ema_slow=ema_slow, rsi_limit=rsi_limit)
        self.reversion_strat = MeanReversionStrategy(rsi_period=rsi_period, rsi_oversold=rsi_oversold)
        self.risk_manager = RiskManager(sl_multiplier=sl_multiplier, tp_multiplier=tp_multiplier)
        self.sentiment_analyzer = NewsSentimentAnalyzer(use_llm=False)

    def run_backtest(self, 
                     df_data: pd.DataFrame, 
                     index_symbol: str = "SPY", 
                     symbols: Optional[List[str]] = None, 
                     sentiment_data: Optional[Dict[str, Dict[str, float]]] = None) -> Dict[str, Any]:
        """
        Executes the walk-forward sliding window backtest.
        
        :param df_data: MultiIndex DataFrame (symbol, timestamp) of historical prices.
        :param index_symbol: The index symbol used to train the regime classifier (default 'SPY').
        :param symbols: List of target symbols to trade. If None, uses all symbols in df_data.
        :param sentiment_data: Optional dict mapping date strings 'YYYY-MM-DD' to {ticker: score}.
        :return: Dict containing backtest metrics and results.
        """
        if df_data.empty:
            raise ValueError("Historical data DataFrame is empty.")
            
        # Process MultiIndex DataFrame to clean pivoted DataFrames
        if isinstance(df_data.index, pd.MultiIndex):
            unique_dates = df_data.index.levels[1].unique()
            unique_symbols = df_data.index.levels[0].unique()
            
            close_prices = pd.DataFrame(index=unique_dates)
            high_prices = pd.DataFrame(index=unique_dates)
            low_prices = pd.DataFrame(index=unique_dates)
            open_prices = pd.DataFrame(index=unique_dates)
            volume_prices = pd.DataFrame(index=unique_dates)
            
            for sym in unique_symbols:
                sym_data = df_data.xs(sym, level=0)
                if 'close' in sym_data.columns:
                    close_prices[sym] = sym_data['close']
                if 'high' in sym_data.columns:
                    high_prices[sym] = sym_data['high']
                if 'low' in sym_data.columns:
                    low_prices[sym] = sym_data['low']
                if 'open' in sym_data.columns:
                    open_prices[sym] = sym_data['open']
                if 'volume' in sym_data.columns:
                    volume_prices[sym] = sym_data['volume']
        else:
            raise ValueError("Historical data must be a pandas MultiIndex DataFrame with levels (symbol, timestamp).")

        # Resolve symbols to trade
        if not symbols:
            symbols = list(close_prices.columns)
            # Remove index symbol from trade list to avoid trading the training index directly unless desired
            if index_symbol in symbols and len(symbols) > 1:
                symbols.remove(index_symbol)
                
        # Ensure index symbol exists in data
        if index_symbol not in close_prices.columns:
            raise ValueError(f"Index symbol '{index_symbol}' not found in historical data.")
            
        timestamps = close_prices.index
        n_days = len(timestamps)
        
        min_required_days = self.train_size + 2 * self.test_size
        if n_days < min_required_days:
            raise ValueError(f"Not enough data days ({n_days}) for train_size ({self.train_size}) and test_size ({self.test_size}). "
                             f"Need at least {min_required_days} days to construct a valid TimeSeriesSplit with n_splits >= 2.")

        # Define TimeSeriesSplit splits
        n_splits = int((n_days - self.train_size) / self.test_size)
        if n_splits < 2:
            n_splits = 2
            
        tscv = TimeSeriesSplit(n_splits=n_splits, max_train_size=self.train_size, test_size=self.test_size)
        
        # Portfolio state tracking
        cash = self.initial_capital
        # Dict mapping ticker -> {shares, entry_price, stop_loss, take_profit, date_entered}
        positions: Dict[str, Dict[str, Any]] = {}
        
        # Equity curve log: dict mapping timestamp to portfolio value
        equity_curve: List[float] = [self.initial_capital] * self.train_size
        equity_timestamps: List[pd.Timestamp] = list(timestamps[:self.train_size])
        
        trade_log = []
        
        # Run Walk-Forward folds
        print(f"📊 Starting Walk-Forward Backtest. Total Folds: {n_splits}")
        for fold, (train_idx, test_idx) in enumerate(tscv.split(timestamps)):
            train_dates = timestamps[train_idx]
            test_dates = timestamps[test_idx]
            
            print(f"  ➜ Fold {fold + 1}/{n_splits}: Training on {train_dates[0].date()} to {train_dates[-1].date()} | Testing on {test_dates[0].date()} to {test_dates[-1].date()}")
            
            # 1. Train Regime Classifier on index training data
            index_train_df = pd.DataFrame({
                'close': close_prices.loc[train_dates, index_symbol],
                'high': high_prices.loc[train_dates, index_symbol],
                'low': low_prices.loc[train_dates, index_symbol],
                'open': open_prices.loc[train_dates, index_symbol],
                'volume': volume_prices.loc[train_dates, index_symbol]
            })
            self.regime_classifier.train(index_train_df)
            
            # 2. Simulate trading day-by-day in the test period
            for today in test_dates:
                today_str = today.strftime('%Y-%m-%d')
                
                # Fetch current day's price data for all symbols
                today_closes = close_prices.loc[today]
                today_highs = high_prices.loc[today]
                today_lows = low_prices.loc[today]
                today_opens = open_prices.loc[today]
                
                # Update regime classification based on data up to today (max 252 historical days)
                hist_idx = timestamps[timestamps <= today][-self.train_size:]
                index_hist_df = pd.DataFrame({
                    'close': close_prices.loc[hist_idx, index_symbol],
                    'high': high_prices.loc[hist_idx, index_symbol],
                    'low': low_prices.loc[hist_idx, index_symbol],
                    'open': open_prices.loc[hist_idx, index_symbol],
                    'volume': volume_prices.loc[hist_idx, index_symbol]
                })
                current_regime = self.regime_classifier.predict_regime(index_hist_df)
                
                # Check exit conditions for open positions (Stop-Loss and Take-Profit)
                closed_positions = []
                for ticker, pos in list(positions.items()):
                    high_p = today_highs[ticker]
                    low_p = today_lows[ticker]
                    open_p = today_opens[ticker]
                    
                    if pd.isna(high_p) or pd.isna(low_p) or pd.isna(open_p):
                        continue
                    
                    # We check if Low breached Stop-Loss, or High breached Take-Profit
                    is_sl_hit = low_p <= pos["stop_loss"]
                    is_tp_hit = high_p >= pos["take_profit"]
                    
                    if is_sl_hit and is_tp_hit:
                        # If both are hit, we conservatively assume stop loss was hit first
                        exit_price = pos["stop_loss"]
                        reason = "Stop-Loss (Both Hit)"
                    elif is_sl_hit:
                        exit_price = pos["stop_loss"]
                        reason = "Stop-Loss"
                    elif is_tp_hit:
                        exit_price = pos["take_profit"]
                        reason = "Take-Profit"
                    else:
                        continue
                        
                    # Handle gaps at market open
                    if is_sl_hit and open_p < pos["stop_loss"]:
                        exit_price = open_p  # Exit at open price due to gap down
                    elif is_tp_hit and open_p > pos["take_profit"]:
                        exit_price = open_p  # Exit at open price due to gap up
                        
                    # Close position
                    revenue = pos["shares"] * exit_price
                    cash += revenue
                    closed_positions.append(ticker)
                    
                    pnl = (exit_price - pos["entry_price"]) * pos["shares"]
                    pnl_pct = (exit_price / pos["entry_price"] - 1) * 100
                    
                    trade_log.append({
                        "ticker": ticker,
                        "action": "SELL",
                        "date_entry": pos["date_entered"],
                        "date_exit": today_str,
                        "entry_price": pos["entry_price"],
                        "exit_price": exit_price,
                        "shares": pos["shares"],
                        "pnl": pnl,
                        "pnl_pct": pnl_pct,
                        "reason": reason
                    })
                    
                for ticker in closed_positions:
                    del positions[ticker]
                    
                # Evaluate new entry signals if we are not in a Bajista (-1) regime
                if current_regime != -1:
                    available_tickers = [t for t in symbols if t not in positions]
                    if available_tickers and len(positions) < self.max_positions:
                        # Portfolio equity today
                        position_val = 0.0
                        for t in positions:
                            price = today_closes[t]
                            if pd.isna(price):
                                price = positions[t]["entry_price"]
                            position_val += positions[t]["shares"] * price
                        portfolio_value = cash + position_val
                        # Allocate capital per position (1 / max_positions of total equity)
                        trade_allocation = portfolio_value / self.max_positions
                        
                        for ticker in available_tickers:
                            if len(positions) >= self.max_positions:
                                break
                                
                            if pd.isna(today_closes[ticker]) or pd.isna(today_highs[ticker]) or pd.isna(today_lows[ticker]) or pd.isna(today_opens[ticker]):
                                continue
                                
                            # Generate historical slice up to today for this ticker
                            ticker_hist_idx = timestamps[timestamps <= today][-50:] # last 50 days to compute indicators
                            ticker_hist_df = pd.DataFrame({
                                'close': close_prices.loc[ticker_hist_idx, ticker],
                                'high': high_prices.loc[ticker_hist_idx, ticker],
                                'low': low_prices.loc[ticker_hist_idx, ticker],
                                'open': open_prices.loc[ticker_hist_idx, ticker],
                                'volume': volume_prices.loc[ticker_hist_idx, ticker]
                            })
                            
                            # Check strategy signal based on regime
                            signal = False
                            if current_regime == 1:
                                signal = self.momentum_strat.get_signal(ticker_hist_df)
                            elif current_regime == 0:
                                signal = self.reversion_strat.get_signal(ticker_hist_df)
                                
                            if signal:
                                # Apply Risk Shield check
                                score = 0.0
                                if sentiment_data and today_str in sentiment_data:
                                    score = sentiment_data[today_str].get(ticker, 0.0)
                                
                                # If sentiment is extremely negative, block the buy
                                if self.sentiment_analyzer.should_block_buy(ticker, {ticker: score}):
                                    continue
                                    
                                # Calculate ATR for risk exits
                                atr = self.risk_manager.calculate_atr(ticker_hist_df)
                                if atr <= 0:
                                    # Fallback ATR if calculation failed due to data size
                                    atr = today_closes[ticker] * 0.02
                                    
                                entry_price = today_closes[ticker]
                                exit_levels = self.risk_manager.get_exit_levels(entry_price, atr)
                                
                                # Calculate position sizing
                                allocation = min(trade_allocation, cash)
                                shares = int(allocation / entry_price)
                                if shares > 0:
                                    cost = shares * entry_price
                                    cash -= cost
                                    positions[ticker] = {
                                        "shares": shares,
                                        "entry_price": entry_price,
                                        "stop_loss": exit_levels["stop_loss"],
                                        "take_profit": exit_levels["take_profit"],
                                        "date_entered": today_str
                                    }
                                    trade_log.append({
                                        "ticker": ticker,
                                        "action": "BUY",
                                        "date_entry": today_str,
                                        "date_exit": None,
                                        "entry_price": entry_price,
                                        "exit_price": None,
                                        "shares": shares,
                                        "pnl": 0.0,
                                        "pnl_pct": 0.0,
                                        "reason": f"Signal (Regime {current_regime})"
                                    })
                                    
                # Calculate daily portfolio valuation
                position_val = 0.0
                for ticker, pos in positions.items():
                    price = today_closes[ticker]
                    if pd.isna(price):
                        price = pos["entry_price"]
                    position_val += pos["shares"] * price
                total_equity = cash + position_val
                equity_curve.append(total_equity)
                equity_timestamps.append(today)
                
        # 3. Post-Backtest Metrics Calculation
        metrics = self._calculate_metrics(equity_curve, equity_timestamps)
        
        return {
            "initial_capital": self.initial_capital,
            "final_capital": equity_curve[-1],
            "metrics": metrics,
            "equity_curve": pd.Series(equity_curve, index=equity_timestamps),
            "trades": pd.DataFrame(trade_log)
        }

    def _calculate_metrics(self, equity_curve: List[float], timestamps: List[pd.Timestamp]) -> Dict[str, float]:
        """
        Calculates CAGR, Maximum Drawdown, and Sharpe Ratio.
        """
        equity = np.array(equity_curve)
        total_return = (equity[-1] - equity[0]) / equity[0]
        
        # Calculate trading days
        n_days = len(timestamps)
        years = n_days / 252.0 if n_days > 0 else 1.0
        
        # 1. CAGR
        cagr = (equity[-1] / equity[0]) ** (1.0 / years) - 1.0 if years > 0 and equity[-1] > 0 else 0.0
        
        # 2. Maximum Drawdown (MDD)
        running_max = np.maximum.accumulate(equity)
        drawdowns = (equity - running_max) / running_max
        max_drawdown = np.min(drawdowns) if len(drawdowns) > 0 else 0.0
        
        # 3. Sharpe Ratio (assuming risk-free rate is 0)
        daily_returns = np.diff(equity) / equity[:-1]
        if len(daily_returns) > 1 and np.std(daily_returns) > 0:
            sharpe = np.sqrt(252.0) * (np.mean(daily_returns) / np.std(daily_returns))
        else:
            sharpe = 0.0
            
        return {
            "total_return": total_return,
            "cagr": cagr,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe
        }

    def generate_report(self, results: Dict[str, Any]) -> str:
        """
        Generates a formatted report of the backtesting run.
        """
        metrics = results["metrics"]
        trades = results["trades"]
        
        report = []
        report.append("==============================================================================")
        report.append("🏆 WALK-FORWARD SLIDING WINDOW BACKTEST REPORT")
        report.append("==============================================================================")
        report.append(f"Initial Capital:  ${results['initial_capital']:,.2f}")
        report.append(f"Final Capital:    ${results['final_capital']:,.2f}")
        report.append(f"Total Return:     {metrics['total_return'] * 100:.2f}%")
        report.append(f"CAGR (Annualized): {metrics['cagr'] * 100:.2f}%")
        report.append(f"Sharpe Ratio:     {metrics['sharpe_ratio']:.3f}")
        report.append(f"Max Drawdown:     {metrics['max_drawdown'] * 100:.2f}%")
        report.append("------------------------------------------------------------------------------")
        
        if trades.empty or "action" not in trades.columns:
            report.append("No trades were executed during this backtest.")
            report.append("==============================================================================")
            return "\n".join(report)
            
        sell_trades = trades[trades["action"] == "SELL"]
        n_trades = len(sell_trades)
        win_trades = sell_trades[sell_trades["pnl"] > 0]
        win_rate = (len(win_trades) / n_trades * 100) if n_trades > 0 else 0.0
        
        report.append(f"Total Closed Trades: {n_trades}")
        report.append(f"Winning Trades:      {len(win_trades)}")
        report.append(f"Win Rate:            {win_rate:.2f}%")
        if n_trades > 0:
            avg_pnl = sell_trades["pnl"].mean()
            avg_pnl_pct = sell_trades["pnl_pct"].mean()
            report.append(f"Average Trade PnL:   ${avg_pnl:,.2f} ({avg_pnl_pct:.2f}%)")
        report.append("==============================================================================")
        
        return "\n".join(report)

    def save_html_report(self, results: Dict[str, Any], filepath: str):
        """
        Generates and saves an interactive HTML dashboard of the backtest results.
        """
        metrics = results["metrics"]
        trades = results["trades"]
        
        # Format equity data for Chart.js
        equity_series = results["equity_curve"]
        labels = [d.strftime('%Y-%m-%d') for d in equity_series.index]
        values = list(equity_series.values)
        
        # Format trades
        trades_html = ""
        if not trades.empty and "action" in trades.columns:
            sell_trades = trades[trades["action"] == "SELL"].copy()
            if not sell_trades.empty:
                sell_trades = sell_trades.sort_values(by="date_exit", ascending=False)
                for _, row in sell_trades.iterrows():
                    pnl_class = "pnl-positive" if row["pnl"] > 0 else "pnl-negative"
                    trades_html += f"""
                    <tr>
                        <td><span class="badge">{row['ticker']}</span></td>
                        <td>{row['date_entry']}</td>
                        <td>{row['date_exit']}</td>
                        <td>${row['entry_price']:.2f}</td>
                        <td>${row['exit_price']:.2f}</td>
                        <td>{int(row['shares'])}</td>
                        <td class="{pnl_class}">${row['pnl']:.2f}</td>
                        <td class="{pnl_class}">{row['pnl_pct']:.2f}%</td>
                        <td><span class="reason-badge">{row['reason']}</span></td>
                    </tr>
                    """
            else:
                trades_html = "<tr><td colspan='9' class='text-center'>No trades closed during backtest.</td></tr>"
        else:
            trades_html = "<tr><td colspan='9' class='text-center'>No trades executed during backtest.</td></tr>"
            
        win_rate_val = 0.0
        n_trades = 0
        win_trades = 0
        if not trades.empty and "action" in trades.columns:
            sell_trades = trades[trades["action"] == "SELL"]
            n_trades = len(sell_trades)
            if n_trades > 0:
                win_trades = len(sell_trades[sell_trades["pnl"] > 0])
                win_rate_val = (win_trades / n_trades) * 100
                
        cagr_class = "pnl-positive" if metrics["cagr"] >= 0 else "pnl-negative"
        return_class = "pnl-positive" if metrics["total_return"] >= 0 else "pnl-negative"
        
        # Use standard string template and replace placeholders
        html_template = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ChronosBot - Backtest Performance Report</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --bg-primary: #0b0f19;
            --bg-secondary: #111827;
            --border-color: #1f2937;
            --text-primary: #f3f4f6;
            --text-secondary: #9ca3af;
            --accent-blue: #3b82f6;
            --accent-green: #10b981;
            --accent-red: #ef4444;
            --card-glow: rgba(59, 130, 246, 0.03);
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-primary);
            padding: 2rem;
            line-height: 1.5;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        header {
            margin-bottom: 2.5rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        h1 {
            font-size: 1.8rem;
            font-weight: 700;
            background: linear-gradient(to right, #3b82f6, #60a5fa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .timestamp {
            font-size: 0.85rem;
            color: var(--text-secondary);
        }
        
        /* Stats Dashboard Grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2.5rem;
        }
        
        .stat-card {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            transition: transform 0.2s, box-shadow 0.2s;
            position: relative;
            overflow: hidden;
        }
        
        .stat-card::after {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: var(--accent-blue);
            opacity: 0.5;
        }
        
        .stat-card.positive::after {
            background: var(--accent-green);
        }
        
        .stat-card.negative::after {
            background: var(--accent-red);
        }
        
        .stat-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        }
        
        .stat-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
            font-weight: 600;
        }
        
        .stat-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: var(--text-primary);
        }
        
        .pnl-positive {
            color: var(--accent-green) !important;
        }
        
        .pnl-negative {
            color: var(--accent-red) !important;
        }
        
        /* Main Layout Section */
        .main-layout {
            display: grid;
            grid-template-columns: 1fr;
            gap: 2.5rem;
            margin-bottom: 2.5rem;
        }
        
        .dashboard-panel {
            background-color: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.75rem;
        }
        
        .panel-title {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .chart-container {
            position: relative;
            height: 380px;
            width: 100%;
        }
        
        /* Trades Table Styling */
        .table-responsive {
            width: 100%;
            overflow-x: auto;
            max-height: 400px;
            overflow-y: auto;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
            text-align: left;
            font-size: 0.9rem;
        }
        
        th, td {
            padding: 0.85rem 1rem;
            border-bottom: 1px solid var(--border-color);
        }
        
        th {
            background-color: rgba(255, 255, 255, 0.02);
            color: var(--text-secondary);
            font-weight: 600;
            position: sticky;
            top: 0;
            z-index: 10;
        }
        
        tr:hover td {
            background-color: rgba(255, 255, 255, 0.01);
        }
        
        .badge {
            background-color: rgba(59, 130, 246, 0.1);
            color: var(--accent-blue);
            padding: 0.2rem 0.5rem;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.8rem;
        }
        
        .reason-badge {
            background-color: rgba(255, 255, 255, 0.05);
            color: var(--text-secondary);
            padding: 0.15rem 0.4rem;
            border-radius: 4px;
            font-size: 0.75rem;
        }
        
        .text-center {
            text-align: center;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>ChronosBot Quantitative Trading</h1>
                <p style="color: var(--text-secondary); font-size: 0.9rem; margin-top: 0.25rem;">Adaptive Walk-Forward Backtesting Analysis</p>
            </div>
            <div class="timestamp">
                Report generated: {{GENERATION_TIMESTAMP}}
            </div>
        </header>
        
        <!-- Stats Dashboard -->
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">Initial Capital</div>
                <div class="stat-value">{{INITIAL_CAPITAL}}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Final Value</div>
                <div class="stat-value">{{FINAL_VALUE}}</div>
            </div>
            <div class="stat-card {{RETURN_CLASS}}">
                <div class="stat-label">Total Return</div>
                <div class="stat-value">{{TOTAL_RETURN}}</div>
            </div>
            <div class="stat-card {{CAGR_CLASS}}">
                <div class="stat-label">Annual CAGR</div>
                <div class="stat-value">{{ANNUAL_CAGR}}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Sharpe Ratio</div>
                <div class="stat-value">{{SHARPE_RATIO}}</div>
            </div>
            <div class="stat-card negative">
                <div class="stat-label">Max Drawdown</div>
                <div class="stat-value" style="color: var(--accent-red);">{{MAX_DRAWDOWN}}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Win Rate (Trades)</div>
                <div class="stat-value">{{WIN_RATE}}</div>
            </div>
        </div>
        
        <!-- Main Layout -->
        <div class="main-layout">
            <!-- Equity Chart -->
            <div class="dashboard-panel">
                <div class="panel-title">Interactive Portfolio Equity Curve</div>
                <div class="chart-container">
                    <canvas id="equityChart"></canvas>
                </div>
            </div>
            
            <!-- Trade Log Table -->
            <div class="dashboard-panel">
                <div class="panel-title">Completed Trade Log (PnL Realized)</div>
                <div class="table-responsive">
                    <table>
                        <thead>
                            <tr>
                                <th>Ticker</th>
                                <th>Entry Date</th>
                                <th>Exit Date</th>
                                <th>Entry Price</th>
                                <th>Exit Price</th>
                                <th>Shares</th>
                                <th>PnL ($)</th>
                                <th>PnL (%)</th>
                                <th>Reason</th>
                            </tr>
                        </thead>
                        <tbody>
                            {{TRADES_HTML_ROWS}}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        const ctx = document.getElementById('equityChart').getContext('2d');
        
        // Gradient for curve background
        const gradient = ctx.createLinearGradient(0, 0, 0, 350);
        gradient.addColorStop(0, 'rgba(59, 130, 246, 0.25)');
        gradient.addColorStop(1, 'rgba(59, 130, 246, 0.0)');
        
        const labels = {{CHART_LABELS}};
        const dataValues = {{CHART_VALUES}};
        
        new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Portfolio Equity ($)',
                    data: dataValues,
                    borderColor: '#3b82f6',
                    borderWidth: 2,
                    fill: true,
                    backgroundColor: gradient,
                    tension: 0.1,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    pointHoverBackgroundColor: '#60a5fa',
                    pointHoverBorderColor: '#ffffff',
                    pointHoverBorderWidth: 2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        mode: 'index',
                        intersect: false,
                        padding: 12,
                        backgroundColor: '#111827',
                        titleColor: '#9ca3af',
                        bodyColor: '#f3f4f6',
                        borderColor: '#1f2937',
                        borderWidth: 1,
                        callbacks: {
                            label: function(context) {
                                let label = context.dataset.label || '';
                                if (label) {
                                    label += ': ';
                                }
                                if (context.parsed.y !== null) {
                                    label += new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(context.parsed.y);
                                }
                                return label;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: {
                            color: '#1f2937',
                            drawBorder: false
                        },
                        ticks: {
                            color: '#9ca3af',
                            maxTicksLimit: 12
                        }
                    },
                    y: {
                        grid: {
                            color: '#1f2937',
                            drawBorder: false
                        },
                        ticks: {
                            color: '#9ca3af',
                            callback: function(value, index, ticks) {
                                return '$' + new Intl.NumberFormat('en-US', { notation: 'compact' }).format(value);
                            }
                        }
                    }
                }
            }
        });
    </script>
</body>
</html>
"""
        
        # Perform replacements
        html = html_template
        html = html.replace("{{GENERATION_TIMESTAMP}}", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        html = html.replace("{{INITIAL_CAPITAL}}", f"${self.initial_capital:,.2f}")
        html = html.replace("{{FINAL_VALUE}}", f"${results['final_capital']:,.2f}")
        html = html.replace("{{TOTAL_RETURN}}", f"{metrics['total_return']*100:+.2f}%")
        html = html.replace("{{RETURN_CLASS}}", return_class)
        html = html.replace("{{ANNUAL_CAGR}}", f"{metrics['cagr']*100:+.2f}%")
        html = html.replace("{{CAGR_CLASS}}", cagr_class)
        html = html.replace("{{SHARPE_RATIO}}", f"{metrics['sharpe_ratio']:.3f}")
        html = html.replace("{{MAX_DRAWDOWN}}", f"{metrics['max_drawdown']*100:.2f}%")
        html = html.replace("{{WIN_RATE}}", f"{win_rate_val:.1f}% ({win_trades}/{n_trades})")
        html = html.replace("{{TRADES_HTML_ROWS}}", trades_html)
        html = html.replace("{{CHART_LABELS}}", str(labels))
        html = html.replace("{{CHART_VALUES}}", str(values))
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"✨ Interactive HTML performance dashboard successfully saved to {filepath}")

    def run_play_by_play_simulation(self, 
                                    df_data: pd.DataFrame, 
                                    index_symbol: str = "SPY", 
                                    symbols: Optional[List[str]] = None, 
                                    sentiment_data: Optional[Dict[str, Dict[str, float]]] = None,
                                    start_date_str: Optional[str] = None,
                                    end_date_str: Optional[str] = None,
                                    delay: float = 0.1):
        """
        Executes a play-by-play simulation over a specific historical range.
        Prints daily regime classifier outputs, strategy triggers, Risk Shield blocks,
        order submissions, and stop-loss/take-profit exits, sleeping 'delay' seconds
        between trading days to show an accelerated replay of the bot in action.
        """
        import time
        if df_data.empty:
            raise ValueError("Historical data DataFrame is empty.")
            
        if isinstance(df_data.index, pd.MultiIndex):
            df_data = df_data.sort_index(level=1)
            close_prices = df_data['close'].unstack(level=0)
            high_prices = df_data['high'].unstack(level=0)
            low_prices = df_data['low'].unstack(level=0)
            open_prices = df_data['open'].unstack(level=0)
            volume_prices = df_data['volume'].unstack(level=0)
        else:
            raise ValueError("Historical data must be a MultiIndex DataFrame.")
            
        if not symbols:
            symbols = list(close_prices.columns)
            if index_symbol in symbols and len(symbols) > 1:
                symbols.remove(index_symbol)
                
        timestamps = close_prices.index
        
        # Parse filter dates with timezone awareness matching the index timestamps
        if start_date_str:
            start_date = pd.to_datetime(start_date_str)
            if timestamps.tz is not None and start_date.tz is None:
                start_date = start_date.tz_localize(timestamps.tz)
        else:
            start_date = timestamps[self.train_size]
            
        if end_date_str:
            end_date = pd.to_datetime(end_date_str)
            if timestamps.tz is not None and end_date.tz is None:
                end_date = end_date.tz_localize(timestamps.tz)
        else:
            end_date = timestamps[-1]
        
        # We need the index training offset (at least train_size days before start_date)
        sim_timestamps = timestamps[(timestamps >= start_date) & (timestamps <= end_date)]
        if len(sim_timestamps) == 0:
            print(f"❌ No trading days found in range {start_date_str} to {end_date_str}.")
            return
            
        print("\n" + "="*80)
        print("🎬 STARTING ACCELERATED HISTORICAL PLAY-BY-PLAY SIMULATION")
        print("="*80)
        print(f"Target Assets: {symbols} | Index: {index_symbol}")
        print(f"Simulation Range: {sim_timestamps[0].date()} to {sim_timestamps[-1].date()}")
        print(f"Starting Capital: ${self.initial_capital:,.2f}")
        print("="*80 + "\n")
        
        cash = self.initial_capital
        positions: Dict[str, Dict[str, Any]] = {}
        trade_log = []
        
        for today in sim_timestamps:
            today_str = today.strftime('%Y-%m-%d')
            print(f"\n📅 --- TRADING DAY: {today_str} ---")
            
            today_closes = close_prices.loc[today]
            today_highs = high_prices.loc[today]
            today_lows = low_prices.loc[today]
            today_opens = open_prices.loc[today]
            
            # 1. Update Portfolio Exits for open positions (Stop-Loss and Take-Profit)
            closed_positions = []
            for ticker, pos in list(positions.items()):
                high_p = today_highs[ticker]
                low_p = today_lows[ticker]
                open_p = today_opens[ticker]
                
                is_sl_hit = low_p <= pos["stop_loss"]
                is_tp_hit = high_p >= pos["take_profit"]
                
                if is_sl_hit and is_tp_hit:
                    exit_price = pos["stop_loss"]
                    reason = "Stop-Loss (Both Hit)"
                elif is_sl_hit:
                    exit_price = pos["stop_loss"]
                    reason = "Stop-Loss"
                elif is_tp_hit:
                    exit_price = pos["take_profit"]
                    reason = "Take-Profit"
                else:
                    continue
                    
                if is_sl_hit and open_p < pos["stop_loss"]:
                    exit_price = open_p
                elif is_tp_hit and open_p > pos["take_profit"]:
                    exit_price = open_p
                    
                revenue = pos["shares"] * exit_price
                cash += revenue
                closed_positions.append(ticker)
                
                pnl = (exit_price - pos["entry_price"]) * pos["shares"]
                pnl_pct = (exit_price / pos["entry_price"] - 1) * 100
                
                print(f"💥 [EXIT] {reason} hit for {ticker}: Sold {pos['shares']} shares at ${exit_price:.2f} (PnL: ${pnl:+.2f} / {pnl_pct:+.2f}%)")
                
                trade_log.append({
                    "ticker": ticker,
                    "action": "SELL",
                    "date_entry": pos["date_entered"],
                    "date_exit": today_str,
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "shares": pos["shares"],
                    "pnl": pnl,
                    "pnl_pct": pnl_pct,
                    "reason": reason
                })
                
            for ticker in closed_positions:
                del positions[ticker]
                
            # 2. Run Regime Classifier
            hist_idx = timestamps[timestamps <= today][-self.train_size:]
            if len(hist_idx) < self.train_size:
                print("⚠️ Insufficient historical data to train Regime Classifier today. Skipping entries.")
                continue
                
            index_hist_df = pd.DataFrame({
                'close': close_prices.loc[hist_idx, index_symbol],
                'high': high_prices.loc[hist_idx, index_symbol],
                'low': low_prices.loc[hist_idx, index_symbol],
                'open': open_prices.loc[hist_idx, index_symbol],
                'volume': volume_prices.loc[hist_idx, index_symbol]
            })
            
            self.regime_classifier.train(index_hist_df)
            current_regime = self.regime_classifier.predict_regime(index_hist_df)
            
            regime_names = {1: "Uptrend (Alcista)", 0: "Ranging (Lateral)", -1: "Downtrend (Bajista)"}
            print(f"🤖 [ML Regime] SPY Classified as: {regime_names.get(current_regime, 'Unknown')} ({current_regime})")
            
            # 3. Evaluate Buy Signals
            if current_regime == -1:
                print("🛡️ [Capital Guard] Uptrend entries blocked in Downtrend regime.")
            else:
                available_tickers = [t for t in symbols if t not in positions]
                if available_tickers:
                    max_allocation = (cash + sum(positions[t]["shares"] * today_closes[t] for t in positions)) * 0.20
                    allocation = min(cash / len(available_tickers), max_allocation)
                    
                    for ticker in available_tickers:
                        ticker_hist_idx = timestamps[timestamps <= today][-50:]
                        ticker_hist_df = pd.DataFrame({
                            'close': close_prices.loc[ticker_hist_idx, ticker],
                            'high': high_prices.loc[ticker_hist_idx, ticker],
                            'low': low_prices.loc[ticker_hist_idx, ticker],
                            'open': open_prices.loc[ticker_hist_idx, ticker],
                            'volume': volume_prices.loc[ticker_hist_idx, ticker]
                        })
                        
                        signal = False
                        strat_name = ""
                        if current_regime == 1:
                            signal = self.momentum_strat.get_signal(ticker_hist_df)
                            strat_name = "Momentum (Uptrend)"
                        elif current_regime == 0:
                            signal = self.reversion_strat.get_signal(ticker_hist_df)
                            strat_name = "Mean Reversion (Lateral)"
                            
                        if signal:
                            print(f"🚦 [SIGNAL] {ticker} triggered buy signal via {strat_name}.")
                            
                            # Ingest sentiment data if supplied
                            score = 0.0
                            if sentiment_data and today_str in sentiment_data:
                                score = sentiment_data[today_str].get(ticker, 0.0)
                                print(f"📰 [Sentiment] Ingested news sentiment for {ticker}: {score:.2f}")
                                
                            # Check Risk Shield
                            if self.sentiment_analyzer.should_block_buy(ticker, {ticker: score}):
                                print(f"🛡️ [RISK SHIELD] Buy signal for {ticker} BLOCKED due to negative sentiment ({score:.2f} < -0.70).")
                                continue
                                
                            # Calculate exits
                            atr = self.risk_manager.calculate_atr(ticker_hist_df)
                            if atr <= 0:
                                atr = today_closes[ticker] * 0.02
                                
                            entry_price = today_closes[ticker]
                            exit_levels = self.risk_manager.get_exit_levels(entry_price, atr)
                            
                            shares = int(allocation / entry_price)
                            if shares > 0:
                                cost = shares * entry_price
                                cash -= cost
                                positions[ticker] = {
                                    "shares": shares,
                                    "entry_price": entry_price,
                                    "stop_loss": exit_levels["stop_loss"],
                                    "take_profit": exit_levels["take_profit"],
                                    "date_entered": today_str
                                }
                                print(f"🛒 [BUY ORDER] Submitted OCO Bracket: Bought {shares} shares of {ticker} at ${entry_price:.2f} | SL: ${exit_levels['stop_loss']:.2f} | TP: ${exit_levels['take_profit']:.2f}")
                                
                                trade_log.append({
                                    "ticker": ticker,
                                    "action": "BUY",
                                    "date_entry": today_str,
                                    "date_exit": None,
                                    "entry_price": entry_price,
                                    "exit_price": None,
                                    "shares": shares,
                                    "pnl": 0.0,
                                    "pnl_pct": 0.0,
                                    "reason": f"Signal ({strat_name})"
                                })
                            else:
                                print(f"⚠️ [Allocation] Insufficient funds/shares to buy {ticker}.")
                                
            # 4. Print Portfolio Status
            positions_val = sum(pos["shares"] * today_closes[ticker] for ticker, pos in positions.items())
            total_equity = cash + positions_val
            print(f"💰 [Status] Cash: ${cash:,.2f} | Positions: ${positions_val:,.2f} | Total Equity: ${total_equity:,.2f}")
            
            if delay > 0:
                time.sleep(delay)
                
        # End of simulation: evaluate remaining open positions without liquidating them
        print("\n" + "="*80)
        print("🏁 SIMULATION ENDED. EVALUATING REMAINING OPEN POSITIONS...")
        print("="*80)
        
        final_closes = close_prices.iloc[-1]
        positions_val = 0.0
        
        for ticker, pos in list(positions.items()):
            exit_price = final_closes[ticker]
            pnl = (exit_price - pos["entry_price"]) * pos["shares"]
            pnl_pct = (exit_price / pos["entry_price"] - 1) * 100
            positions_val += pos["shares"] * exit_price
            
            print(f"📌 [OPEN POSITION] {ticker}: Holding {pos['shares']} shares entered at ${pos['entry_price']:.2f} | Current: ${exit_price:.2f} (Unrealized PnL: ${pnl:+.2f} / {pnl_pct:+.2f}%)")
            
        # Calculate final metrics
        final_capital = cash + positions_val
        total_pnl = final_capital - self.initial_capital
        total_return_pct = (final_capital / self.initial_capital - 1) * 100
        
        df_trades = pd.DataFrame(trade_log)
        sell_trades = df_trades[df_trades["action"] == "SELL"] if not df_trades.empty else pd.DataFrame()
        n_trades = len(sell_trades)
        win_trades = sell_trades[sell_trades["pnl"] > 0] if n_trades > 0 else pd.DataFrame()
        win_rate = (len(win_trades) / n_trades * 100) if n_trades > 0 else 0.0
        
        print("\n" + "="*80)
        print("🏆 SIMULATION PERFORMANCE REPORT")
        print("="*80)
        print(f"Simulation Period:    {sim_timestamps[0].date()} to {sim_timestamps[-1].date()}")
        print(f"Initial Capital:      ${self.initial_capital:,.2f}")
        print(f"Final Capital:        ${final_capital:,.2f}")
        print(f"Total Profit/Loss:    ${total_pnl:+,.2f} ({total_return_pct:+.2f}%)")
        print(f"Total Closed Trades:  {n_trades}")
        print(f"Winning Trades:       {len(win_trades)}")
        print(f"Win Rate:             {win_rate:.2f}%")
        if n_trades > 0:
            print(f"Average Trade Return: ${sell_trades['pnl'].mean():+,.2f} ({sell_trades['pnl_pct'].mean():+.2f}%)")
        print("="*80 + "\n")

