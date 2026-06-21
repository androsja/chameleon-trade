import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

from src.data.alpaca_ingestor import AlpacaDataIngestor
from src.backtest.walk_forward import WalkForwardBacktester

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Optimizer")

def run_parameter_optimization(symbols: list, index_symbol: str):
    logger.info("🎬 Starting Parameter Optimization...")
    
    # 1. Download 2 years of daily data for all assets
    ingestor = AlpacaDataIngestor()
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)
    
    all_symbols = list(set(symbols + [index_symbol]))
    df_data = ingestor.get_daily_historical_data(all_symbols, start_date, end_date)
    
    if df_data.empty:
        logger.error("❌ No price data available. Optimization aborted.")
        return
        
    # 2. Define the 10 distinct strategy configurations to evaluate
    configurations = [
        # Baseline configuration
        {"name": "Baseline (Default)", "ema_fast": 9, "ema_slow": 21, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 30, "sl_multiplier": 2.0, "tp_multiplier": 3.0},
        
        # Tight Risk Stop
        {"name": "Tight ATR Risk Control", "ema_fast": 9, "ema_slow": 21, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 30, "sl_multiplier": 1.5, "tp_multiplier": 3.0},
        
        # Wide Risk Stop
        {"name": "Wide ATR Risk Tolerant", "ema_fast": 9, "ema_slow": 21, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 30, "sl_multiplier": 2.5, "tp_multiplier": 3.5},
        
        # Fast Momentum Strategy
        {"name": "Fast Momentum Focus", "ema_fast": 5, "ema_slow": 20, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 30, "sl_multiplier": 2.0, "tp_multiplier": 3.0},
        
        # Slow Momentum Strategy
        {"name": "Slow Momentum Trend-Following", "ema_fast": 12, "ema_slow": 26, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 30, "sl_multiplier": 2.0, "tp_multiplier": 3.0},
        
        # Deep Mean Reversion
        {"name": "Deep Mean Reversion (Deep Oversold)", "ema_fast": 9, "ema_slow": 21, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 25, "sl_multiplier": 2.0, "tp_multiplier": 3.0},
        
        # Shallow Mean Reversion
        {"name": "Shallow Mean Reversion (Shallow Oversold)", "ema_fast": 9, "ema_slow": 21, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 35, "sl_multiplier": 2.0, "tp_multiplier": 3.0},
        
        # Optimized Hybrid Mix 1
        {"name": "Optimized Fast Mix (High Reward)", "ema_fast": 5, "ema_slow": 20, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 25, "sl_multiplier": 1.5, "tp_multiplier": 3.5},
        
        # Optimized Hybrid Mix 2
        {"name": "Optimized Steady Mix (Conservative)", "ema_fast": 12, "ema_slow": 26, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 35, "sl_multiplier": 2.5, "tp_multiplier": 3.0},
        
        # Momentum Aggressive Output
        {"name": "Aggressive Momentum Takeout", "ema_fast": 5, "ema_slow": 20, "rsi_limit": 65, "rsi_period": 14, "rsi_oversold": 30, "sl_multiplier": 1.5, "tp_multiplier": 4.0}
    ]
    
    results_list = []
    
    # 3. Run backtest for each configuration
    logger.info(f"Running optimization over {len(configurations)} different configurations...")
    for idx, config in enumerate(configurations):
        config_name = config["name"]
        logger.info(f"Running Configuration {idx+1}/{len(configurations)}: '{config_name}'...")
        
        try:
            # Instantiate backtester with specific configuration parameters
            backtester = WalkForwardBacktester(
                train_size=252,
                test_size=21,
                ema_fast=config["ema_fast"],
                ema_slow=config["ema_slow"],
                rsi_limit=config["rsi_limit"],
                rsi_period=config["rsi_period"],
                rsi_oversold=config["rsi_oversold"],
                sl_multiplier=config["sl_multiplier"],
                tp_multiplier=config["tp_multiplier"]
            )
            
            backtest_res = backtester.run_backtest(df_data, index_symbol=index_symbol, symbols=symbols)
            metrics = backtest_res["metrics"]
            trades = backtest_res["trades"]
            
            n_trades = 0
            win_rate = 0.0
            if not trades.empty and "action" in trades.columns:
                sell_trades = trades[trades["action"] == "SELL"]
                n_trades = len(sell_trades)
                if n_trades > 0:
                    win_trades = sell_trades[sell_trades["pnl"] > 0]
                    win_rate = (len(win_trades) / n_trades) * 100
            
            results_list.append({
                "name": config_name,
                "ema_fast": config["ema_fast"],
                "ema_slow": config["ema_slow"],
                "rsi_oversold": config["rsi_oversold"],
                "sl_multiplier": config["sl_multiplier"],
                "tp_multiplier": config["tp_multiplier"],
                "total_return": metrics["total_return"] * 100,
                "cagr": metrics["cagr"] * 100,
                "max_drawdown": metrics["max_drawdown"] * 100,
                "sharpe_ratio": metrics["sharpe_ratio"],
                "n_trades": n_trades,
                "win_rate": win_rate
            })
            
        except Exception as e:
            logger.error(f"Error executing backtest for '{config_name}': {e}")
            
    # 4. Process and sort results by Sharpe Ratio
    df_results = pd.DataFrame(results_list)
    df_results = df_results.sort_values(by="sharpe_ratio", ascending=False).reset_index(drop=True)
    
    # 5. Print results report
    print("\n" + "="*80)
    print("🏆 PARAMETER OPTIMIZATION GRID SEARCH SUMMARY")
    print("="*80)
    for index, row in df_results.iterrows():
        print(f"{index+1}. {row['name']} (Sharpe: {row['sharpe_ratio']:.3f} | Return: {row['total_return']:.2f}% | Drawdown: {row['max_drawdown']:.2f}% | Win Rate: {row['win_rate']:.1f}% | Trades: {row['n_trades']})")
        print(f"   [Parameters: Fast EMA={row['ema_fast']}, Slow EMA={row['ema_slow']}, RSI Oversold={row['rsi_oversold']}, SL={row['sl_multiplier']}x, TP={row['tp_multiplier']}x]")
        print("-"*80)
    print("="*80 + "\n")
    
    # 6. Save results to CSV
    tmp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tmp"))
    os.makedirs(tmp_dir, exist_ok=True)
    csv_path = os.path.join(tmp_dir, "optimization_results.csv")
    df_results.to_csv(csv_path, index=False)
    logger.info(f"Optimization results successfully saved to {csv_path}")

if __name__ == "__main__":
    run_parameter_optimization(
        symbols=["AAPL", "NU", "PAYO"],
        index_symbol="SPY"
    )
