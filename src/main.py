import os
import argparse
import logging
from datetime import datetime, timedelta
import pandas as pd
import json

from src.data.alpaca_ingestor import AlpacaDataIngestor
from src.backtest.walk_forward import WalkForwardBacktester
from src.execution.alpaca_executor import AlpacaExecutor
from src.nlp.sentiment import NewsSentimentAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ChronosBot")

def auto_collect_sentiment_if_missing(sentiment_file: str, start_date: datetime, end_date: datetime, timestamps: pd.Index):
    """
    Checks if news sentiment scores are missing for any trading days in the specified range.
    If missing and range <= 60 days, calls the News Collector to fetch RSS data.
    """
    if not sentiment_file or not sentiment_file.endswith('.json'):
        return

    # Check which dates are missing from the JSON file
    db_dates = set()
    if os.path.exists(sentiment_file):
        try:
            with open(sentiment_file, 'r', encoding='utf-8') as f:
                db_dates = set(json.load(f).keys())
        except Exception as e:
            logger.warning(f"Could not load sentiment database to check dates: {e}")

    # Standardize tz for comparison
    comp_start = start_date
    comp_end = end_date
    if timestamps.tz is not None:
        if comp_start.tzinfo is None:
            comp_start = pd.to_datetime(comp_start).tz_localize(timestamps.tz)
        else:
            comp_start = pd.to_datetime(comp_start).tz_convert(timestamps.tz)
        if comp_end.tzinfo is None:
            comp_end = pd.to_datetime(comp_end).tz_localize(timestamps.tz)
        else:
            comp_end = pd.to_datetime(comp_end).tz_convert(timestamps.tz)
    else:
        # If index has no timezone, strip timezone from search inputs
        if comp_start.tzinfo is not None:
            comp_start = comp_start.tz_localize(None)
        if comp_end.tzinfo is not None:
            comp_end = comp_end.tz_localize(None)

    start_str = comp_start.strftime('%Y-%m-%d')
    end_str = comp_end.strftime('%Y-%m-%d')

    # Filter timestamps to get trading days in range
    sim_trading_days = [
        d.strftime('%Y-%m-%d')
        for d in timestamps
        if comp_start <= d <= comp_end
    ]

    missing_dates = [d for d in sim_trading_days if d not in db_dates]
    if missing_dates:
        range_days = (comp_end - comp_start).days
        if range_days > 60:
            logger.warning(f"⚠️ Range ({range_days} days) is too long for auto news scraping (max 60 days). "
                           "Please run news_collector.py manually to fetch older historical news sentiment.")
        else:
            logger.info(f"📰 Missing fundamental news sentiment for {len(missing_dates)} date(s) in range {start_str} to {end_str}.")
            logger.info(f"Automatically triggering News Collector...")
            try:
                from src.nlp.news_collector import run_news_collector
                run_news_collector(start_str, end_str)
            except Exception as e:
                logger.error(f"❌ Failed to run auto news collector: {e}")

def run_historical_backtest(symbols: list, index_symbol: str, train_size: int, test_size: int, sentiment_file: str, initial_capital: float = 100000.0, start_date_str: str = "", end_date_str: str = "", max_positions: int = 5):
    """
    Downloads historical data and executes the walk-forward backtest.
    """
    logger.info("🎬 Starting historical walk-forward backtest...")
    
    # 1. Initialize Ingestor and Backtester
    ingestor = AlpacaDataIngestor()
    backtester = WalkForwardBacktester(initial_capital=initial_capital, train_size=train_size, test_size=test_size, max_positions=max_positions)
    
    # 2. Resolve date range
    if start_date_str and end_date_str:
        # We need historical data before the start_date for training the first walk-forward folds.
        # Add a buffer of 1.5x train_size to calendar days (approx 252 trading days = 378 calendar days)
        test_start = datetime.strptime(start_date_str, "%Y-%m-%d")
        train_start = test_start - timedelta(days=int(train_size * 1.5))
        
        start_date = train_start
        end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
    else:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=730)
    
    all_symbols = list(set(symbols + [index_symbol]))
    
    logger.info(f"Downloading historical data for {all_symbols}...")
    df_data = ingestor.get_daily_historical_data(all_symbols, start_date, end_date)
    
    if df_data.empty:
        logger.error("❌ No price data downloaded. Backtest aborted.")
        return

    # Check timestamps and auto collect if missing
    if isinstance(df_data.index, pd.MultiIndex):
        timestamps = df_data.index.get_level_values(1).unique().sort_values()
    else:
        timestamps = df_data.index.unique().sort_values()
    auto_collect_sentiment_if_missing(sentiment_file, start_date, end_date, timestamps)
        
    # 3. Read mock sentiment data if a file is provided
    sentiment_data = None
    if sentiment_file and os.path.exists(sentiment_file):
        try:
            if sentiment_file.endswith('.json'):
                with open(sentiment_file, 'r', encoding='utf-8') as f:
                    sentiment_data = json.load(f)
                logger.info(f"Loaded structured historical sentiment database from {sentiment_file}")
            else:
                with open(sentiment_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                logger.info(f"Loaded news bulletin file: {sentiment_file}")
                analyzer = NewsSentimentAnalyzer(use_llm=False)
                news_scores = analyzer.analyze_digest(content)
                logger.info(f"Analyzed news bulletin sentiment scores: {news_scores}")
                
                # Replicate this sentiment for the last 5 days of the backtest to simulate the Risk Shield
                last_date_str = df_data.index.get_level_values(1).max().strftime('%Y-%m-%d')
                sentiment_data = {last_date_str: news_scores}
        except Exception as e:
            logger.error(f"Error loading sentiment file: {e}")
            
    # 4. Run the backtest
    results = backtester.run_backtest(
        df_data=df_data,
        index_symbol=index_symbol,
        symbols=symbols,
        sentiment_data=sentiment_data
    )
    
    # 5. Output Report
    report = backtester.generate_report(results)
    print("\n" + report + "\n")
    
    # Save equity curve plot info and generate HTML dashboard
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tmp"))
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "backtest_equity_curve.csv")
    results["equity_curve"].to_csv(csv_path)
    logger.info(f"Equity curve saved to {csv_path}")
    
    html_path = os.path.join(results_dir, "backtest_report.html")
    backtester.save_html_report(results, html_path)

def run_live_trading_cycle(symbols: list, index_symbol: str, train_size: int, loss_limit: float, sentiment_file: str):
    """
    Executes a single live/paper trading cycle: fetches current data,
    predicts regime, checks news sentiment, evaluates strategy signals, and submits bracket orders.
    """
    logger.info("🚀 Initiating real-time trading cycle...")
    
    # 1. Initialize core components
    ingestor = AlpacaDataIngestor()
    executor = AlpacaExecutor(daily_loss_limit_pct=loss_limit)
    sentiment_analyzer = NewsSentimentAnalyzer(use_llm=False)
    
    # 2. Check Daily Loss Limit Guardrail first
    logger.info("Checking daily loss limit guardrails...")
    if executor.check_daily_loss_limit():
        logger.error("🛑 Trading blocked: Daily loss limit exceeded.")
        return
        
    # 3. Retrieve historical data to train model and compute indicators
    end_date = datetime.now()
    start_date = end_date - timedelta(days=train_size + 100) # extra buffer for indicators
    
    all_symbols = list(set(symbols + [index_symbol]))
    df_data = ingestor.get_daily_historical_data(all_symbols, start_date, end_date)
    
    if df_data.empty:
        logger.error("❌ Failed to fetch current market data. Cycle aborted.")
        return
        
    # Clean index
    df_data = df_data.sort_index(level=1)
    close_prices = df_data['close'].unstack(level=0)
    high_prices = df_data['high'].unstack(level=0)
    low_prices = df_data['low'].unstack(level=0)
    open_prices = df_data['open'].unstack(level=0)
    volume_prices = df_data['volume'].unstack(level=0)
    
    # 4. Classify today's Market Regime
    logger.info("Analyzing market regime...")
    from src.models.regime_ml import RegimeClassifier
    classifier = RegimeClassifier()
    
    # Build training DataFrame for index
    index_train_df = pd.DataFrame({
        'close': close_prices[index_symbol],
        'high': high_prices[index_symbol],
        'low': low_prices[index_symbol],
        'open': open_prices[index_symbol],
        'volume': volume_prices[index_symbol]
    })
    classifier.train(index_train_df)
    regime = classifier.predict_regime(index_train_df)
    
    regime_names = {1: "Uptrend (Alcista)", 0: "Ranging (Lateral)", -1: "Downtrend (Bajista)"}
    logger.info(f"🎯 Current Market Regime: {regime_names.get(regime, 'Desconocido')} ({regime})")
    
    if regime == -1:
        logger.info("🛡️ Regime is Bajista. Entry block active to protect capital.")
        return
        
    # 5. Ingest and Analyze News Sentiment
    sentiment_scores = {}
    if sentiment_file and os.path.exists(sentiment_file):
        try:
            with open(sentiment_file, 'r', encoding='utf-8') as f:
                news_content = f.read()
            logger.info("Ingesting news bulletin for sentiment analysis...")
            sentiment_scores = sentiment_analyzer.analyze_digest(news_content)
            logger.info(f"Extracted sentiment scores: {sentiment_scores}")
        except Exception as e:
            logger.error(f"Error reading news bulletin: {e}")
            
    # 6. Evaluate Signals per Symbol
    from src.strategy.momentum import MomentumStrategy
    from src.strategy.reversion import MeanReversionStrategy
    from src.strategy.risk import RiskManager
    
    momentum_strat = MomentumStrategy()
    reversion_strat = MeanReversionStrategy()
    risk_manager = RiskManager()
    
    for ticker in symbols:
        logger.info(f"Evaluating {ticker}...")
        
        # Check if we already hold a position in this asset to prevent duplicate entry
        if executor.has_open_position(ticker):
            logger.info(f"Already holding a position in {ticker}. Skipping entry signal.")
            continue
            
        # Get historical price slice for ticker (last 50 days)
        ticker_df = pd.DataFrame({
            'close': close_prices[ticker],
            'high': high_prices[ticker],
            'low': low_prices[ticker],
            'open': open_prices[ticker],
            'volume': volume_prices[ticker]
        }).tail(50)
        
        signal = False
        if regime == 1:
            signal = momentum_strat.get_signal(ticker_df)
        elif regime == 0:
            signal = reversion_strat.get_signal(ticker_df)
            
        if signal:
            logger.info(f"🚦 Buy signal triggered for {ticker}.")
            
            # Apply NLP Risk Shield guardrail
            ticker_sentiment = sentiment_scores.get(ticker.upper(), 0.0)
            if sentiment_analyzer.should_block_buy(ticker, {ticker: ticker_sentiment}):
                logger.warning(f"🛡️ Risk Shield Blocked Buy: Ticker {ticker} has negative news sentiment ({ticker_sentiment:.2f} < -0.70).")
                continue
                
            # Calculate ATR for exits
            atr = risk_manager.calculate_atr(ticker_df)
            if atr <= 0:
                atr = close_prices[ticker].iloc[-1] * 0.02
                
            entry_price = close_prices[ticker].iloc[-1]
            exit_levels = risk_manager.get_exit_levels(entry_price, atr)
            
            # Place order (defaulting to 1 share size as a safety guardrail for slippage measurement)
            qty = 1
            logger.info(f"Placing OCO Bracket Order for {qty} share(s) of {ticker}...")
            executor.place_bracket_order(
                symbol=ticker,
                qty=qty,
                stop_loss_price=exit_levels["stop_loss"],
                take_profit_price=exit_levels["take_profit"]
            )
        else:
            logger.info(f"No entry signals triggered for {ticker}.")

def run_play_by_play_simulation_cli(symbols: list, index_symbol: str, train_size: int, sentiment_file: str, start_date_str: str, end_date_str: str, delay: float, initial_capital: float = 100000.0, max_positions: int = 5):
    """
    Downloads historical data and runs a step-by-step play-by-play simulation trace.
    """
    logger.info("🎬 Initializing play-by-play simulation...")
    
    # 1. Initialize Ingestor and Backtester
    ingestor = AlpacaDataIngestor()
    backtester = WalkForwardBacktester(initial_capital=initial_capital, train_size=train_size, max_positions=max_positions)
    
    # 2. Download historical data (past 2 years)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)
    
    all_symbols = list(set(symbols + [index_symbol]))
    
    logger.info(f"Downloading historical data for simulation: {all_symbols}...")
    df_data = ingestor.get_daily_historical_data(all_symbols, start_date, end_date)
    
    if df_data.empty:
        logger.error("❌ No price data downloaded. Simulation aborted.")
        return

    # Resolve simulation timestamps & dates, and auto collect if missing
    if isinstance(df_data.index, pd.MultiIndex):
        timestamps = df_data.index.get_level_values(1).unique().sort_values()
    else:
        timestamps = df_data.index.unique().sort_values()

    if start_date_str:
        sim_start = pd.to_datetime(start_date_str)
    else:
        sim_start = timestamps[train_size]

    if end_date_str:
        sim_end = pd.to_datetime(end_date_str)
    else:
        sim_end = timestamps[-1]

    auto_collect_sentiment_if_missing(sentiment_file, sim_start, sim_end, timestamps)
        
    # 3. Read mock sentiment data if a file is provided
    sentiment_data = None
    if sentiment_file and os.path.exists(sentiment_file):
        try:
            if sentiment_file.endswith('.json'):
                with open(sentiment_file, 'r', encoding='utf-8') as f:
                    sentiment_data = json.load(f)
                logger.info(f"Loaded structured historical sentiment database from {sentiment_file}")
            else:
                with open(sentiment_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                analyzer = NewsSentimentAnalyzer(use_llm=False)
                news_scores = analyzer.analyze_digest(content)
                logger.info(f"Analyzed news bulletin sentiment scores: {news_scores}")
                
                # Map news to the last 15 days of the simulation date range
                if isinstance(df_data.index, pd.MultiIndex):
                    dates = df_data.index.get_level_values(1).unique().sort_values()
                else:
                    dates = df_data.index.unique().sort_values()
                
                sentiment_data = {}
                for d in dates[-15:]:
                    sentiment_data[d.strftime('%Y-%m-%d')] = news_scores
        except Exception as e:
            logger.error(f"Error loading sentiment file: {e}")
            
    # 4. Run Play-by-play Simulation
    backtester.run_play_by_play_simulation(
        df_data=df_data,
        index_symbol=index_symbol,
        symbols=symbols,
        sentiment_data=sentiment_data,
        start_date_str=start_date_str,
        end_date_str=end_date_str,
        delay=delay
    )

def main():
    parser = argparse.ArgumentParser(description="ChronosBot - Adaptive Quantitative Trading Platform")
    parser.add_argument('--mode', type=str, choices=['backtest', 'trade', 'simulate'], default='backtest',
                        help="Execution mode: 'backtest' (historical simulation), 'trade' (live/paper execution), or 'simulate' (play-by-play simulation)")
    parser.add_argument('--symbols', type=str, default="AAPL,NU,PAYO",
                        help="Comma-separated target trading symbols (default: AAPL,NU,PAYO)")
    parser.add_argument('--index', type=str, default="SPY",
                        help="Index symbol for market regime classification (default: SPY)")
    parser.add_argument('--train-size', type=int, default=252,
                        help="Size of historical training window (default: 252 days)")
    parser.add_argument('--test-size', type=int, default=21,
                        help="Size of testing/fold window for backtests (default: 21 days)")
    parser.add_argument('--loss-limit', type=float, default=0.02,
                        help="Daily loss limit threshold as percentage (default: 0.02 i.e. 2%%)")
    parser.add_argument('--sentiment-file', type=str, default="",
                        help="Path to text file containing latest news bulletin/Slack digest")
    parser.add_argument('--start-date', type=str, default="",
                        help="Start date for simulation replay (YYYY-MM-DD)")
    parser.add_argument('--end-date', type=str, default="",
                        help="End date for simulation replay (YYYY-MM-DD)")
    parser.add_argument('--delay', type=float, default=0.05,
                        help="Delay in seconds between days in simulation replay (default: 0.05)")
    parser.add_argument('--capital', type=float, default=100000.0,
                        help="Initial capital for backtests and simulations in USD (default: 100000.0)")
    parser.add_argument('--max-positions', type=int, default=5,
                        help="Maximum concurrent open positions allowed in portfolio (default: 5)")
    
    args = parser.parse_args()
    
    symbols_list = [s.strip().upper() for s in args.symbols.split(",")]
    
    if args.mode == 'backtest':
        run_historical_backtest(
            symbols=symbols_list,
            index_symbol=args.index,
            train_size=args.train_size,
            test_size=args.test_size,
            sentiment_file=args.sentiment_file,
            initial_capital=args.capital,
            start_date_str=args.start_date,
            end_date_str=args.end_date,
            max_positions=args.max_positions
        )
    elif args.mode == 'trade':
        run_live_trading_cycle(
            symbols=symbols_list,
            index_symbol=args.index,
            train_size=args.train_size,
            loss_limit=args.loss_limit,
            sentiment_file=args.sentiment_file
        )
    elif args.mode == 'simulate':
        run_play_by_play_simulation_cli(
            symbols=symbols_list,
            index_symbol=args.index,
            train_size=args.train_size,
            sentiment_file=args.sentiment_file,
            start_date_str=args.start_date,
            end_date_str=args.end_date,
            delay=args.delay,
            initial_capital=args.capital,
            max_positions=args.max_positions
        )

if __name__ == "__main__":
    main()

