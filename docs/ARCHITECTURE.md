# System Architecture

## High-Level Design
ChronosBot is an adaptive quantitative trading platform that combines technical analysis (Machine Learning regime classification and indicators) with fundamental analysis (NLP News Sentiment).

```mermaid
graph TD
    A[Google News RSS Feed] -->|news_collector.py| B[(sentiment_database.json)]
    C[Alpaca Market Data API] -->|alpaca_ingestor.py| D[Regime ML Classifier]
    D -->|Regime Signal: Lateral/Bullish/Bearish| E[Strategy Engine]
    B -->|Daily Sentiment Score| F[NLP Risk Shield]
    E -->|Trigger Order| F
    F -->|Blocked if Sentiment < -0.70| G[Log Block]
    F -->|Allowed if Sentiment >= -0.70| H[Alpaca Executor OCO Bracket Order]
```

## Critical Operational Pre-requisite
> [!IMPORTANT]
> **Fundamental News Sentiment Pre-requisite:**
> To ensure the **NLP Risk Shield** works correctly and protects capital during simulations, backtests, or live trading, **the fundamental news sentiment database must be populated first for the target date range**.
> 
> *   **Simulations & Backtests (<= 60 days):** The system automatically checks and triggers the `news_collector` for missing dates.
> *   **Long-Term Backtests (> 60 days):** The news collector must be run manually beforehand to avoid Google News rate limits.
> *   **Live Trading:** A cron job runs the news collector at 15:55 Mon-Fri to output the daily digest before the trading loop runs at 16:10.

## Core Components
1.  **Regime Classifier ([regime_ml.py](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/src/models/regime_ml.py)):** Trains an unsupervised classifier on market index (`SPY`) volatility, returns, and moving averages to classify market regimes.
2.  **Strategy Engine ([strategy/](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/src/strategy/)):** Evaluates buy/sell signals based on regime (Mean Reversion in Lateral, Momentum in Bullish, blocks entries in Bearish).
3.  **NLP News Sentiment Analyzer ([nlp/](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/src/nlp/)):**
    *   [news_collector.py](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/src/nlp/news_collector.py): Scrapes Google News RSS for tickers dynamically and builds the sentiment database.
    *   [sentiment.py](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/src/nlp/sentiment.py): Evaluates combined headline/description polarity and enforces the Conservative Risk-Veto Rule (blocks if any item < -0.70).
4.  **Execution & Risk Management:**
    *   [alpaca_executor.py](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/src/execution/alpaca_executor.py): Placed OCO bracket orders with Take-Profit and Stop-Loss.
    *   [risk.py](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/src/strategy/risk.py): Evaluates ATR-based levels.
