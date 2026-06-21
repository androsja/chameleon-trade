# Development Commands

This document contains a list of runnable commands for development, testing, and operations of ChronosBot.

---

## 1. Operating the NLP News Collector

The news collector fetches RSS feeds from Google News, computes fundamental sentiment, and merges it into the dynamic database file [sentiment_database.json](file:///Users/jflorezgaleano/Documents/JulianFlorez/Trading-long-place/docs/sentiment_database.json).

*   **Fetch news for today (daily cron execution):**
    ```bash
    ./venv/bin/python -m src.nlp.news_collector
    ```
*   **Fetch news for a specific single date:**
    ```bash
    ./venv/bin/python -m src.nlp.news_collector --date 2026-06-16
    ```
*   **Fetch news for a historical range:**
    ```bash
    ./venv/bin/python -m src.nlp.news_collector --from-date 2025-02-15 --to-date 2025-04-15
    ```

---

## 2. Running Simulations and Backtests

> [!IMPORTANT]
> **Operational Guideline:** Always ensure the target date range is populated in the news sentiment database *prior* to running backtests (over 60 days) to allow the **NLP Risk Shield** to evaluate fundamental risk correctly. Short ranges (<= 60 days) will be auto-scraped.

*   **Run a Play-by-Play Simulation (with custom capital & date range):**
    ```bash
    ./venv/bin/python -m src.main --mode simulate --symbols AAPL,NU,PAYO --start-date 2026-05-21 --end-date 2026-06-21 --sentiment-file docs/sentiment_database.json --delay 0.0 --capital 28905.66
    ```
*   **Run a Walk-Forward Historical Backtest (over custom dates):**
    ```bash
    ./venv/bin/python -m src.main --mode backtest --symbols AAPL,NU,PAYO --start-date 2025-01-01 --end-date 2025-12-31 --sentiment-file docs/sentiment_database.json --capital 28905.66
    ```

---

## 3. Running Live / Paper Trading Cycle

Executes the paper trading cycle: fetches current price data, classifies the daily regime, loads the news digest, evaluates entry signals, checks the Sentiment Risk Shield, and submits bracket orders.

*   **Run the daily trade cycle manually:**
    ```bash
    ./venv/bin/python -m src.main --mode trade --symbols AAPL,NU,PAYO --sentiment-file docs/digest_de_noticias.txt
    ```
*   **Run using the automated shell runner:**
    ```bash
    ./run_daily_trading.sh
    ```

---

## 4. Running Unit Tests

The repository features a comprehensive test suite covering the ingestors, ML classification models, sentiment analyzers, strategy triggers, and OCO execution logic.

*   **Discover and run all tests:**
    ```bash
    ./venv/bin/python -m unittest discover -s tests
    ```
