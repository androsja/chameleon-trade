#!/bin/bash
# ChronosBot Daily Trading Runner Script
# Activates the virtual environment and executes a single real-time trading cycle.

# Get the directory of this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Create logs directory if not exists
mkdir -p tmp

echo "=== [$(date)] Starting Daily Trading Cycle ===" >> tmp/daily_trading.log

# Check if virtual environment exists
if [ -d "venv" ]; then
    source venv/bin/activate
else
    echo "Error: Virtual environment (venv) not found. Please set up the environment first." >> tmp/daily_trading.log
    exit 1
fi

# Execute news collector first to gather today's sentiment
python -m src.nlp.news_collector >> tmp/daily_trading.log 2>&1

# Execute trade cycle
python -m src.main --mode trade --symbols "AAPL,MSFT,AMZN,NVDA,GOOGL,META,TSLA,LLY,AVGO,V,JPM,UNH,MA,XOM,JNJ,PG,HD,COST,AMD,NFLX,ADBE,CRM,CVX,MRK,PEP,TMO,KO,WMT,BAC,WFC" --sentiment-file docs/digest_de_noticias.txt >> tmp/daily_trading.log 2>&1

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "=== [$(date)] Trading Cycle Completed Successfully ===" >> tmp/daily_trading.log
    echo "✅ Daily Trading Cycle executed successfully. Log saved to tmp/daily_trading.log."
else
    echo "=== [$(date)] Trading Cycle Failed with Exit Code $EXIT_CODE ===" >> tmp/daily_trading.log
    echo "❌ Daily Trading Cycle failed. Check tmp/daily_trading.log for errors."
fi

exit $EXIT_CODE
