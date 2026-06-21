import os
import re
import sys
import json
import logging
import argparse
from datetime import datetime, timedelta
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Dict, List, Any, Optional

# Ensure project src is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.nlp.sentiment import NewsSentimentAnalyzer

logger = logging.getLogger("NewsCollector")

def clean_html(text: str) -> str:
    """
    Strips HTML tags and decodes common HTML entities.
    """
    if not text:
        return ""
    clean = re.sub(r'<[^>]*>', '', text)
    clean = clean.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"').replace('&#39;', "'")
    return clean.strip()

def fetch_google_news_rss(query: str, after_date: str, before_date: str) -> List[Dict[str, str]]:
    """
    Fetches news articles from Google News RSS search for a given query and date range.
    """
    # Safe query formatting for Google News RSS
    search_q = f"{query} after:{after_date} before:{before_date}"
    safe_query = urllib.parse.quote_plus(search_q)
    url = f"https://news.google.com/rss/search?q={safe_query}&hl=en-US&gl=US&ceid=US:en"
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    try:
        logger.info(f"Fetching news from RSS: after={after_date}, before={before_date}...")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        items = []
        for item in root.findall('.//item'):
            title = item.find('title')
            description = item.find('description')
            pub_date = item.find('pubDate')
            link = item.find('link')
            
            title_text = title.text if title is not None else ""
            desc_text = clean_html(description.text) if description is not None else ""
            link_text = link.text if link is not None else ""
            
            items.append({
                "title": title_text,
                "description": desc_text,
                "pub_date": pub_date.text if pub_date is not None else "",
                "link": link_text
            })
        logger.info(f"Retrieved {len(items)} articles.")
        return items
    except Exception as e:
        logger.error(f"Error fetching RSS for query '{query}' ({after_date} to {before_date}): {e}")
        return []

def run_news_collector(from_date_str: str, to_date_str: str):
    """
    Main collector script logic.
    """
    # 1. Resolve paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    mapping_file = os.path.join(project_root, "docs", "company_mappings.json")
    database_file = os.path.join(project_root, "docs", "sentiment_database.json")
    bulletin_file = os.path.join(project_root, "docs", "digest_de_noticias.txt")
    
    # 2. Load mappings
    if not os.path.exists(mapping_file):
        logger.error(f"Mappings file not found: {mapping_file}. Collector aborted.")
        return
        
    with open(mapping_file, 'r', encoding='utf-8') as f:
        company_ticker_map = json.load(f)
        
    # Extract unique company names (keys in mappings) to build our query
    # Keep it clean and avoid double-counting
    company_names = list(set([k.lower() for k in company_ticker_map.keys()]))
    # Filter out short abbreviations (like NU or PAYO) to prevent false positives in Google search,
    # prioritizing longer keywords
    search_keywords = [k for k in company_names if len(k) > 4]
    if not search_keywords:
        search_keywords = company_names
        
    # Split keywords into chunks of 8 to prevent URL length limits
    chunk_size = 8
    queries = []
    for i in range(0, len(search_keywords), chunk_size):
        chunk = search_keywords[i:i+chunk_size]
        query = " OR ".join(f'"{kw}"' for kw in chunk)
        queries.append(query)
    
    # 3. Parse date range
    start_date = datetime.strptime(from_date_str, "%Y-%m-%d")
    end_date = datetime.strptime(to_date_str, "%Y-%m-%d")
    
    # Load existing database to merge new entries
    sentiment_db = {}
    if os.path.exists(database_file):
        try:
            with open(database_file, 'r', encoding='utf-8') as f:
                sentiment_db = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read existing database file: {e}. Starting fresh.")
            
    analyzer = NewsSentimentAnalyzer(use_llm=False)
    
    # 4. Loop day-by-day
    current_day = start_date
    today_str = datetime.now().strftime("%Y-%m-%d")
    
    daily_bulletins = []
    
    while current_day <= end_date:
        day_str = current_day.strftime("%Y-%m-%d")
        next_day_str = (current_day + timedelta(days=1)).strftime("%Y-%m-%d")
        
        logger.info(f"=== PROCESSING DATE: {day_str} ===")
        
        raw_articles = []
        for q in queries:
            raw_articles.extend(fetch_google_news_rss(q, day_str, next_day_str))
            
        # De-duplicate articles by link to avoid double parsing
        seen_links = set()
        articles = []
        for art in raw_articles:
            link = art.get("link")
            if link not in seen_links:
                seen_links.add(link)
                articles.append(art)
        
        # Track sentiment scores parsed for this specific day: ticker -> list of scores
        day_scores: Dict[str, List[float]] = {}
        day_bulletin_lines = []
        
        for art in articles:
            combined_text = f"{art['title']}\n{art['description']}"
            scores = analyzer.analyze_digest(combined_text)
            
            # Record scores
            for ticker, score in scores.items():
                if ticker not in day_scores:
                    day_scores[ticker] = []
                day_scores[ticker].append(score)
                
                # Keep a bullet trace of matching articles for the digest
                day_bulletin_lines.append(f"- {ticker} ({score:+.2f}): {art['title']} ({art['link']})")
                
        # Resolve aggregate score for each ticker using the conservative risk rule
        if day_scores:
            sentiment_db[day_str] = {}
            for ticker, scores_list in day_scores.items():
                min_score = min(scores_list)
                if min_score < -0.70:
                    sentiment_db[day_str][ticker] = min_score
                else:
                    avg_score = sum(scores_list) / len(scores_list)
                    sentiment_db[day_str][ticker] = round(max(-1.0, min(1.0, avg_score)), 2)
            logger.info(f"Final sentiment metrics for {day_str}: {sentiment_db[day_str]}")
            
            # If we are collecting today's news, keep these bulletin lines
            if day_str == today_str:
                daily_bulletins.extend(day_bulletin_lines)
                
        current_day += timedelta(days=1)
        
    # 5. Save database back to disk
    with open(database_file, 'w', encoding='utf-8') as f:
        json.dump(sentiment_db, f, indent=2)
    logger.info(f"Successfully saved merged sentiment database to {database_file}")
    
    # 6. If processing today's date, update the daily digest text file
    if daily_bulletins:
        bulletin_content = []
        bulletin_content.append(f"DIARIO DE NOTICIAS DE MERCADO (CANAL DE EVENTOS CHRONOS) — {today_str}")
        bulletin_content.append("="*78)
        bulletin_content.extend(daily_bulletins)
        bulletin_content.append("="*78)
        
        with open(bulletin_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(bulletin_content) + "\n")
        logger.info(f"Successfully updated daily news digest in {bulletin_file}")

def main():
    parser = argparse.ArgumentParser(description="ChronosBot AI News Collector - Gathers and parses fundamental sentiment.")
    parser.add_argument('--date', type=str, default="",
                        help="Specific single date to collect news for (YYYY-MM-DD). Default: today.")
    parser.add_argument('--from-date', type=str, default="",
                        help="Start date of historical collection range (YYYY-MM-DD)")
    parser.add_argument('--to-date', type=str, default="",
                        help="End date of historical collection range (YYYY-MM-DD)")
    
    args = parser.parse_args()
    
    # Resolve dates
    if args.from_date and args.to_date:
        from_d = args.from_date
        to_d = args.to_date
    elif args.date:
        from_d = args.date
        to_d = args.date
    else:
        # Default to today
        today = datetime.now().strftime("%Y-%m-%d")
        from_d = today
        to_d = today
        
    run_news_collector(from_d, to_d)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
