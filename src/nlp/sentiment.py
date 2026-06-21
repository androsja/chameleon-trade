import os
import re
import json
import logging
import requests
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Standard mapping of common company names to their ticker symbols
COMPANY_TICKER_MAP = {
    "payoneer": "PAYO",
    "nubank": "NU",
    "nuvei": "NVEI",
    "apple": "AAPL",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "microsoft": "MSFT",
    "amazon": "AMZN",
    "tesla": "TSLA",
    "nvidia": "NVDA",
    "meta": "META",
    "facebook": "META",
    "spy": "SPY",
    "s&p 500": "SPY",
    "qqq": "QQQ",
    "nasdaq": "QQQ"
}

# Lexicon words and weights for fallback sentiment analysis
POSITIVE_WORDS = {
    "gain", "profit", "surge", "growth", "beat", "positive", "bullish", "expansion",
    "buyback", "launch", "acquire", "acquisition", "up", "record-breaking", "exceed",
    "ganancia", "crecimiento", "sube", "alza", "positivo", "recompra", "lanzamiento",
    "adquisición", "supera", "bien", "éxito", "exitoso", "optimista"
}

NEGATIVE_WORDS = {
    "loss", "drop", "fall", "miss", "negative", "bearish", "risk", "lawsuit", "deficit",
    "decline", "worrying", "decrease", "pérdida", "cae", "baja", "negativo", "riesgo",
    "demanda", "déficit", "caída", "preocupante", "disminución", "mal", "fracaso", "pesimista",
    "provisions", "provisiones", "bad", "downgrade", "cut", "debt"
}

class NewsSentimentAnalyzer:
    """
    Module 3: News Ingestion and Sentiment Analysis (NLP / LLM).
    Handles parsing of unstructured news bulletins/digests, performs
    Named Entity Recognition (NER) to map companies to tickers,
    and assigns a sentiment score from -1.0 (bearish) to +1.0 (bullish).
    Includes the 'Risk Shield' to veto buy signals if sentiment < -0.70.
    """
    def __init__(self, use_llm: bool = False, provider: str = "gemini"):
        self.use_llm = use_llm
        self.provider = provider.lower()
        
        # Load API keys from environment
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        
        # Auto-configure LLM capability if keys are present
        if self.use_llm:
            if self.provider == "gemini" and not self.gemini_api_key:
                logger.warning("GEMINI_API_KEY not found in environment. Falling back to local analyzer.")
                self.use_llm = False
            elif self.provider == "openai" and not self.openai_api_key:
                logger.warning("OPENAI_API_KEY not found in environment. Falling back to local analyzer.")
                self.use_llm = False
            elif self.provider == "anthropic" and not self.anthropic_api_key:
                logger.warning("ANTHROPIC_API_KEY not found in environment. Falling back to local analyzer.")
                self.use_llm = False
                
        # Load company mappings dynamically from docs/company_mappings.json if available
        self.company_ticker_map = COMPANY_TICKER_MAP
        mapping_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "docs", "company_mappings.json"))
        if os.path.exists(mapping_file):
            try:
                with open(mapping_file, 'r', encoding='utf-8') as f:
                    self.company_ticker_map = json.load(f)
                logger.info(f"Successfully loaded dynamic company mappings from {mapping_file}")
            except Exception as e:
                logger.error(f"Error loading company mappings file: {e}. Using default fallback mappings.")

    def analyze_digest(self, text: str) -> Dict[str, float]:
        """
        Parses unstructured text (such as Slack/Teams channel digests)
        to identify company tickers and calculate their sentiment score.
        
        :param text: Unstructured news text block.
        :return: Dict mapping ticker symbols to sentiment scores (-1.0 to 1.0).
        """
        if not text or not text.strip():
            return {}
            
        if self.use_llm:
            try:
                return self._analyze_with_llm(text)
            except Exception as e:
                logger.error(f"LLM sentiment analysis failed: {e}. Falling back to local lexicon analyzer.")
                
        return self._analyze_with_lexicon(text)

    def _analyze_with_lexicon(self, text: str) -> Dict[str, float]:
        """
        Fallback lexicon-based sentiment analyzer with heuristic NER.
        """
        # Split text into sentences/paragraphs
        sentences = re.split(r'[.!?\n]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        ticker_sentences: Dict[str, list] = {}
        
        # 1. Identify which sentences talk about which tickers (NER)
        for sentence in sentences:
            found_tickers = set()
            sentence_lower = sentence.lower()
            
            # Check for direct uppercase ticker symbols in word boundaries or parentheses
            # e.g. "Payoneer (PAYO)" or "Stock NU drops"
            ticker_candidates = re.findall(r'\b[A-Z]{1,5}\b', sentence)
            for cand in ticker_candidates:
                if cand in self.company_ticker_map.values():
                    found_tickers.add(cand)
            
            # Check for company names/keywords mapping to tickers
            for keyword, ticker in self.company_ticker_map.items():
                if keyword in sentence_lower:
                    found_tickers.add(ticker)
            
            # Record matching sentence for each found ticker
            for ticker in found_tickers:
                if ticker not in ticker_sentences:
                    ticker_sentences[ticker] = []
                ticker_sentences[ticker].append(sentence)
        
        # 2. Compute sentiment for each ticker based on matching sentences
        results = {}
        for ticker, t_sentences in ticker_sentences.items():
            sentence_scores = []
            for s in t_sentences:
                score = self._score_sentence_lexicon(s)
                sentence_scores.append(score)
            
            if sentence_scores:
                # Conservative risk rule: if any single sentence has a severe risk veto (score < -0.70),
                # we prioritize it to activate the Risk Shield. Otherwise, we average the sentiment.
                min_score = min(sentence_scores)
                if min_score < -0.70:
                    results[ticker] = min_score
                else:
                    avg_score = sum(sentence_scores) / len(sentence_scores)
                    results[ticker] = max(-1.0, min(1.0, avg_score))
                
        return results

    def _score_sentence_lexicon(self, sentence: str) -> float:
        """
        Scores a single sentence using lexicon rules.
        """
        s_lower = sentence.lower()
        
        # Check for credit loss provisions increase (Nubank scenario)
        if any(term in s_lower for term in ["provision", "provisión", "provisorias"]) and \
           any(term in s_lower for term in ["credit loss", "pérdida", "mala calidad", "bad debt", "impago", "deuda", "crediticias", "bad-loan", "bad loan"]):
            if any(term in s_lower for term in ["increase", "incremento", "75%", "worrying", "preocupante", "subida", "crecimiento", "up"]):
                return -0.85
                
        # Word counts
        words = re.findall(r'\b\w+\b', s_lower)
        pos_count = sum(1 for w in words if w in POSITIVE_WORDS)
        neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)
        
        # Heuristics for score calculation
        total = pos_count + neg_count
        if total == 0:
            return 0.0
            
        score = (pos_count - neg_count) / total
        
        # Adjust weight slightly based on strong keywords
        if "surge" in s_lower or "record-breaking" in s_lower or "supera" in s_lower:
            score += 0.2
        if "drop" in s_lower or "preocupante" in s_lower or "worrying" in s_lower:
            score -= 0.2
            
        return max(-1.0, min(1.0, score))

    def _analyze_with_llm(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using the specified LLM API.
        """
        prompt = f"""Analyze the following news digest and perform two tasks:
1. Named Entity Recognition (NER): Identify the companies mentioned and map them to their ticker symbols (e.g., Payoneer -> PAYO, Nubank -> NU, Nuvei -> NVEI, Apple -> AAPL, etc.).
2. Sentiment Analysis: Rate the news sentiment for each identified ticker symbol on a continuous scale from -1.0 (extremely bearish/negative) to +1.0 (extremely bullish/positive).

Your response must be a valid JSON object mapping ticker symbols to their sentiment scores, with no other text, markdown formatting, or explanation.
Example Output:
{{
  "PAYO": 0.8,
  "NU": -0.85,
  "AAPL": 0.45
}}

News Digest:
{text}
"""
        if self.provider == "gemini":
            return self._call_gemini_api(prompt)
        elif self.provider == "openai":
            return self._call_openai_api(prompt)
        elif self.provider == "anthropic":
            return self._call_anthropic_api(prompt)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_gemini_api(self, prompt: str) -> Dict[str, float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={self.gemini_api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "responseMimeType": "application/json"
            }
        }
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        res_data = response.json()
        text_response = res_data["candidates"][0]["content"]["parts"][0]["text"]
        return self._parse_json_response(text_response)

    def _call_openai_api(self, prompt: str) -> Dict[str, float]:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0
        }
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        res_data = response.json()
        text_response = res_data["choices"][0]["message"]["content"]
        return self._parse_json_response(text_response)

    def _call_anthropic_api(self, prompt: str) -> Dict[str, float]:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "claude-3-5-sonnet-20241022",
            "max_tokens": 1000,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        res_data = response.json()
        text_response = res_data["content"][0]["text"]
        return self._parse_json_response(text_response)

    def _parse_json_response(self, text: str) -> Dict[str, float]:
        # Clean markdown code block wraps if present
        clean_text = text.strip()
        if clean_text.startswith("```"):
            # Strip ```json or ``` at the start
            clean_text = re.sub(r'^```(?:json)?', '', clean_text)
            # Strip ``` at the end
            clean_text = re.sub(r'```$', '', clean_text)
            clean_text = clean_text.strip()
            
        data = json.loads(clean_text)
        # Ensure values are floats and uppercase keys
        return {str(k).upper(): float(v) for k, v in data.items()}

    def should_block_buy(self, ticker: str, sentiment_scores: Dict[str, float]) -> bool:
        """
        Risk Shield Rule:
        Veto and block buy orders if recent sentiment score is < -0.70.
        
        :param ticker: The ticker symbol to check.
        :param sentiment_scores: The latest dictionary of sentiment scores.
        :return: True if the buy should be blocked, False otherwise.
        """
        score = sentiment_scores.get(ticker.upper(), 0.0)
        if score < -0.70:
            logger.warning(f"🛡️ Risk Shield Activated: Blocking buy for {ticker} (Sentiment: {score:.2f} < -0.70)")
            return True
        return False
