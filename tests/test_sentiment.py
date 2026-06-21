import unittest
import sys
import os

# Ensure the src directory is in the import path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.nlp.sentiment import NewsSentimentAnalyzer

class TestNewsSentimentAnalyzer(unittest.TestCase):
    def setUp(self):
        # We test the local analyzer so it does not depend on internet/keys
        self.analyzer = NewsSentimentAnalyzer(use_llm=False)

    def test_ner_extraction(self):
        """Test that company names are correctly mapped to their ticker symbols."""
        digest = "We are positive on Payoneer and cautious about Nubank. Apple is also mentioned."
        scores = self.analyzer.analyze_digest(digest)
        
        self.assertIn("PAYO", scores)
        self.assertIn("NU", scores)
        self.assertIn("AAPL", scores)

    def test_positive_sentiment(self):
        """Test that positive news generates positive sentiment scores (> 0)."""
        digest = "Apple reports record-breaking sales and tremendous growth."
        scores = self.analyzer.analyze_digest(digest)
        
        self.assertIn("AAPL", scores)
        self.assertGreater(scores["AAPL"], 0.0)

    def test_negative_sentiment(self):
        """Test that negative news generates negative sentiment scores (< 0)."""
        digest = "Tesla faces massive losses and severe drop in demand."
        scores = self.analyzer.analyze_digest(digest)
        
        self.assertIn("TSLA", scores)
        self.assertLess(scores["TSLA"], 0.0)

    def test_risk_shield_trigger_nubank(self):
        """Test the specific high-risk scenario for Nubank (provisions YoY increase)."""
        digest = "Nubank reporta un preocupante incremento de un 75% YoY en las provisiones por pérdidas crediticias."
        scores = self.analyzer.analyze_digest(digest)
        
        self.assertIn("NU", scores)
        # Should be strongly negative (< -0.70)
        self.assertLessEqual(scores["NU"], -0.70)
        
        # Risk shield should block the buy
        should_block = self.analyzer.should_block_buy("NU", scores)
        self.assertTrue(should_block)

    def test_risk_shield_not_trigger_apple(self):
        """Test that a healthy sentiment does not trigger the Risk Shield."""
        scores = {"AAPL": 0.45, "NU": -0.85}
        
        # AAPL should not be blocked
        should_block_aapl = self.analyzer.should_block_buy("AAPL", scores)
        self.assertFalse(should_block_aapl)
        
        # NU should still be blocked
        should_block_nu = self.analyzer.should_block_buy("NU", scores)
        self.assertTrue(should_block_nu)

if __name__ == "__main__":
    unittest.main()
