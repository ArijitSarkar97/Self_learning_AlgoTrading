"""
Sentiment Analysis Pipeline — scrapes financial news RSS and scores sentiment.
Uses keyword-based scoring (lightweight, no GPU needed).
Can optionally use FinBERT if transformers is installed.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Optional

from config.logging_config import get_logger

logger = get_logger(__name__)

# Keyword-based sentiment lexicon for Indian financial news
BULLISH_WORDS = {
    "rally", "surge", "soar", "breakout", "bullish", "uptrend", "gain",
    "profit", "beat", "outperform", "upgrade", "buy", "accumulate", "strong",
    "momentum", "record high", "growth", "expansion", "positive", "optimistic",
    "recovery", "bounce", "uptick", "green", "all-time high", "overweight",
}

BEARISH_WORDS = {
    "crash", "plunge", "slump", "sell-off", "bearish", "downtrend", "loss",
    "miss", "underperform", "downgrade", "sell", "weak", "correction",
    "decline", "drop", "fall", "negative", "pessimistic", "recession",
    "warning", "risk", "concern", "red", "cut", "underweight", "layoff",
}


def keyword_sentiment(text: str) -> dict:
    """Score sentiment using keyword matching. Returns score in [-1, 1]."""
    text_lower = text.lower()
    words = set(re.findall(r'\b\w+\b', text_lower))
    bigrams = {f"{w1} {w2}" for w1, w2 in zip(text_lower.split(), text_lower.split()[1:])}
    all_tokens = words | bigrams

    bull_hits = all_tokens & BULLISH_WORDS
    bear_hits = all_tokens & BEARISH_WORDS

    bull_count = len(bull_hits)
    bear_count = len(bear_hits)
    total = bull_count + bear_count

    if total == 0:
        return {"score": 0.0, "label": "NEUTRAL", "bull_hits": [], "bear_hits": []}

    score = (bull_count - bear_count) / total
    label = "BULLISH" if score > 0.2 else "BEARISH" if score < -0.2 else "NEUTRAL"

    return {
        "score": round(score, 3),
        "label": label,
        "bull_hits": sorted(bull_hits),
        "bear_hits": sorted(bear_hits),
    }


def fetch_rss_headlines(ticker: str = "", max_items: int = 20) -> list[dict]:
    """
    Fetch financial news headlines from RSS feeds.
    Returns list of {title, link, published, source}.
    """
    import xml.etree.ElementTree as ET
    import urllib.request

    feeds = [
        ("MoneyControl", "https://www.moneycontrol.com/rss/marketreports.xml"),
        ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
        ("LiveMint", "https://www.livemint.com/rss/markets"),
    ]

    headlines = []
    ticker_clean = ticker.replace(".NS", "").replace("NSE:", "").upper()

    for source, url in feeds:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                tree = ET.parse(resp)
                root = tree.getroot()

                for item in root.iter("item"):
                    title_el = item.find("title")
                    link_el = item.find("link")
                    pub_el = item.find("pubDate")

                    if title_el is None:
                        continue
                    title = title_el.text or ""

                    # Filter by ticker if specified
                    if ticker_clean and ticker_clean not in title.upper():
                        continue

                    headlines.append({
                        "title": title.strip(),
                        "link": (link_el.text or "").strip() if link_el is not None else "",
                        "published": (pub_el.text or "").strip() if pub_el is not None else "",
                        "source": source,
                    })

                    if len(headlines) >= max_items:
                        break
        except Exception as e:
            logger.warning(f"RSS fetch failed for {source}: {e}")

    return headlines[:max_items]


def analyze_ticker_sentiment(ticker: str) -> dict:
    """
    Full sentiment analysis for a ticker:
    1. Fetch headlines
    2. Score each headline
    3. Aggregate into overall sentiment
    """
    headlines = fetch_rss_headlines(ticker, max_items=20)

    if not headlines:
        # Try without ticker filter for general market sentiment
        headlines = fetch_rss_headlines("", max_items=15)

    scored = []
    for h in headlines:
        sent = keyword_sentiment(h["title"])
        scored.append({**h, "sentiment": sent})

    if not scored:
        return {
            "ticker": ticker,
            "overall_score": 0,
            "overall_label": "NEUTRAL",
            "headlines_analyzed": 0,
            "headlines": [],
        }

    scores = [s["sentiment"]["score"] for s in scored]
    avg_score = sum(scores) / len(scores)
    overall_label = "BULLISH" if avg_score > 0.15 else "BEARISH" if avg_score < -0.15 else "NEUTRAL"

    return {
        "ticker": ticker,
        "overall_score": round(avg_score, 3),
        "overall_label": overall_label,
        "headlines_analyzed": len(scored),
        "bullish_count": sum(1 for s in scores if s > 0.2),
        "bearish_count": sum(1 for s in scores if s < -0.2),
        "neutral_count": sum(1 for s in scores if -0.2 <= s <= 0.2),
        "headlines": scored[:15],
    }


def get_market_sentiment() -> dict:
    """Get overall market sentiment from general financial news."""
    headlines = fetch_rss_headlines("", max_items=30)

    scored = []
    for h in headlines:
        sent = keyword_sentiment(h["title"])
        scored.append({**h, "sentiment": sent})

    if not scored:
        return {"overall_score": 0, "overall_label": "NEUTRAL", "headlines": []}

    scores = [s["sentiment"]["score"] for s in scored]
    avg = sum(scores) / len(scores)

    return {
        "overall_score": round(avg, 3),
        "overall_label": "BULLISH" if avg > 0.15 else "BEARISH" if avg < -0.15 else "NEUTRAL",
        "headlines_analyzed": len(scored),
        "bullish_count": sum(1 for s in scores if s > 0.2),
        "bearish_count": sum(1 for s in scores if s < -0.2),
        "headlines": scored[:20],
    }
