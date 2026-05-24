# agents/radar.py
#
# R — RADAR: Finance & Markets Agent
#
# WHAT THIS FILE DOES:
# 1. Fetches live market data from Yahoo Finance (free, no API key)
# 2. Tracks your personal portfolio (stored locally in JSON)
# 3. Gives daily market summaries — Indian and global markets
# 4. Tracks crypto prices via CoinGecko (free, no API key)
# 5. Helps with budgeting and financial goal tracking
#
# WHY NO API KEY:
# Yahoo Finance and CoinGecko both have free tiers that don't
# require registration. Your financial data never leaves your Mac.

import os
import json
import requests
from datetime import datetime, date
from pathlib import Path
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# MARKET SYMBOLS TO TRACK
# ─────────────────────────────────────────────
# Indian markets
INDIAN_SYMBOLS = {
    "NIFTY 50":  "^NSEI",
    "SENSEX":    "^BSESN",
    "USD/INR":   "INR=X",
}

# Global markets
GLOBAL_SYMBOLS = {
    "S&P 500":   "^GSPC",
    "NASDAQ":    "^IXIC",
    "Gold":      "GC=F",
}

# Top crypto to track
CRYPTO_IDS = ["bitcoin", "ethereum", "solana"]


class RadarAgent:
    """
    R — RADAR: Finance & Markets Agent

    Tracks Indian and global markets, crypto prices,
    and your personal portfolio — all locally stored.
    """

    name = "RADAR"
    role = "Finance & Markets"
    version = "1.0.0"

    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("DEFAULT_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

        # Local file for portfolio and financial goals
        self.finance_log_path = Path("data/finance_logs/finance_log.json")
        self.finance_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.finance_log = self._load_finance_log()

    def _load_finance_log(self) -> dict:
        """Loads portfolio and financial data from disk."""
        if self.finance_log_path.exists():
            with open(self.finance_log_path, "r") as f:
                return json.load(f)
        # Default structure for a new user
        return {
            "portfolio": [],
            "watchlist": ["RELIANCE.NS", "TCS.NS", "INFY.NS"],
            "monthly_budget": {},
            "financial_goals": [],
            "market_snapshots": []
        }

    def _save_finance_log(self):
        """Saves financial data to disk."""
        with open(self.finance_log_path, "w") as f:
            json.dump(self.finance_log, f, indent=2)

    def fetch_yahoo_price(self, symbol: str) -> dict:
        """
        Fetches current price and change for a stock/index symbol
        from Yahoo Finance's free API endpoint.

        Args:
            symbol: Yahoo Finance symbol e.g. "^NSEI" for Nifty 50

        Returns:
            Dict with price, change, change_percent or error
        """
        try:
            # Yahoo Finance has an unofficial but reliable JSON endpoint
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            headers = {
                # Pretend to be a browser — Yahoo blocks plain script requests
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
            }
            response = requests.get(url, headers=headers, timeout=10)
            data = response.json()

            # Navigate the nested JSON structure Yahoo returns
            result = data["chart"]["result"][0]
            meta = result["meta"]

            current_price = meta.get("regularMarketPrice", 0)
            prev_close = meta.get("chartPreviousClose", current_price)
            change = current_price - prev_close
            change_pct = (change / prev_close * 100) if prev_close else 0

            return {
                "symbol": symbol,
                "price": round(current_price, 2),
                "change": round(change, 2),
                "change_pct": round(change_pct, 2),
                "currency": meta.get("currency", ""),
                "status": "ok"
            }

        except Exception as e:
            return {"symbol": symbol, "status": "error", "error": str(e)}

    def fetch_crypto_prices(self) -> list:
        """
        Fetches crypto prices from CoinGecko's free API.
        No API key required.
        """
        try:
            ids = ",".join(CRYPTO_IDS)
            url = f"https://api.coingecko.com/api/v3/simple/price"
            params = {
                "ids": ids,
                "vs_currencies": "usd,inr",
                "include_24hr_change": "true"
            }
            response = requests.get(url, params=params, timeout=10)
            data = response.json()

            results = []
            for coin_id in CRYPTO_IDS:
                if coin_id in data:
                    coin = data[coin_id]
                    results.append({
                        "name": coin_id.capitalize(),
                        "price_usd": coin.get("usd", 0),
                        "price_inr": coin.get("inr", 0),
                        "change_24h": round(coin.get("usd_24h_change", 0), 2)
                    })
            return results

        except Exception as e:
            print(f"[RADAR] Crypto fetch failed: {e}")
            return []

    def get_market_summary(self) -> str:
        """
        Fetches all market data and formats it as text
        for the LLM to analyse and summarise.
        """
        lines = ["Market Data:\n"]

        # Indian markets
        lines.append("Indian Markets:")
        for name, symbol in INDIAN_SYMBOLS.items():
            data = self.fetch_yahoo_price(symbol)
            if data["status"] == "ok":
                arrow = "↑" if data["change"] >= 0 else "↓"
                lines.append(
                    f"  {name}: {data['price']:,.2f} "
                    f"{arrow} {data['change']:+.2f} ({data['change_pct']:+.2f}%)"
                )
            else:
                lines.append(f"  {name}: Data unavailable")

        # Global markets
        lines.append("\nGlobal Markets:")
        for name, symbol in GLOBAL_SYMBOLS.items():
            data = self.fetch_yahoo_price(symbol)
            if data["status"] == "ok":
                arrow = "↑" if data["change"] >= 0 else "↓"
                lines.append(
                    f"  {name}: {data['price']:,.2f} "
                    f"{arrow} {data['change']:+.2f} ({data['change_pct']:+.2f}%)"
                )
            else:
                lines.append(f"  {name}: Data unavailable")

        # Crypto
        crypto = self.fetch_crypto_prices()
        if crypto:
            lines.append("\nCrypto (USD):")
            for coin in crypto:
                arrow = "↑" if coin["change_24h"] >= 0 else "↓"
                lines.append(
                    f"  {coin['name']}: ${coin['price_usd']:,.2f} "
                    f"{arrow} {coin['change_24h']:+.2f}% | "
                    f"₹{coin['price_inr']:,.0f}"
                )

        return "\n".join(lines)

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method called by JARVIS orchestrator.
        Fetches market data and generates a financial briefing.
        """
        self.last_run = datetime.now().isoformat()

        print(f"[RADAR] Fetching market data...")
        market_data = self.get_market_summary()
        print(f"[RADAR] Market data fetched.")

        # Save a snapshot
        self.finance_log["market_snapshots"].append({
            "timestamp": self.last_run,
            "summary": market_data[:500]
        })
        # Keep only last 30 snapshots
        self.finance_log["market_snapshots"] = \
            self.finance_log["market_snapshots"][-30:]
        self._save_finance_log()

        lang = context.get("language", "english")
        if lang in ["hinglish", "haryanvi"]:
            lang_note = "Reply in Hinglish — casual, like a friend discussing markets over chai."
        else:
            lang_note = "Reply in clear English. Be specific about numbers."

        prompt = f"""You are RADAR, the finance and markets agent for JARVIS.
You are briefing {os.getenv('USER_NAME', 'Hitesh')}, based in India.
Focus on Indian markets first, then global context.

{market_data}

User asked: "{task}"

Give a concise market briefing:
- Lead with Indian market performance (Nifty, Sensex)
- Mention USD/INR for context
- Cover global markets briefly
- Give crypto summary
- End with one actionable insight or thing to watch
- Keep under 200 words
{lang_note}"""

        response = self.llm.invoke(prompt).strip()
        return response

    def health_check(self) -> dict:
        """Returns agent status for SENTINEL."""
        return {
            "agent": self.name,
            "role": self.role,
            "status": self.status,
            "last_run": self.last_run,
            "error_count": self.error_count,
            "version": self.version,
        }


# Single instance imported by orchestrator
radar_agent = RadarAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.radar
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("RADAR Agent — Live Market Test")
    print("=" * 55)

    agent = RadarAgent()

    tests = [
        ("How are Indian markets doing today?", "english"),
        ("Bhai, aaj market kaisa hai? Bitcoin bhi bata", "hinglish"),
    ]

    for task, lang in tests:
        print(f"\n{'─'*55}")
        print(f"YOU: {task}")
        print(f"{'─'*55}")
        result = agent.run(task=task, context={"language": lang})
        print(f"RADAR: {result}")

    print(f"\nFinance log saved to: data/finance_logs/finance_log.json")