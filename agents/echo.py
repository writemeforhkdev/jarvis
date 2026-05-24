# agents/echo.py
#
# E — ECHO: News & Intelligence Agent
#
# WHAT THIS FILE DOES:
# 1. Connects to free RSS news feeds (no API key needed)
# 2. Fetches the latest headlines across 5 categories
# 3. Uses phi3:mini to summarise them into a clean briefing
# 4. Returns a personalised news brief tailored to your career (AI/MLOps focus)
#
# RSS feeds are like a newspaper's "latest stories" list that any program can read.
# feedparser is the Python library that reads them.

import feedparser          # Reads RSS feeds — installed earlier
import os
from datetime import datetime
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# NEWS SOURCES
# All free, no API key, verified quality sources
# ─────────────────────────────────────────────
FEEDS = {
    "AI & LLM": [
        "https://huggingface.co/blog/feed.xml",
        "https://blogs.microsoft.com/ai/feed/",
    ],
    "Tech & Dev": [
        "https://news.ycombinator.com/rss",       # Hacker News
        "https://dev.to/feed",
    ],
    "Finance & Markets": [
        "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines",
        "https://cointelegraph.com/rss",           # Crypto
    ],
    "Cybersecurity": [
        "https://feeds.feedburner.com/TheHackersNews",
        "https://krebsonsecurity.com/feed/",
    ],
    "Productivity": [
        "https://www.producthunt.com/feed",
    ],
}


class EchoAgent:
    """
    E — ECHO: News & Intelligence Agent

    Fetches headlines from verified RSS sources and
    summarises them into a personalised daily briefing.
    """

    name = "ECHO"
    role = "News & Intelligence"
    version = "1.0.0"

    def __init__(self):
        # Use quality model for summarisation if available
        # Falls back to phi3:mini if QUALITY_MODEL isn't set differently
        self.llm = OllamaLLM(
            model=os.getenv("QUALITY_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

    def fetch_headlines(self, max_per_category: int = 3) -> dict:
        """
        Fetches the latest headlines from all RSS feeds.

        Args:
            max_per_category: How many articles to fetch per category

        Returns:
            Dict of category -> list of article dicts
        """
        all_news = {}

        for category, urls in FEEDS.items():
            articles = []

            for url in urls:
                try:
                    # feedparser.parse() downloads and reads the RSS feed
                    feed = feedparser.parse(url)

                    # feed.entries is a list of articles
                    # We take the first max_per_category from each feed
                    for entry in feed.entries[:max_per_category]:
                        articles.append({
                            "title": entry.get("title", "No title"),
                            # summary can contain HTML tags — we strip them below
                            "summary": entry.get("summary", "")[:200],
                            "link": entry.get("link", ""),
                        })

                except Exception as e:
                    # If one feed fails, skip it and continue with others
                    print(f"[ECHO] Could not fetch {url}: {e}")

            if articles:
                # Deduplicate by title in case two feeds have the same story
                seen = set()
                unique = []
                for a in articles:
                    if a["title"] not in seen:
                        seen.add(a["title"])
                        unique.append(a)

                all_news[category] = unique[:max_per_category]

        return all_news

    def format_for_llm(self, news: dict) -> str:
        """
        Turns the raw news dict into a clean text block
        that the LLM can read and summarise.
        """
        text = ""
        for category, articles in news.items():
            text += f"\n## {category}\n"
            for i, article in enumerate(articles, 1):
                # Strip any HTML tags from the summary
                import re
                clean_summary = re.sub(r'<[^>]+>', '', article['summary'])
                text += f"{i}. {article['title']}\n"
                if clean_summary.strip():
                    text += f"   {clean_summary[:150]}\n"
        return text

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method — called by JARVIS orchestrator.

        Args:
            task: What the user asked (e.g. "What's the news today?")
            context: Extra info from orchestrator (language, timestamp)

        Returns:
            A formatted news briefing as a string
        """
        self.last_run = datetime.now().isoformat()

        print(f"[ECHO] Fetching headlines...")
        news = self.fetch_headlines(max_per_category=3)

        if not news:
            return "ECHO: Could not fetch news right now. Please check your internet connection."

        print(f"[ECHO] Fetched {sum(len(v) for v in news.values())} articles across {len(news)} categories")

        # Format news into text for the LLM
        news_text = self.format_for_llm(news)

        # Language instruction from context
        lang = context.get("language", "english")
        if lang == "hinglish":
            lang_note = "Reply in natural Hinglish — mix Hindi and English casually."
        elif lang == "haryanvi":
            lang_note = "Reply in casual Hinglish with a warm North Indian tone."
        else:
            lang_note = "Reply in clear, professional English."

        # The prompt tells the LLM exactly how to present the briefing
        prompt = f"""You are ECHO, the news and intelligence agent for JARVIS.
You are briefing {os.getenv('USER_NAME', 'Hitesh')}, an Application Support Engineer 
transitioning into AI/MLOps. Highlight stories most relevant to tech, AI, and career growth.

Today's headlines:
{news_text}

Give a concise morning briefing:
- Lead with the single most important story
- Cover each category in 1-2 sentences
- End with one "worth watching" item relevant to AI/MLOps career
- Keep total response under 250 words
{lang_note}"""

        print(f"[ECHO] Summarising with LLM...")
        response = self.llm.invoke(prompt).strip()

        return response

    def health_check(self) -> dict:
        """
        Returns agent status — used by SENTINEL to monitor all agents.
        """
        return {
            "agent": self.name,
            "role": self.role,
            "status": self.status,
            "last_run": self.last_run,
            "error_count": self.error_count,
            "version": self.version,
        }


# Create a single instance that gets imported by the orchestrator
echo_agent = EchoAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.echo
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("ECHO Agent — Live Test")
    print("=" * 55)

    agent = EchoAgent()

    # Test 1: English news request
    print("\nTest 1: English request")
    print("-" * 40)
    result = agent.run(
        task="What's the latest tech and AI news today?",
        context={"language": "english"}
    )
    print(result)

    # Test 2: Hinglish request
    print("\n\nTest 2: Hinglish request")
    print("-" * 40)
    result = agent.run(
        task="Bhai aaj kya news hai tech mein?",
        context={"language": "hinglish"}
    )
    print(result)

    # Test 3: Health check
    print("\n\nTest 3: Health check")
    print("-" * 40)
    print(agent.health_check())