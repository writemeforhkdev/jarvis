# agents/aurora.py
#
# A — AURORA: Content Creation Agent
#
# WHAT THIS FILE DOES:
# 1. Reads your writing samples to learn your voice and style
# 2. Creates LinkedIn posts, Twitter/X threads, emails, blogs
# 3. Manages a content calendar (stored locally)
# 4. Repurposes content across formats
# 5. Suggests content ideas based on your career and ECHO's news
#
# The more writing samples you give her, the more she sounds like YOU.

import os
import json
from datetime import datetime, date
from pathlib import Path
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()

# Content type configurations
# Each type has a specific format, length and tone instruction
CONTENT_TYPES = {
    "linkedin_post": {
        "format": "LinkedIn post",
        "length": "150-300 words",
        "style": "Professional but personal. Start with a hook. End with a question or CTA. Use line breaks for readability. No hashtag spam — max 3 relevant hashtags.",
    },
    "twitter_thread": {
        "format": "Twitter/X thread",
        "length": "5-7 tweets, each under 280 characters",
        "style": "Punchy. Each tweet standalone but connected. Number them (1/7, 2/7 etc). First tweet is the hook.",
    },
    "email": {
        "format": "Professional email",
        "length": "100-200 words",
        "style": "Clear subject line. Direct opening. One main point. Clear call to action. Professional but warm.",
    },
    "blog_post": {
        "format": "Blog article",
        "length": "400-600 words",
        "style": "Conversational. Subheadings every 150 words. Practical takeaways. Personal story woven in.",
    },
    "bio": {
        "format": "Professional bio",
        "length": "80-120 words",
        "style": "Third person. Lead with current role. Include transition story. End with personal touch.",
    },
}


class AuroraAgent:
    """
    A — AURORA: Content Creation Agent

    Writes content that sounds like you — not like a generic AI.
    Learns from your writing samples and improves over time.
    """

    name = "AURORA"
    role = "Content Creation"
    version = "1.0.0"

    def __init__(self):
        # Use quality model for writing — better output
        self.llm = OllamaLLM(
            model=os.getenv("QUALITY_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

        # Paths
        self.samples_path = Path("data/raw/my_writing_samples.txt")
        self.content_log_path = Path("data/content_drafts/content_log.json")
        self.content_log_path.parent.mkdir(parents=True, exist_ok=True)

        # Load content history
        self.content_log = self._load_content_log()

    def _load_content_log(self) -> dict:
        """Loads history of content created."""
        if self.content_log_path.exists():
            with open(self.content_log_path, "r") as f:
                return json.load(f)
        return {"drafts": [], "published": [], "ideas": []}

    def _save_content_log(self):
        """Saves content log to disk."""
        with open(self.content_log_path, "w") as f:
            json.dump(self.content_log, f, indent=2)

    def load_writing_samples(self) -> str:
        """
        Loads your personal writing samples.
        These teach AURORA your voice and style.
        """
        if self.samples_path.exists():
            content = self.samples_path.read_text().strip()
            if content and not content.startswith("[Paste"):
                return content[:2000]
        return """Writing style (default profile for Hitesh):
- Direct and confident tone
- Mixes technical content with personal journey
- Uses simple, clear language
- Occasionally uses Hinglish for warmth
- Likes to end with questions that invite engagement
- Tells story of career transition honestly
- Values authenticity over polish"""

    def detect_content_type(self, task: str) -> str:
        """
        Detects what type of content the user wants to create.
        Returns a key from CONTENT_TYPES dict.
        """
        task_lower = task.lower()

        if any(w in task_lower for w in ["linkedin", "li post", "linkedin post"]):
            return "linkedin_post"
        elif any(w in task_lower for w in ["tweet", "twitter", "thread", "x post"]):
            return "twitter_thread"
        elif any(w in task_lower for w in ["email", "mail", "message to"]):
            return "email"
        elif any(w in task_lower for w in ["blog", "article", "write about"]):
            return "blog_post"
        elif any(w in task_lower for w in ["bio", "about me", "profile"]):
            return "bio"
        else:
            # Default to LinkedIn post — most common request
            return "linkedin_post"

    def save_draft(self, content_type: str, task: str, draft: str):
        """Saves created content to the local content log."""
        self.content_log["drafts"].append({
            "date": datetime.now().isoformat(),
            "type": content_type,
            "request": task[:100],
            "draft": draft,
            "status": "draft"
        })
        # Keep last 100 drafts
        self.content_log["drafts"] = self.content_log["drafts"][-100:]
        self._save_content_log()

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method called by JARVIS orchestrator.
        Detects content type, loads writing style, generates content.
        """
        self.last_run = datetime.now().isoformat()

        # Figure out what type of content is needed
        content_type = self.detect_content_type(task)
        type_config = CONTENT_TYPES[content_type]
        print(f"[AURORA] Content type: {content_type}")

        # Load writing samples to guide the style
        writing_samples = self.load_writing_samples()

        # Career context — AURORA knows your story
        career_context = """
User profile:
- Name: Hitesh Goswami
- Current role: Application Support Engineer  
- Journey: Transitioning into AI/MLOps Engineering
- Currently building: JARVIS — a local multi-agent AI system using LangGraph, 
  Ollama, FastAPI and Docker. Runs 100% on MacBook Air M4. No cloud AI used.
- This project demonstrates: Python, LangGraph, FastAPI, Docker, LLM fine-tuning
- Tone: Authentic, technical but accessible, shares the learning journey honestly
"""

        lang = context.get("language", "english")
        if lang in ["hinglish", "haryanvi"]:
            lang_note = "Write primarily in English (for professional content) but you may add ONE warm Hinglish phrase if it fits naturally. Keep it professional overall."
        else:
            lang_note = "Write in professional English."

        prompt = f"""You are AURORA, the content creation agent for JARVIS.
You write content that sounds authentically like the user — not like a generic AI.

User's writing style and samples:
{writing_samples}

{career_context}

Content request: "{task}"

Create a {type_config['format']}:
- Length: {type_config['length']}
- Style: {type_config['style']}
- Write in the user's voice based on the samples above
- Make it feel personal and authentic, not corporate or generic
- Reference the JARVIS project if it fits naturally (it's the strongest portfolio piece)
{lang_note}

Output ONLY the final content — no explanations, no "here is your post:", just the content itself."""

        response = self.llm.invoke(prompt).strip()

        # Save the draft
        self.save_draft(content_type, task, response)
        print(f"[AURORA] Draft saved to content log.")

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
aurora_agent = AuroraAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.aurora
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("AURORA Agent — Content Creation Test")
    print("=" * 55)

    agent = AuroraAgent()

    tests = [
        (
            "Write a LinkedIn post about building JARVIS — my local AI assistant project",
            "english"
        ),
        (
            "Write a Twitter thread about why I chose to run AI locally instead of using ChatGPT",
            "english"
        ),
        (
            "Bhai, LinkedIn ke liye ek post likh — about my journey from support engineer to AI builder",
            "hinglish"
        ),
    ]

    for task, lang in tests:
        print(f"\n{'─'*55}")
        print(f"YOU: {task}")
        print(f"{'─'*55}")
        result = agent.run(task=task, context={"language": lang})
        print(f"\nAURORA:\n{result}")
        print()

    print(f"\nDrafts saved to: data/content_drafts/content_log.json")