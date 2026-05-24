# orchestrator/intent_classifier.py
#
# WHAT THIS FILE DOES:
# This is the first thing that runs when you say something to JARVIS.
# It reads your message and returns which agent(s) should handle it.
#
# HOW IT WORKS:
# We give the local LLM (phi3:mini) a very specific instruction:
# "Read this message, return ONLY the agent names, nothing else."
# The LLM is smart enough to map meaning to the right agent.
#
# Example:
#   You say: "Bhai, aaj ka news kya hai aur market kaisa hai?"
#   This returns: ["echo", "radar"]

from langchain_ollama import OllamaLLM
import os
from dotenv import load_dotenv

# Load all values from your .env file into memory
# After this line, os.getenv("DEFAULT_MODEL") returns "phi3:mini"
load_dotenv()

# Create a connection to your locally running LLM
# This talks to Ollama on port 11434 — the server you keep open in Tab 1
llm = OllamaLLM(
    model=os.getenv("DEFAULT_MODEL", "phi3:mini"),
    base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
)

# The only valid agent names — used to filter the LLM's response
VALID_AGENTS = [
    "aurora",    # Content creation
    "vector",    # Security
    "echo",      # News & intel
    "nexus",     # Career & growth
    "guardian",  # Health & wellness
    "engine",    # Tasks & automation
    "radar",     # Finance & markets
    "sentinel"   # System monitor
]

def classify_intent(user_input: str) -> list:
    """
    Takes the user's message, asks the LLM which agents should handle it,
    and returns a clean list of valid agent names.
    """

    # The prompt is the instruction we give the LLM
    # Key principle: the more specific and constrained the instruction,
    # the more reliable and predictable the output
    prompt = f"""You are a routing system for JARVIS, a personal AI assistant.

Your ONLY job: read the user message and return agent names that should handle it.
Return ONLY a comma-separated list of agent names. Nothing else. No explanation.

Agents and their jobs:
- aurora: writing, content creation, LinkedIn posts, blogs, emails
- vector: security, privacy, system safety, passwords
- echo: news, current events, tech updates, AI research
- nexus: career advice, upskilling, certifications, CV, interviews
- guardian: health, food, nutrition, exercise, mental wellness, sleep
- engine: tasks, reminders, scheduling, automation, calendar
- radar: finance, money, markets, stocks, crypto, budget
- sentinel: system status, agent health, JARVIS status check

User message: "{user_input}"

Respond with agent names only. Examples:
echo,radar
guardian
aurora
nexus,echo"""

    # Send the prompt to phi3:mini and get a response
    response = llm.invoke(prompt)

    # Clean the response — remove spaces, make lowercase
    response = response.strip().lower()

    # Turn "echo,radar" into ["echo", "radar"]
    detected = [name.strip() for name in response.split(",")]

    # Only keep names that actually exist in our agent list
    # This stops the LLM from inventing agent names
    valid = [name for name in detected if name in VALID_AGENTS]

    # If nothing valid came back, default to echo (news is a safe fallback)
    if not valid:
        print(f"[JARVIS] Classifier returned unexpected value: '{response}' — defaulting to echo")
        valid = ["echo"]

    print(f"[JARVIS] '{user_input[:50]}' → {valid}")
    return valid


# ─────────────────────────────────────────────
# QUICK TEST
# Run this file directly from VS Code terminal:
#   python orchestrator/intent_classifier.py
# ─────────────────────────────────────────────
if __name__ == "__main__":

    test_messages = [
        "What's the AI news today?",
        "Bhai, market kaisa hai aaj?",
        "Write a LinkedIn post about my JARVIS project",
        "What should I learn to become an MLOps engineer?",
        "Maine aaj poha aur chai khaya, log it",
        "Schedule a deep work block at 9am tomorrow",
        "Is the system running okay?",
        "Good morning, give me my full briefing",
    ]

    print("=" * 50)
    print("JARVIS Intent Classifier — Test Run")
    print("=" * 50 + "\n")

    for msg in test_messages:
        result = classify_intent(msg)
        print(f"  Input : {msg}")
        print(f"  Agents: {result}")
        print()