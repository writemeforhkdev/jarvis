# orchestrator/jarvis.py
#
# WHAT THIS FILE DOES:
# This is the main JARVIS brain. It:
#   1. Takes your message
#   2. Detects your language (English / Hinglish / Haryanvi)
#   3. Calls the intent classifier to find which agents to use
#   4. Runs each agent and collects their responses
#   5. Combines everything into one clean reply
#
# Right now agents 2-8 are "stubs" — they return placeholder responses.
# We'll replace them one by one in Phase 4.
# This lets us test the full pipeline TODAY without waiting to build all 8 agents.


from orchestrator.intent_classifier import classify_intent
from langchain_ollama import OllamaLLM
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

# The LLM used for combining multiple agent responses into one reply
llm = OllamaLLM(
    model=os.getenv("DEFAULT_MODEL", "phi3:mini"),
    base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
)

# ─────────────────────────────────────────────
# LANGUAGE DETECTION
# Checks your message for Hinglish/Haryanvi words
# so JARVIS can reply in the same language you used
# ─────────────────────────────────────────────

# Common Hinglish words — if 2+ appear, we switch to Hinglish mode
HINGLISH_WORDS = [
    'bhai', 'yaar', 'kya', 'hai', 'nahi', 'haan', 'aaj', 'kal',
    'matlab', 'bata', 'kar', 'ho', 'hua', 'tera', 'mera', 'khaya',
    'maine', 'kaisa', 'karo', 'theek', 'acha', 'sun', 'bol', 'ja'
]

# Haryanvi-specific words
HARYANVI_WORDS = [
    'ke', 'mhare', 'thara', 'ghani', 'khaan', 'aale', 'bhail', 'chad'
]

def detect_language(text: str) -> str:
    """
    Detects whether the message is English, Hinglish, or Haryanvi.
    Returns a string used to instruct agents on how to respond.
    """
    text_lower = text.lower()
    words = text_lower.split()

    # Check for Devanagari script (actual Hindi characters like क, ख, ग)
    has_devanagari = any('\u0900' <= c <= '\u097F' for c in text)

    # Count matching words
    hinglish_count = sum(1 for w in words if w in HINGLISH_WORDS)
    haryanvi_count = sum(1 for w in words if w in HARYANVI_WORDS)

    if haryanvi_count >= 2:
        return "haryanvi"
    elif hinglish_count >= 2 or has_devanagari:
        return "hinglish"
    else:
        return "english"

def get_language_instruction(language: str) -> str:
    """
    Returns the instruction to add to agent prompts based on detected language.
    """
    if language == "haryanvi":
        return "Reply in casual Hinglish with a warm Haryanvi flavour — like talking to a dost from Haryana."
    elif language == "hinglish":
        return "Reply in natural Hinglish — mix Hindi and English the way North Indians naturally speak."
    else:
        return "Reply in clear, professional English."

# ─────────────────────────────────────────────
# AGENT STUBS
# These are temporary placeholder functions.
# Each returns a fake response for now.
# In Phase 4 we replace them with real agents.
# ─────────────────────────────────────────────

def run_stub_agent(agent_name: str, task: str, language_instruction: str) -> str:
    """
    A stub that uses the LLM to generate a basic response
    as if it were that agent. Not the full agent — just enough
    to test the complete pipeline end to end.
    """

    # Each agent gets a short personality description
    agent_personas = {
        "aurora":   "a content creation specialist who writes posts, emails and blogs",
        "vector":   "a cybersecurity expert who monitors system safety and privacy",
        "echo":     "a news analyst who summarises the latest in tech, AI, and finance",
        "nexus":    "a career coach helping an Application Support Engineer move into AI/MLOps",
        "guardian": "a health and wellness coach tracking nutrition, fitness and mental health",
        "engine":   "a productivity assistant managing tasks, schedules and automations",
        "radar":    "a finance analyst tracking markets, crypto, and personal budget",
        "sentinel": "a system monitor checking that all JARVIS agents are healthy and running",
    }

    persona = agent_personas.get(agent_name, "a helpful AI assistant")

    prompt = f"""You are {agent_name.upper()}, {persona}, part of the JARVIS AI system.
The user's name is {os.getenv('USER_NAME', 'Hitesh')}.
Keep your response concise — 3 to 5 sentences maximum.
{language_instruction}

User's request: {task}

Your response:"""

    return llm.invoke(prompt).strip()

# ─────────────────────────────────────────────
# MAIN JARVIS FUNCTION
# This is what the API and CLI will call
# ─────────────────────────────────────────────

def ask_jarvis(user_input: str) -> dict:
    """
    The main entry point for all JARVIS interactions.

    Args:
        user_input: What the user said or typed

    Returns:
        A dict with the response and metadata
    """

    print(f"\n[JARVIS] ── New request ──────────────────")
    print(f"[JARVIS] Input: {user_input}")

    # Step 1: Detect language
    language = detect_language(user_input)
    lang_instruction = get_language_instruction(language)
    print(f"[JARVIS] Language detected: {language}")

    # Step 2: Find which agents should respond
    active_agents = classify_intent(user_input)
    print(f"[JARVIS] Active agents: {active_agents}")


    # Step 3: Run each agent and collect responses
    agent_outputs = {}
    for agent_name in active_agents:
        print(f"[JARVIS] Running {agent_name.upper()}...")
        try:
            # ECHO — real agent
# ECHO — real agent
            if agent_name == "echo":
                from agents.echo import echo_agent
                output = echo_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            # GUARDIAN — real agent
            elif agent_name == "guardian":
                from agents.guardian import guardian_agent
                output = guardian_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            # NEXUS — real agent
            elif agent_name == "nexus":
                from agents.nexus import nexus_agent
                output = nexus_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            elif agent_name == "radar":
                from agents.radar import radar_agent
                output = radar_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            elif agent_name == "aurora":
                from agents.aurora import aurora_agent
                output = aurora_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            elif agent_name == "engine":
                from agents.engine import engine_agent
                output = engine_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            elif agent_name == "vector":
                from agents.vector import vector_agent
                output = vector_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            elif agent_name == "sentinel":
                from agents.sentinel import sentinel_agent
                output = sentinel_agent.run(
                    task=user_input,
                    context={"language": language}
                )
            else:
                # All other agents still use the stub for now
                output = run_stub_agent(agent_name, user_input, lang_instruction)

            agent_outputs[agent_name] = output
            print(f"[JARVIS] {agent_name.upper()} done.")
        except Exception as e:
            agent_outputs[agent_name] = f"[{agent_name.upper()} encountered an error: {str(e)}]"
            print(f"[JARVIS] {agent_name.upper()} failed: {e}")

    # Step 4: If only one agent responded, return directly — no need to combine
    if len(agent_outputs) == 1:
        final_response = list(agent_outputs.values())[0]

    else:
        # Step 5: Multiple agents responded — combine into one natural reply
        print(f"[JARVIS] Combining {len(agent_outputs)} agent responses...")

        # Format all agent outputs for the synthesiser
        combined = "\n\n".join([
            f"[{name.upper()}]: {output}"
            for name, output in agent_outputs.items()
        ])

        synthesis_prompt = f"""You are JARVIS, a personal AI assistant.
Multiple specialist agents have each provided a response to the user's message.
Combine them into ONE natural, conversational reply.
Do not mention the agents by name. Just speak as JARVIS.
Be concise. No bullet points unless it genuinely helps clarity.
{lang_instruction}

Agent responses to combine:
{combined}

Your combined response as JARVIS:"""

        final_response = llm.invoke(synthesis_prompt).strip()

    print(f"[JARVIS] ── Response ready ───────────────\n")

    # Return everything — the API and CLI will use different parts of this
    return {
        "response": final_response,
        "agents_used": active_agents,
        "language_detected": language,
        "timestamp": datetime.now().isoformat(),
        "agent_outputs": agent_outputs   # Individual outputs for debugging
    }


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python orchestrator/jarvis.py
# ─────────────────────────────────────────────
if __name__ == "__main__":

    test_inputs = [
        "What's the latest AI news today?",
        "Bhai, LinkedIn ke liye ek post likh mere JARVIS project ke baare mein",
        "Good morning JARVIS, give me my briefing",
    ]

    for query in test_inputs:
        print("\n" + "=" * 55)
        print(f"YOU: {query}")
        print("=" * 55)
        result = ask_jarvis(query)
        print(f"\nJARVIS: {result['response']}")
        print(f"\n[Agents: {result['agents_used']} | Lang: {result['language_detected']}]")