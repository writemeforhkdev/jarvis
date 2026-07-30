# memory/manager.py
#
# WHAT THIS FILE DOES:
# Provides two types of memory for JARVIS:
#
# 1. SHORT-TERM MEMORY (Redis)
#    Like working memory — remembers the current conversation.
#    Automatically expires after 1 hour of inactivity.
#    Used for: conversation history, session context
#
# 2. LONG-TERM MEMORY (ChromaDB)
#    Like permanent memory — remembers across sessions and days.
#    Stores meaning, not just text (vector embeddings).
#    Used for: health history, career advice, preferences, past content
#
# WHY TWO TYPES?
# Short-term: fast, temporary, conversation-scoped
# Long-term: permanent, searchable by meaning, grows over time
#
# WHAT IS A VECTOR EMBEDDING?
# When you store "I prefer Python over Java" in ChromaDB,
# it doesn't store the text — it stores the MEANING as numbers.
# Later when you ask "what language should I use?", ChromaDB
# finds your preference by meaning match, not keyword match.
# That's why it's called a "vector" database.

import redis
import chromadb
import json
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


# ─────────────────────────────────────────────
# SHORT-TERM MEMORY — Redis
# ─────────────────────────────────────────────

class ShortTermMemory:
    """
    Stores conversation history for the current session.
    Data expires automatically — Redis handles cleanup.
    """

    def __init__(self):
        try:
            # Connect to Redis running in Docker on port 6379
            self.client = redis.from_url(
                os.getenv("REDIS_URL", "redis://localhost:6379"),
                decode_responses=True  # Returns strings instead of bytes
            )
            # Test the connection
            self.client.ping()
            self.available = True
            print("[MEMORY] Redis connected ✅")
        except Exception as e:
            print(f"[MEMORY] Redis not available: {e} — running without short-term memory")
            self.available = False

        # How long a session stays alive without activity (seconds)
        # 3600 = 1 hour
        self.session_ttl = 3600

    def save_turn(self, session_id: str, role: str, content: str):
        """
        Saves one message turn to conversation history.

        Args:
            session_id: Unique ID for this conversation
            role: "user" or "assistant"
            content: The message text
        """
        if not self.available:
            return

        key = f"jarvis:session:{session_id}"

        # Get existing history
        existing = self.client.get(key)
        history = json.loads(existing) if existing else []

        # Add new message
        history.append({
            "role": role,
            "content": content[:500],  # Cap at 500 chars to save memory
            "timestamp": datetime.now().isoformat()
        })

        # Keep only last 20 messages
        # Older context is less useful and uses more tokens
        history = history[-20:]

        # Save back with expiry timer
        # setex = set with expiry
        self.client.setex(key, self.session_ttl, json.dumps(history))

    def get_history(self, session_id: str) -> list:
        """
        Returns conversation history for a session.
        Returns empty list if session doesn't exist or Redis is down.
        """
        if not self.available:
            return []

        key = f"jarvis:session:{session_id}"
        existing = self.client.get(key)
        return json.loads(existing) if existing else []

    def format_history_for_prompt(self, session_id: str) -> str:
        """
        Formats conversation history as text to include in LLM prompts.
        This gives the LLM context about what was said earlier.
        """
        history = self.get_history(session_id)
        if not history:
            return ""

        lines = ["Recent conversation:"]
        for turn in history[-6:]:  # Last 6 turns only
            prefix = "User" if turn["role"] == "user" else "JARVIS"
            lines.append(f"  {prefix}: {turn['content'][:150]}")

        return "\n".join(lines)

    def clear_session(self, session_id: str):
        """Clears a conversation session."""
        if not self.available:
            return
        self.client.delete(f"jarvis:session:{session_id}")

    def get_active_sessions(self) -> list:
        """Returns list of active session IDs — useful for debugging."""
        if not self.available:
            return []
        keys = self.client.keys("jarvis:session:*")
        return [k.replace("jarvis:session:", "") for k in keys]


# ─────────────────────────────────────────────
# LONG-TERM MEMORY — ChromaDB
# ─────────────────────────────────────────────

class LongTermMemory:
    """
    Stores memories permanently using vector embeddings.
    Searches by MEANING not keywords.

    Each agent gets its own "collection" (like a folder).
    Collections never mix — GUARDIAN's health data stays
    separate from NEXUS's career data.
    """

    def __init__(self):
        try:
            # Connect to ChromaDB running in Docker on port 8001
            self.client = chromadb.HttpClient(
                host=os.getenv("CHROMA_HOST", "localhost"),
                port=int(os.getenv("CHROMA_PORT", 8001))
            )
            # Test connection by listing collections
            self.client.list_collections()
            self.available = True
            print("[MEMORY] ChromaDB connected ✅")
        except Exception as e:
            print(f"[MEMORY] ChromaDB not available: {e} — running without long-term memory")
            self.available = False

    def get_collection(self, agent_name: str):
        """
        Gets or creates a memory collection for a specific agent.

        Collections are like separate notebooks —
        one for health, one for career, one for content, etc.
        """
        if not self.available:
            return None

        collection_name = f"jarvis_{agent_name.lower()}_memory"
        return self.client.get_or_create_collection(
            name=collection_name,
            # Cosine similarity — finds memories with similar meaning
            metadata={"hnsw:space": "cosine"}
        )

    def remember(self, agent_name: str, text: str,
                 metadata: dict = {}) -> bool:
        """
        Stores a memory in the agent's collection.

        Args:
            agent_name: Which agent is storing this (e.g. "guardian")
            text: The text to remember
            metadata: Extra info like date, category, importance

        Returns:
            True if saved successfully, False if failed
        """
        if not self.available:
            return False

        try:
            collection = self.get_collection(agent_name)

            # Create a unique ID for this memory
            # timestamp + hash prevents duplicates
            memory_id = f"{agent_name}_{datetime.now().timestamp()}"

            collection.add(
                documents=[text],
                metadatas=[{
                    **metadata,
                    "agent": agent_name,
                    "timestamp": datetime.now().isoformat(),
                    "date": datetime.now().strftime("%Y-%m-%d")
                }],
                ids=[memory_id]
            )
            return True

        except Exception as e:
            print(f"[MEMORY] Failed to store memory for {agent_name}: {e}")
            return False

    def recall(self, agent_name: str, query: str,
               n_results: int = 3) -> list:
        """
        Searches memory for content relevant to the query.
        Uses semantic search — finds by MEANING not exact words.

        Args:
            agent_name: Which agent's memory to search
            query: What to search for
            n_results: How many memories to return

        Returns:
            List of relevant memory strings
        """
        if not self.available:
            return []

        try:
            collection = self.get_collection(agent_name)

            # Check if collection has any documents
            if collection.count() == 0:
                return []

            results = collection.query(
                query_texts=[query],
                n_results=min(n_results, collection.count())
            )

            # results["documents"] is a list of lists
            # [0] gets the first (and only) query's results
            return results["documents"][0] if results["documents"] else []

        except Exception as e:
            print(f"[MEMORY] Failed to recall for {agent_name}: {e}")
            return []

    def get_recent(self, agent_name: str, n: int = 5) -> list:
        """
        Gets the most recent memories for an agent.
        Useful for showing history without a specific query.
        """
        if not self.available:
            return []

        try:
            collection = self.get_collection(agent_name)
            if collection.count() == 0:
                return []

            # Get all and return last n
            # ChromaDB doesn't have native "sort by time" so we get all
            results = collection.get()
            docs = results.get("documents", [])
            return docs[-n:] if docs else []

        except Exception as e:
            print(f"[MEMORY] Failed to get recent for {agent_name}: {e}")
            return []

    def count_memories(self, agent_name: str) -> int:
        """Returns how many memories an agent has stored."""
        if not self.available:
            return 0
        try:
            collection = self.get_collection(agent_name)
            return collection.count()
        except:
            return 0

    def get_all_stats(self) -> dict:
        """
        Returns memory stats for all agents.
        Used by SENTINEL for the status dashboard.
        """
        if not self.available:
            return {"status": "offline"}

        stats = {"status": "online", "agents": {}}
        agents = ["aurora", "vector", "echo", "nexus",
                  "guardian", "engine", "radar", "sentinel"]

        for agent in agents:
            stats["agents"][agent] = self.count_memories(agent)

        return stats


# ─────────────────────────────────────────────
# JARVIS MEMORY — Combined Interface
# ─────────────────────────────────────────────

class JARVISMemory:
    """
    Single interface that combines both memory systems.
    This is what agents import and use.

    Usage in any agent:
        from memory.manager import jarvis_memory

        # Store something
        jarvis_memory.remember("guardian", "User prefers vegetarian meals")

        # Search for relevant memories
        past = jarvis_memory.recall("guardian", "what does user eat?")

        # Save conversation turn
        jarvis_memory.save_turn(session_id, "user", message)
    """

    def __init__(self):
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory()

    # Short-term convenience methods
    def save_turn(self, session_id: str, role: str, content: str):
        self.short_term.save_turn(session_id, role, content)

    def get_history(self, session_id: str) -> list:
        return self.short_term.get_history(session_id)

    def format_history(self, session_id: str) -> str:
        return self.short_term.format_history_for_prompt(session_id)

    def clear_session(self, session_id: str):
        self.short_term.clear_session(session_id)

    # Long-term convenience methods
    def remember(self, agent_name: str, text: str, metadata: dict = {}):
        return self.long_term.remember(agent_name, text, metadata)

    def recall(self, agent_name: str, query: str, n: int = 3) -> list:
        return self.long_term.recall(agent_name, query, n)

    def get_recent(self, agent_name: str, n: int = 5) -> list:
        return self.long_term.get_recent(agent_name, n)

    def stats(self) -> dict:
        return self.long_term.get_all_stats()


# Global instance — imported by all agents and the API
jarvis_memory = JARVISMemory()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m memory.manager
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("JARVIS Memory System — Test")
    print("=" * 55)

    memory = JARVISMemory()

    print("\n--- Testing Short-Term Memory (Redis) ---")
    session = "test_session_001"

    memory.save_turn(session, "user", "Maine aaj poha khaya")
    memory.save_turn(session, "assistant", "Great! Poha is a healthy breakfast.")
    memory.save_turn(session, "user", "What should I eat for lunch?")

    history = memory.get_history(session)
    print(f"Saved {len(history)} turns to Redis")
    print(memory.format_history(session))

    print("\n--- Testing Long-Term Memory (ChromaDB) ---")

    # Store some test memories
    memory.remember("guardian",
        "User prefers vegetarian food. Likes poha, dal, sabzi.",
        {"category": "diet_preference"})

    memory.remember("guardian",
        "User goes for 30 minute walks in the morning.",
        {"category": "exercise_habit"})

    memory.remember("nexus",
        "User is an Application Support Engineer targeting AI/MLOps roles.",
        {"category": "career_profile"})

    memory.remember("nexus",
        "User is currently building JARVIS — a local multi-agent AI system.",
        {"category": "current_project"})

    # Test semantic search
    print("\nSearching guardian memory for 'what does user eat':")
    results = memory.recall("guardian", "what does user eat", n=2)
    for r in results:
        print(f"  Found: {r}")

    print("\nSearching nexus memory for 'career transition':")
    results = memory.recall("nexus", "career transition", n=2)
    for r in results:
        print(f"  Found: {r}")

    print("\n--- Memory Stats ---")
    stats = memory.stats()
    print(f"ChromaDB status: {stats['status']}")
    if stats.get("agents"):
        for agent, count in stats["agents"].items():
            if count > 0:
                print(f"  {agent}: {count} memories")

    print("\n✅ Memory system test complete")