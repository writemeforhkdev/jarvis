# agents/guardian.py
#
# G — GUARDIAN: Health & Wellbeing Agent
#
# WHAT THIS FILE DOES:
# 1. Logs your meals, workouts, mood and sleep to a local JSON file
# 2. Tracks your daily nutrition (calories, protein, carbs, fats)
# 3. Gives health advice, meal suggestions and workout plans
# 4. Checks in on your mental wellbeing
# 5. Generates weekly health summaries
#
# ALL DATA stays on your Mac — stored in data/health_logs/health_log.json
# No health data ever leaves your machine.

import json
import os
import re
from datetime import datetime, date
from pathlib import Path
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()


class GuardianAgent:
    """
    G — GUARDIAN: Health & Wellbeing Agent

    Tracks physical and mental health.
    Stores all data locally in a JSON file.
    Never judgmental — always encouraging.
    """

    name = "GUARDIAN"
    role = "Health & Wellbeing"
    version = "1.0.0"

    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("DEFAULT_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

        # Path where health data is stored
        # Path() creates the path object, .parent is the folder
        self.log_path = Path("data/health_logs/health_log.json")

        # Create the folder if it doesn't exist yet
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        # Load existing health log from disk, or start a fresh one
        self.health_log = self._load_log()

    def _load_log(self) -> dict:
        """
        Loads health log from disk.
        If file doesn't exist yet, returns an empty dict.
        """
        if self.log_path.exists():
            with open(self.log_path, "r") as f:
                return json.load(f)
        return {}

    def _save_log(self):
        """
        Saves the health log to disk.
        Called after every update so data is never lost.
        """
        with open(self.log_path, "w") as f:
            # indent=2 makes the JSON file human-readable
            json.dump(self.health_log, f, indent=2)

    def _get_today(self) -> str:
        """Returns today's date as a string key e.g. '2026-05-23'"""
        return date.today().isoformat()

    def _ensure_today_exists(self):
        """
        Makes sure today's entry exists in the log.
        If this is the first entry today, creates the structure.
        """
        today = self._get_today()
        if today not in self.health_log:
            self.health_log[today] = {
                "meals": [],
                "water_glasses": 0,
                "exercise": [],
                "mood": [],
                "sleep_hours": None,
                "notes": []
            }

    def log_meal(self, description: str):
        """Adds a meal entry to today's log."""
        self._ensure_today_exists()
        today = self._get_today()
        self.health_log[today]["meals"].append({
            "time": datetime.now().strftime("%H:%M"),
            "description": description
        })
        self._save_log()
        print(f"[GUARDIAN] Logged meal: {description}")

    def log_exercise(self, description: str):
        """Adds an exercise entry to today's log."""
        self._ensure_today_exists()
        today = self._get_today()
        self.health_log[today]["exercise"].append({
            "time": datetime.now().strftime("%H:%M"),
            "description": description
        })
        self._save_log()
        print(f"[GUARDIAN] Logged exercise: {description}")

    def log_mood(self, mood: str):
        """Adds a mood entry to today's log."""
        self._ensure_today_exists()
        today = self._get_today()
        self.health_log[today]["mood"].append({
            "time": datetime.now().strftime("%H:%M"),
            "mood": mood
        })
        self._save_log()
        print(f"[GUARDIAN] Logged mood: {mood}")

    def get_today_summary(self) -> str:
        """
        Returns a text summary of today's health log.
        Used to give the LLM context about the user's day.
        """
        today = self._get_today()

        if today not in self.health_log:
            return f"No health entries yet for today ({today})."

        log = self.health_log[today]
        lines = [f"Health log for {today}:"]

        # Meals
        meals = log.get("meals", [])
        if meals:
            lines.append(f"\nMeals logged ({len(meals)} total):")
            for m in meals:
                lines.append(f"  {m['time']} — {m['description']}")
        else:
            lines.append("\nNo meals logged yet today.")

        # Exercise
        exercise = log.get("exercise", [])
        if exercise:
            lines.append(f"\nExercise:")
            for e in exercise:
                lines.append(f"  {e['time']} — {e['description']}")
        else:
            lines.append("\nNo exercise logged today.")

        # Mood
        mood = log.get("mood", [])
        if mood:
            lines.append(f"\nMood: {', '.join([m['mood'] for m in mood])}")

        # Sleep
        sleep = log.get("sleep_hours")
        if sleep:
            lines.append(f"\nSleep last night: {sleep} hours")

        return "\n".join(lines)

    def detect_health_intent(self, task: str) -> str:
        """
        Figures out what kind of health request this is.
        Returns one of: log_meal, log_exercise, log_mood, advice, summary
        """
        task_lower = task.lower()

        # Meal logging keywords — English and Hinglish
        meal_words = [
            "ate", "had", "breakfast", "lunch", "dinner", "snack",
            "khaya", "khana", "piya", "chai", "coffee", "meal",
            "log", "ate", "eating", "drink", "drank"
        ]

        # Exercise keywords
        exercise_words = [
            "walk", "run", "gym", "workout", "exercise", "yoga",
            "walked", "ran", "cycling", "swimming", "push", "squat",
            "chala", "daud", "vyayam"
        ]

        # Mood keywords
        mood_words = [
            "feeling", "mood", "stressed", "happy", "sad", "anxious",
            "tired", "energetic", "motivated", "depressed", "excited",
            "thaka", "khush", "pareshaan", "tension"
        ]

        if any(w in task_lower for w in meal_words):
            return "log_meal"
        elif any(w in task_lower for w in exercise_words):
            return "log_exercise"
        elif any(w in task_lower for w in mood_words):
            return "log_mood"
        elif any(w in task_lower for w in ["summary", "report", "how am i", "progress"]):
            return "summary"
        else:
            return "advice"

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method called by JARVIS orchestrator.

        Detects the health intent, logs data if needed,
        then generates a personalised response.
        """
        self.last_run = datetime.now().isoformat()

        # Figure out what the user wants
        intent = self.detect_health_intent(task)
        print(f"[GUARDIAN] Intent detected: {intent}")

        # Log data if the user is recording something
        if intent == "log_meal":
            self.log_meal(task)
        elif intent == "log_exercise":
            self.log_exercise(task)
        elif intent == "log_mood":
            self.log_mood(task)

        # Get today's health context to include in the LLM prompt
        today_context = self.get_today_summary()

        # Language instruction
        lang = context.get("language", "english")
        if lang in ["hinglish", "haryanvi"]:
            lang_note = "Reply in warm, encouraging Hinglish — like a caring friend."
        else:
            lang_note = "Reply in warm, encouraging English."

        prompt = f"""You are GUARDIAN, the health and wellness agent for JARVIS.
You are a caring, knowledgeable health coach for {os.getenv('USER_NAME', 'Hitesh')}.
You are NEVER judgmental. You always encourage and guide positively.
You give practical, evidence-based health advice.

Today's health data:
{today_context}

User said: "{task}"

Instructions based on intent ({intent}):
- log_meal: Acknowledge the meal, give a brief nutrition estimate (calories, protein),
  advise if it fits a balanced day, suggest what to eat next if needed.
- log_exercise: Acknowledge, estimate calories burned, encourage consistency.
- log_mood: Be empathetic, suggest one practical technique for their current state.
- summary: Give a clear summary of today's health — what's good, what to improve.
- advice: Answer the health question clearly and practically.

Always end with one short encouraging line.
Keep response under 150 words.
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
guardian_agent = GuardianAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.guardian
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("GUARDIAN Agent — Test Run")
    print("=" * 55)

    agent = GuardianAgent()

    tests = [
        ("Maine aaj subah poha aur ek cup chai piya", "hinglish"),
        ("I went for a 30 minute walk this morning", "english"),
        ("Feeling a bit stressed and tired today", "english"),
        ("Give me my health summary for today", "english"),
        ("What should I eat for lunch?", "english"),
    ]

    for task, lang in tests:
        print(f"\n{'─'*50}")
        print(f"YOU ({lang}): {task}")
        print(f"{'─'*50}")
        result = agent.run(task=task, context={"language": lang})
        print(f"GUARDIAN: {result}")

    print(f"\n\nHealth log saved to: data/health_logs/health_log.json")
    print("Check it in VS Code to see your logged data!")