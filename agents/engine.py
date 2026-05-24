# agents/engine.py
#
# E — ENGINE: Tasks & Automation Agent
#
# WHAT THIS FILE DOES:
# 1. Manages your to-do list (stored locally in JSON)
# 2. Schedules tasks and reminders
# 3. Runs your automated morning briefing at a set time
# 4. Tracks recurring habits and routines
# 5. Drafts emails from bullet points
# 6. Manages focus blocks and deep work sessions
#
# All task data is stored locally in data/engine_tasks/tasks.json

import os
import json
from datetime import datetime, date, timedelta
from pathlib import Path
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()


class EngineAgent:
    """
    E — ENGINE: Tasks & Automation Agent

    Your personal operations manager.
    Handles tasks, schedules, reminders and automations.
    """

    name = "ENGINE"
    role = "Tasks & Automation"
    version = "1.0.0"

    # Priority levels for tasks
    PRIORITIES = ["high", "medium", "low"]

    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("DEFAULT_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

        # Task storage path
        self.tasks_path = Path("data/engine_tasks/tasks.json")
        self.tasks_path.parent.mkdir(parents=True, exist_ok=True)

        # Load existing tasks
        self.task_data = self._load_tasks()

    def _load_tasks(self) -> dict:
        """Loads tasks from disk."""
        if self.tasks_path.exists():
            with open(self.tasks_path, "r") as f:
                return json.load(f)
        return {
            "tasks": [],
            "habits": [],
            "focus_blocks": [],
            "completed": []
        }

    def _save_tasks(self):
        """Saves tasks to disk."""
        with open(self.tasks_path, "w") as f:
            json.dump(self.task_data, f, indent=2)

    def add_task(self, description: str, priority: str = "medium",
                 due_date: str = "") -> dict:
        """
        Adds a new task to the list.

        Args:
            description: What needs to be done
            priority: high / medium / low
            due_date: Optional date string e.g. "2026-05-24"

        Returns:
            The created task dict
        """
        task = {
            "id": len(self.task_data["tasks"]) + 1,
            "description": description,
            "priority": priority if priority in self.PRIORITIES else "medium",
            "due_date": due_date,
            "created": datetime.now().isoformat(),
            "status": "pending"
        }
        self.task_data["tasks"].append(task)
        self._save_tasks()
        print(f"[ENGINE] Task added: {description}")
        return task

    def get_pending_tasks(self) -> list:
        """Returns all tasks that are not yet completed."""
        return [t for t in self.task_data["tasks"] if t["status"] == "pending"]

    def complete_task(self, task_id: int):
        """Marks a task as complete and moves it to completed list."""
        for task in self.task_data["tasks"]:
            if task["id"] == task_id:
                task["status"] = "completed"
                task["completed_at"] = datetime.now().isoformat()
                self.task_data["completed"].append(task)
                self.task_data["tasks"].remove(task)
                self._save_tasks()
                print(f"[ENGINE] Task {task_id} completed.")
                return True
        return False

    def get_tasks_summary(self) -> str:
        """
        Returns a formatted summary of pending tasks.
        Used to give the LLM context about what's on the plate.
        """
        pending = self.get_pending_tasks()

        if not pending:
            return "No pending tasks. All clear!"

        # Sort by priority — high first
        priority_order = {"high": 0, "medium": 1, "low": 2}
        pending.sort(key=lambda t: priority_order.get(t["priority"], 1))

        lines = [f"Pending tasks ({len(pending)} total):\n"]
        for task in pending[:10]:  # Show max 10
            priority_label = f"[{task['priority'].upper()}]"
            due = f" — due {task['due_date']}" if task.get("due_date") else ""
            lines.append(f"  {priority_label} {task['description']}{due}")

        return "\n".join(lines)

    def detect_engine_intent(self, task: str) -> str:
        """
        Detects what kind of task management action is needed.
        Returns: add_task, view_tasks, schedule, focus, email_draft, general
        """
        task_lower = task.lower()

        if any(w in task_lower for w in [
            "add task", "remind me", "todo", "to-do", "add to list",
            "don't forget", "remember to", "task hai", "yaad rakh"
        ]):
            return "add_task"

        elif any(w in task_lower for w in [
            "my tasks", "what's pending", "show tasks", "task list",
            "kya karna hai", "pending kya", "what do i have","What tasks do I have pending?"
        ]):
            return "view_tasks"

        elif any(w in task_lower for w in [
            "schedule", "block", "calendar", "meeting", "9am", "focus time",
            "deep work", "block time", "set aside"
        ]):
            return "schedule"

        elif any(w in task_lower for w in [
            "email", "draft", "write to", "message to", "compose"
        ]):
            return "email_draft"

        elif any(w in task_lower for w in [
            "morning", "briefing", "routine", "start my day"
        ]):
            return "morning_routine"

        else:
            return "general"

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method called by JARVIS orchestrator.
        Handles task management and automation requests.
        """
        self.last_run = datetime.now().isoformat()
        intent = self.detect_engine_intent(task)
        print(f"[ENGINE] Intent: {intent}")

        # Auto-add task if user is requesting a reminder
        if intent == "add_task":
            self.add_task(description=task, priority="medium")

        # Get current task context
        tasks_summary = self.get_tasks_summary()
        today = date.today().strftime("%A, %d %B %Y")

        lang = context.get("language", "english")
        if lang in ["hinglish", "haryanvi"]:
            lang_note = "Reply in Hinglish — friendly and efficient, like a helpful colleague."
        else:
            lang_note = "Reply in clear, organised English."

        # Intent-specific instructions for the LLM
        intent_instructions = {
            "add_task": f"Confirm the task was added and suggest a good time or approach to tackle it based on priority.",

            "view_tasks": f"Present the task list clearly. Group by priority. Suggest which one to tackle first and why.",

            "schedule": f"""Help the user create a focused schedule. 
Today is {today}. Suggest specific time blocks.
Format as a clean schedule: 9:00 AM — [activity]""",

            "email_draft": f"Draft a professional email based on the user's request. Include: Subject line, body, sign-off.",

            "morning_routine": f"""Create a productive morning routine plan for today ({today}).
Include: review of pending tasks, top 3 priorities for the day, 
suggested focus blocks, and one motivational nudge.""",

            "general": "Handle the task or productivity request helpfully and specifically."
        }

        instructions = intent_instructions.get(intent, intent_instructions["general"])

        prompt = f"""You are ENGINE, the tasks and automation agent for JARVIS.
You are the personal operations manager for {os.getenv('USER_NAME', 'Hitesh')}.
You are efficient, organised and practical — you help get things done.

Current date and time: {datetime.now().strftime("%A, %d %B %Y at %H:%M")}

{tasks_summary}

User request: "{task}"

Task ({intent}):
{instructions}

Keep response focused and actionable. Under 200 words.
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
engine_agent = EngineAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.engine
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("ENGINE Agent — Tasks & Automation Test")
    print("=" * 55)

    agent = EngineAgent()

    tests = [
        ("Add task: Complete the FastAPI backend for JARVIS", "english"),
        ("What tasks do I have pending?", "english"),
        ("Schedule a 2-hour deep work block for JARVIS development", "english"),
        ("Aaj subah ki routine bana mere liye", "hinglish"),
        ("Draft a quick email to my manager asking for a day off on Friday", "english"),
    ]

    for task, lang in tests:
        print(f"\n{'─'*55}")
        print(f"YOU: {task}")
        print(f"{'─'*55}")
        result = agent.run(task=task, context={"language": lang})
        print(f"ENGINE: {result}")

    print(f"\nTasks saved to: data/engine_tasks/tasks.json")
    print("\nCurrent task list:")
    import json
    with open("data/engine_tasks/tasks.json") as f:
        data = json.load(f)
    for t in data["tasks"]:
        print(f"  [{t['priority'].upper()}] {t['description']}")