# agents/nexus.py
#
# N — NEXUS: Career & Professional Growth Agent
#
# WHAT THIS FILE DOES:
# 1. Reads your CV from data/raw/my_cv.txt
# 2. Maintains a career profile focused on your transition:
#    Application Support Engineer → AI/MLOps Engineer
# 3. Gives specific, actionable career advice
# 4. Recommends exact courses, certifications and projects
# 5. Helps with CV improvements and interview preparation
# 6. Tracks your learning milestones
#
# All career data stays local — no cloud resume services involved.

import os
import json
from datetime import datetime
from pathlib import Path
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()


class NexusAgent:
    """
    N — NEXUS: Career & Professional Growth Agent

    Personal career strategist focused on transitioning
    from Application Support Engineer to AI/MLOps Engineer.
    """

    name = "NEXUS"
    role = "Career & Professional Growth"
    version = "1.0.0"

    # Target roles NEXUS optimises advice for
    TARGET_ROLES = [
        "AI Engineer",
        "MLOps Engineer",
        "Solutions Architect",
        "Technical Lead",
        "DevOps Engineer",
    ]

    # Skill roadmap — what matters most for the transition
    # Organised by priority: learn these in order
    SKILL_ROADMAP = {
        "Foundation": [
            "Python (intermediate — functions, classes, file I/O)",
            "Git & GitHub (branching, pull requests, commits)",
            "Linux command line basics",
            "REST APIs (what they are, how to call them)",
        ],
        "Core AI/ML": [
            "Machine Learning fundamentals (scikit-learn)",
            "Python for Data Science (pandas, numpy)",
            "Understanding LLMs (how they work, prompting)",
            "LangChain & LangGraph (you are building this now!)",
        ],
        "MLOps & DevOps": [
            "Docker (containerisation — you are using this)",
            "CI/CD pipelines (GitHub Actions)",
            "Cloud basics (AWS or Azure — pick one)",
            "Kubernetes fundamentals",
            "ML model deployment (FastAPI + Docker)",
        ],
        "Certifications": [
            "AWS Cloud Practitioner (easiest cloud cert, 2-3 months)",
            "Google ML Crash Course (free, 15 hours)",
            "DeepLearning.AI MLOps Specialisation (Coursera)",
            "Azure AI-900 (if targeting Microsoft stack)",
        ],
    }

    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("QUALITY_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

        # Paths for CV and career log
        self.cv_path = Path("data/raw/my_cv.txt")
        self.career_log_path = Path("data/processed/career_log.json")
        self.career_log_path.parent.mkdir(parents=True, exist_ok=True)

        # Load career interaction log
        self.career_log = self._load_career_log()

    def _load_career_log(self) -> dict:
        """Loads previous career advice and milestones from disk."""
        if self.career_log_path.exists():
            with open(self.career_log_path, "r") as f:
                return json.load(f)
        return {"advice_history": [], "milestones": [], "skills_added": []}

    def _save_career_log(self):
        """Saves career log to disk."""
        with open(self.career_log_path, "w") as f:
            json.dump(self.career_log, f, indent=2)

    def load_cv(self) -> str:
        """
        Loads CV from the local text file.
        Returns a helpful message if CV hasn't been added yet.
        """
        if self.cv_path.exists():
            content = self.cv_path.read_text().strip()
            if content:
                return content
        return """CV not found. Please add your CV to data/raw/my_cv.txt
        
Current known profile:
- Name: Hitesh Goswami
- Role: Application Support Engineer  
- Goal: Transition to AI/MLOps Engineering
- Currently building: JARVIS multi-agent AI system (strong portfolio project)"""

    def get_roadmap_text(self) -> str:
        """Formats the skill roadmap as readable text for the LLM."""
        lines = ["Career Transition Roadmap (Application Support → AI/MLOps):\n"]
        for category, skills in self.SKILL_ROADMAP.items():
            lines.append(f"{category}:")
            for skill in skills:
                lines.append(f"  • {skill}")
            lines.append("")
        return "\n".join(lines)

    def detect_career_intent(self, task: str) -> str:
        """
        Detects what kind of career help is needed.
        Returns: skills, cv_review, interview, learning, roadmap, general
        """
        task_lower = task.lower()

        if any(w in task_lower for w in ["cv", "resume", "linkedin profile", "improve my"]):
            return "cv_review"
        elif any(w in task_lower for w in ["interview", "question", "prepare", "mock"]):
            return "interview"
        elif any(w in task_lower for w in ["learn", "course", "certification", "skill", "study"]):
            return "learning"
        elif any(w in task_lower for w in ["roadmap", "path", "plan", "how to become"]):
            return "roadmap"
        elif any(w in task_lower for w in ["job", "salary", "apply", "hire", "opening"]):
            return "job_search"
        else:
            return "general"

    def log_advice(self, task: str, response: str):
        """Saves career advice to history so NEXUS remembers what it told you."""
        self.career_log["advice_history"].append({
            "date": datetime.now().isoformat(),
            "question": task[:100],
            "advice_summary": response[:200]
        })
        # Keep only last 50 advice entries to prevent file growing too large
        self.career_log["advice_history"] = self.career_log["advice_history"][-50:]
        self._save_career_log()

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method called by JARVIS orchestrator.
        Loads CV, detects intent, generates career advice.
        """
        self.last_run = datetime.now().isoformat()

        intent = self.detect_career_intent(task)
        print(f"[NEXUS] Intent: {intent}")

        cv_content = self.load_cv()
        roadmap = self.get_roadmap_text()

        # Get recent advice history for context
        recent_advice = self.career_log["advice_history"][-3:]
        history_text = ""
        if recent_advice:
            history_text = "Recent advice given:\n" + "\n".join([
                f"- {a['date'][:10]}: {a['question']}"
                for a in recent_advice
            ])

        lang = context.get("language", "english")
        if lang in ["hinglish", "haryanvi"]:
            lang_note = "Reply in Hinglish — direct, practical, like a senior colleague giving real talk."
        else:
            lang_note = "Reply in clear, direct English. Be specific — name exact courses, platforms, tools."

        # Build intent-specific instructions
        intent_instructions = {
            "cv_review": """Review the CV critically. Give 3 specific improvements.
For each improvement: explain WHY it matters for AI/MLOps roles and show
a before/after example if possible.""",

            "interview": """Generate 5 realistic interview questions for the target role.
For each question provide: the question, what the interviewer is testing,
and a strong answer framework using the user's background.""",

            "learning": """Recommend exactly 3 things to learn RIGHT NOW based on the roadmap.
For each: name the exact resource (course name + platform + link if known),
estimated time to complete, and why it matters for the target role.""",

            "roadmap": """Give a clear 6-month roadmap with specific monthly milestones.
Month 1-2: Foundation. Month 3-4: Core AI/ML. Month 5-6: MLOps + first project.
Be specific about what to build and what certifications to target.""",

            "job_search": """Give practical job search advice for transitioning from
Application Support to AI/MLOps. Include: what job titles to search,
which companies hire career-switchers, how to position the transition on CV.""",

            "general": """Give practical, specific career advice based on the question.
Always tie advice back to the Application Support → AI/MLOps transition."""
        }

        instructions = intent_instructions.get(intent, intent_instructions["general"])

        prompt = f"""You are NEXUS, the career and professional growth agent for JARVIS.
You are helping {os.getenv('USER_NAME', 'Hitesh')} transition from 
Application Support Engineer to AI/MLOps Engineer.

User's CV:
{cv_content[:1500]}

{roadmap}

{history_text}

User asked: "{task}"

Task ({intent}):
{instructions}

Important context: The user is currently building JARVIS — a local multi-agent AI system
using LangGraph, Ollama, FastAPI, and Docker. This is a STRONG portfolio project.
Reference it when relevant as evidence of hands-on AI/MLOps skills.

{lang_note}
Keep response focused and under 300 words."""

        response = self.llm.invoke(prompt).strip()

        # Save this interaction to career log
        self.log_advice(task, response)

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
nexus_agent = NexusAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.nexus
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("NEXUS Agent — Career Coach Test")
    print("=" * 55)

    agent = NexusAgent()

    tests = [
        ("What should I learn this week to move toward MLOps?", "english"),
        ("Give me a 6-month career roadmap", "english"),
        ("Bhai, interview ke liye kaise prepare karun AI engineer role ke liye?", "hinglish"),
    ]

    for task, lang in tests:
        print(f"\n{'─'*55}")
        print(f"YOU: {task}")
        print(f"{'─'*55}")
        result = agent.run(task=task, context={"language": lang})
        print(f"NEXUS: {result}")