# agents/sentinel.py
#
# S — SENTINEL: System Monitor Agent
#
# WHAT THIS FILE DOES:
# 1. Checks the health of ALL 7 other AVENGERS agents
# 2. Reports CPU, RAM and disk usage of your Mac
# 3. Checks if Ollama (the LLM server) is responding
# 4. Generates a full system status report
# 5. Powers the /status endpoint used by the dashboard
#
# SENTINEL is always the last agent built because it
# depends on all the others already existing.
# It imports each agent and calls their health_check() method.

import os
import json
import importlib
import requests
import psutil
from datetime import datetime
from pathlib import Path
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()

# The complete list of agents SENTINEL monitors
# Order matters — this is the order they appear in status reports
MONITORED_AGENTS = [
    "aurora",    # Content Creation
    "vector",    # Security
    "echo",      # News & Intel
    "nexus",     # Career
    "guardian",  # Health
    "engine",    # Tasks
    "radar",     # Finance
]


class SentinelAgent:
    """
    S — SENTINEL: System Monitor Agent

    Watches over all other AVENGERS agents.
    Reports system health. Powers the dashboard.
    The eye that never sleeps.
    """

    name = "SENTINEL"
    role = "System Monitor"
    version = "1.0.0"

    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("DEFAULT_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

        # Log path for system reports
        self.sentinel_log_path = Path("data/sentinel_logs/sentinel_log.json")
        self.sentinel_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.sentinel_log = self._load_log()

    def _load_log(self) -> dict:
        """Loads sentinel history."""
        if self.sentinel_log_path.exists():
            with open(self.sentinel_log_path, "r") as f:
                return json.load(f)
        return {"status_reports": [], "alerts": []}

    def _save_log(self):
        """Saves sentinel log."""
        with open(self.sentinel_log_path, "w") as f:
            json.dump(self.sentinel_log, f, indent=2)

    def check_all_agents(self) -> list:
        """
        Imports each agent module and calls health_check() on it.

        This is the core of SENTINEL — it dynamically loads each agent
        and asks "are you okay?" without needing to know the agent's internals.

        Returns a list of health check dicts, one per agent.
        """
        results = []

        for agent_name in MONITORED_AGENTS:
            try:
                # importlib.import_module() loads a Python file by name
                # It's like doing "from agents.echo import echo_agent"
                # but dynamically — we don't need to hardcode every import
                module = importlib.import_module(f"agents.{agent_name}")

                # Each agent has a module-level instance named {name}_agent
                # e.g. echo_agent, guardian_agent, aurora_agent
                agent_instance = getattr(module, f"{agent_name}_agent")

                # Call health_check() — every agent has this method
                health = agent_instance.health_check()
                health["reachable"] = True
                results.append(health)

            except Exception as e:
                # If we can't import or check an agent, report it as down
                results.append({
                    "agent": agent_name.upper(),
                    "role": "Unknown",
                    "status": "error",
                    "reachable": False,
                    "error": str(e),
                    "last_run": None,
                    "error_count": 0,
                    "version": "unknown"
                })

        return results

    def check_ollama(self) -> dict:
        """
        Checks if the Ollama LLM server is running and responding.
        Calls the /api/tags endpoint which lists available models.
        """
        try:
            ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            response = requests.get(f"{ollama_host}/api/tags", timeout=5)

            if response.status_code == 200:
                data = response.json()
                models = [m["name"] for m in data.get("models", [])]
                return {
                    "status": "online",
                    "models_available": models,
                    "model_count": len(models)
                }
            else:
                return {"status": "error", "code": response.status_code}

        except requests.exceptions.ConnectionError:
            return {"status": "offline", "error": "Cannot connect to Ollama"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def get_system_resources(self) -> dict:
        """
        Reads Mac system resources using psutil.
        Same data VECTOR uses for security scanning.
        """
        try:
            mem = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            cpu = psutil.cpu_percent(interval=1)

            return {
                "cpu_percent": cpu,
                "memory_used_gb": round(mem.used / (1024**3), 2),
                "memory_total_gb": round(mem.total / (1024**3), 2),
                "memory_percent": mem.percent,
                "disk_used_gb": round(disk.used / (1024**3), 1),
                "disk_total_gb": round(disk.total / (1024**3), 1),
                "disk_percent": disk.percent,
                "status": "ok"
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def build_status_report(self) -> dict:
        """
        Runs all checks and assembles the complete status report.
        This is what the /status API endpoint returns.
        This is what the dashboard displays.
        """
        print(f"[SENTINEL] Checking all agents...")
        agent_statuses = self.check_all_agents()

        print(f"[SENTINEL] Checking Ollama...")
        ollama_status = self.check_ollama()

        print(f"[SENTINEL] Reading system resources...")
        system = self.get_system_resources()

        # Calculate overall health
        agents_healthy = sum(
            1 for a in agent_statuses
            if a.get("status") == "active" and a.get("reachable")
        )
        total_agents = len(agent_statuses)
        all_healthy = agents_healthy == total_agents

        overall = "🟢 All systems operational" if all_healthy else \
                  f"🟡 {agents_healthy}/{total_agents} agents healthy"

        if ollama_status["status"] != "online":
            overall = "🔴 LLM server offline — JARVIS cannot respond"

        report = {
            "timestamp": datetime.now().isoformat(),
            "overall_status": overall,
            "agents_healthy": agents_healthy,
            "total_agents": total_agents,
            "agents": agent_statuses,
            "ollama": ollama_status,
            "system": system,
        }

        # Save to log
        self.sentinel_log["status_reports"].append({
            "timestamp": report["timestamp"],
            "overall": overall,
            "agents_healthy": agents_healthy
        })
        self.sentinel_log["status_reports"] = \
            self.sentinel_log["status_reports"][-50:]
        self._save_log()

        return report

    def format_report_text(self, report: dict) -> str:
        """
        Formats the status report as readable text for the LLM
        and for terminal display.
        """
        lines = [
            f"SENTINEL STATUS REPORT",
            f"Time: {report['timestamp'][:19].replace('T', ' ')}",
            f"Overall: {report['overall_status']}",
            f"",
            f"AGENT STATUS:",
        ]

        for agent in report["agents"]:
            icon = "✅" if agent.get("status") == "active" else "⚠️"
            last = agent.get("last_run", "never")
            if last and last != "never":
                last = last[:19].replace("T", " ")
            lines.append(
                f"  {icon} {agent['agent']} ({agent['role']}) "
                f"— {agent.get('status', 'unknown')} "
                f"| last run: {last}"
            )

        # Ollama status
        ollama = report["ollama"]
        ollama_icon = "✅" if ollama["status"] == "online" else "🔴"
        lines.append(f"")
        lines.append(f"LLM SERVER (Ollama):")
        lines.append(f"  {ollama_icon} Status: {ollama['status']}")
        if ollama.get("models_available"):
            lines.append(f"  Models: {', '.join(ollama['models_available'])}")

        # System resources
        sys = report["system"]
        if sys.get("status") == "ok":
            lines.append(f"")
            lines.append(f"SYSTEM RESOURCES (MacBook Air M4):")
            lines.append(f"  CPU: {sys['cpu_percent']}%")
            lines.append(
                f"  RAM: {sys['memory_used_gb']} / "
                f"{sys['memory_total_gb']} GB ({sys['memory_percent']}%)"
            )
            lines.append(
                f"  Disk: {sys['disk_used_gb']} / "
                f"{sys['disk_total_gb']} GB ({sys['disk_percent']}%)"
            )

        return "\n".join(lines)

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method called by JARVIS orchestrator.
        Builds full status report and returns summary.
        """
        self.last_run = datetime.now().isoformat()

        # Build the complete report
        report = self.build_status_report()
        report_text = self.format_report_text(report)

        lang = context.get("language", "english")
        if lang in ["hinglish", "haryanvi"]:
            lang_note = "Reply in Hinglish — confident and clear like a control room operator."
        else:
            lang_note = "Reply in clear English."

        prompt = f"""You are SENTINEL, the system monitor agent for JARVIS.
You watch over all other agents and report system health.
You are calm, precise and factual.

{report_text}

User asked: "{task}"

Give a clear, concise system status summary:
- Start with overall health status
- Mention any agents that need attention
- Include key system metrics (RAM, CPU, disk)
- Confirm Ollama/LLM is running
- End with one line: system is ready / needs attention
Keep under 150 words.
{lang_note}"""

        response = self.llm.invoke(prompt).strip()
        return response

    def health_check(self) -> dict:
        """SENTINEL's own health check — used for the API status endpoint."""
        return {
            "agent": self.name,
            "role": self.role,
            "status": self.status,
            "last_run": self.last_run,
            "error_count": self.error_count,
            "version": self.version,
        }


# Single instance imported by orchestrator and API
sentinel_agent = SentinelAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.sentinel
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("SENTINEL Agent — Full System Check")
    print("=" * 55)

    agent = SentinelAgent()

    # Run the full status check
    print("\n" + "─" * 55)
    print("Running full system status check...")
    print("─" * 55)

    report = agent.build_status_report()
    print(agent.format_report_text(report))

    print("\n" + "─" * 55)
    print("SENTINEL natural language summary:")
    print("─" * 55)
    result = agent.run(
        task="Give me a full system status report",
        context={"language": "english"}
    )
    print(result)

    print("\n" + "─" * 55)
    print("Hinglish status check:")
    print("─" * 55)
    result = agent.run(
        task="Sab agents theek hain? System ka status bata",
        context={"language": "hinglish"}
    )
    print(result)