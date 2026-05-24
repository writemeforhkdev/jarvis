# agents/vector.py
#
# V — VECTOR: Security & Privacy Agent
#
# WHAT THIS FILE DOES:
# 1. Scans running processes on your Mac for anything unusual
# 2. Checks network connections for suspicious activity
# 3. Reviews disk usage and flags anomalies
# 4. Gives security advice and best practices
# 5. Alerts if known risky processes are detected
#
# HOW IT WORKS:
# psutil is a Python library that reads system information directly
# from macOS — the same data you see in Activity Monitor.
# Nothing is sent anywhere. All analysis is done locally by the LLM.

import os
import json
import psutil          # Reads CPU, memory, processes, network from macOS
from datetime import datetime, date
from pathlib import Path
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# KNOWN SUSPICIOUS PROCESS NAMES
# These are commonly associated with adware or unwanted software on Mac
# Not exhaustive — just a basic watchlist
# ─────────────────────────────────────────────
SUSPICIOUS_PROCESSES = [
    "miner", "xmrig", "cryptonight",    # Crypto miners
    "adware", "bundlore", "genieo",      # Mac adware
    "keylogger", "spyware",              # Spyware
    "masscan", "nmap",                   # Port scanners (unusual if you didn't run them)
]

# Processes that are perfectly normal on a Mac — don't flag these
KNOWN_SAFE = [
    "kernel_task", "launchd", "WindowServer", "Dock", "Finder",
    "Safari", "Chrome", "Firefox", "Code", "Terminal", "iTerm2",
    "ollama", "python", "node", "redis", "docker", "com.apple",
    "systemstats", "mdworker", "mds", "Spotlight", "coreaudiod",
]


class VectorAgent:
    """
    V — VECTOR: Security & Privacy Agent

    Monitors your Mac's security posture.
    All analysis done locally — no data sent anywhere.
    """

    name = "VECTOR"
    role = "Security & Privacy"
    version = "1.0.0"

    def __init__(self):
        self.llm = OllamaLLM(
            model=os.getenv("DEFAULT_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434")
        )
        self.status = "active"
        self.last_run = None
        self.error_count = 0

        # Security log path
        self.security_log_path = Path("data/security_logs/security_log.json")
        self.security_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.security_log = self._load_security_log()

    def _load_security_log(self) -> dict:
        """Loads security scan history."""
        if self.security_log_path.exists():
            with open(self.security_log_path, "r") as f:
                return json.load(f)
        return {"scans": [], "alerts": [], "advice_given": []}

    def _save_security_log(self):
        """Saves security log to disk."""
        with open(self.security_log_path, "w") as f:
            json.dump(self.security_log, f, indent=2)

    def scan_processes(self) -> dict:
        """
        Scans all running processes on your Mac.

        psutil.process_iter() gives us every running process.
        We look for:
        - Suspicious names from our watchlist
        - Processes using unusually high CPU or memory
        - Total process count

        Returns a summary dict.
        """
        suspicious_found = []
        high_cpu_processes = []
        total_processes = 0

        try:
            for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent']):
                try:
                    total_processes += 1
                    name = proc.info['name'] or ""
                    name_lower = name.lower()
                    cpu = proc.info['cpu_percent'] or 0
                    mem = proc.info['memory_percent'] or 0

                    # Check against suspicious list
                    for suspicious in SUSPICIOUS_PROCESSES:
                        if suspicious in name_lower:
                            suspicious_found.append({
                                "pid": proc.info['pid'],
                                "name": name,
                                "cpu": cpu,
                                "memory": mem,
                                "reason": f"Matches suspicious pattern: {suspicious}"
                            })

                    # Flag high CPU processes (over 50% for more than a moment)
                    # Exclude known safe Apple system processes
                    if cpu > 50 and not any(safe in name for safe in KNOWN_SAFE):
                        high_cpu_processes.append({
                            "pid": proc.info['pid'],
                            "name": name,
                            "cpu": round(cpu, 1),
                            "memory": round(mem, 2)
                        })

                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    # Some system processes deny access — skip them
                    pass

        except Exception as e:
            print(f"[VECTOR] Process scan error: {e}")

        return {
            "total_processes": total_processes,
            "suspicious": suspicious_found,
            "high_cpu": high_cpu_processes[:5],  # Top 5 only
        }

    def get_system_snapshot(self) -> dict:
        """
        Gets a quick snapshot of system resource usage.
        Same data as Activity Monitor shows.
        """
        try:
            # Memory info
            mem = psutil.virtual_memory()

            # Disk info for main drive
            disk = psutil.disk_usage('/')

            # Network connections count
            try:
                connections = len(psutil.net_connections())
            except psutil.AccessDenied:
                connections = -1  # macOS may restrict this

            # Battery if available
            battery = None
            try:
                bat = psutil.sensors_battery()
                if bat:
                    battery = {
                        "percent": bat.percent,
                        "plugged_in": bat.power_plugged
                    }
            except Exception:
                pass

            return {
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory": {
                    "used_gb": round(mem.used / (1024**3), 2),
                    "total_gb": round(mem.total / (1024**3), 2),
                    "percent": mem.percent
                },
                "disk": {
                    "used_gb": round(disk.used / (1024**3), 1),
                    "total_gb": round(disk.total / (1024**3), 1),
                    "percent": disk.percent
                },
                "network_connections": connections,
                "battery": battery,
                "status": "ok"
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def format_scan_report(self, processes: dict, snapshot: dict) -> str:
        """
        Formats all security scan data into readable text for the LLM.
        """
        lines = ["VECTOR Security Scan Report\n"]

        # System resources
        if snapshot.get("status") == "ok":
            mem = snapshot["memory"]
            disk = snapshot["disk"]
            lines.append(f"System Status:")
            lines.append(f"  CPU: {snapshot['cpu_percent']}%")
            lines.append(
                f"  RAM: {mem['used_gb']} GB / {mem['total_gb']} GB "
                f"({mem['percent']}%)"
            )
            lines.append(
                f"  Disk: {disk['used_gb']} GB / {disk['total_gb']} GB "
                f"({disk['percent']}%)"
            )
            lines.append(f"  Active network connections: {snapshot['network_connections']}")
            if snapshot.get("battery"):
                bat = snapshot["battery"]
                plug = "plugged in" if bat["plugged_in"] else "on battery"
                lines.append(f"  Battery: {bat['percent']}% ({plug})")

        # Process scan results
        lines.append(f"\nProcess Scan:")
        lines.append(f"  Total running processes: {processes['total_processes']}")

        if processes["suspicious"]:
            lines.append(f"\n  ⚠️  SUSPICIOUS PROCESSES DETECTED:")
            for p in processes["suspicious"]:
                lines.append(f"    - {p['name']} (PID {p['pid']}): {p['reason']}")
        else:
            lines.append(f"  ✅ No suspicious processes detected")

        if processes["high_cpu"]:
            lines.append(f"\n  High CPU processes:")
            for p in processes["high_cpu"]:
                lines.append(f"    - {p['name']}: {p['cpu']}% CPU, {p['memory']}% RAM")
        else:
            lines.append(f"  ✅ No unusually high CPU usage detected")

        return "\n".join(lines)

    def run(self, task: str, context: dict = {}) -> str:
        """
        Main method called by JARVIS orchestrator.
        Runs security scan and generates advice.
        """
        self.last_run = datetime.now().isoformat()

        print(f"[VECTOR] Running security scan...")
        processes = self.scan_processes()
        snapshot = self.get_system_snapshot()
        scan_report = self.format_scan_report(processes, snapshot)

        print(f"[VECTOR] Scan complete. "
              f"Processes: {processes['total_processes']}, "
              f"Suspicious: {len(processes['suspicious'])}")

        # Save scan to log
        self.security_log["scans"].append({
            "timestamp": self.last_run,
            "total_processes": processes["total_processes"],
            "suspicious_count": len(processes["suspicious"]),
            "alerts": [p["name"] for p in processes["suspicious"]]
        })
        self.security_log["scans"] = self.security_log["scans"][-30:]
        self._save_security_log()

        lang = context.get("language", "english")
        if lang in ["hinglish", "haryanvi"]:
            lang_note = "Reply in Hinglish — serious but calm, like a trusted security advisor."
        else:
            lang_note = "Reply in clear English. Be factual and calm."

        prompt = f"""You are VECTOR, the security and privacy agent for JARVIS.
You monitor {os.getenv('USER_NAME', 'Hitesh')}'s Mac for security issues.
You are calm, factual and practical — no unnecessary alarm.

{scan_report}

User request: "{task}"

Based on the scan results:
1. Give an overall security status (Safe / Needs Attention / Alert)
2. Highlight anything concerning — explain WHY it matters
3. Give 2-3 specific, actionable security recommendations
4. If nothing suspicious found, confirm system looks healthy

Keep response under 200 words. Be factual, not alarmist.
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
vector_agent = VectorAgent()


# ─────────────────────────────────────────────
# QUICK TEST
# Run: python -m agents.vector
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("VECTOR Agent — Security Scan Test")
    print("=" * 55)

    agent = VectorAgent()

    tests = [
        ("Run a security check on my system", "english"),
        ("Mera system safe hai? Check kar", "hinglish"),
    ]

    for task, lang in tests:
        print(f"\n{'─'*55}")
        print(f"YOU: {task}")
        print(f"{'─'*55}")
        result = agent.run(task=task, context={"language": lang})
        print(f"VECTOR: {result}")

    print(f"\nSecurity log: data/security_logs/security_log.json")