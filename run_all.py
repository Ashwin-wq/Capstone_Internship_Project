"""
Run All Deliverables — Auto-Retry on Rate Limit
================================================
Runs all 10 days of deliverables in sequence.
Automatically waits and retries when hitting the Gemini free-tier rate limit.

Usage:
    python run_all.py              # run everything
    python run_all.py --from 4     # start from Day 4 (skip already-run days)
    python run_all.py --from 8     # capstone only
"""

import subprocess
import sys
import time
import argparse
import shlex
from pathlib import Path

PYTHON = str(Path(".venv/Scripts/python.exe"))

# All deliverables in order
DELIVERABLES = [
    (1, "simple_chain.py",                         "Day 1 — LCEL 3-Step Chain"),
    (2, "week1/day2_agent_tools.py",               "Day 2 — ReAct Agent with Tools"),
    (3, "week1/day3_rag_chatbot.py",               "Day 3 — RAG Chatbot"),
    (4, "week1/day4_intent_router_graph.py",       "Day 4 — LangGraph Intent Router"),
    (5, "week1/day5_multi_agent_rag.py",           "Day 5 — Multi-Agent RAG Graph"),
    (6, "week2/day6_code_review_agents.py",        "Day 6 — AutoGen Code Review"),
    (7, "week2/day7_group_chat_tools.py",          "Day 7 — AutoGen GroupChat"),
    (8, "ticket_resolver/triage_agent.py",         "Day 8A — Triage Agent"),
    (8, "ticket_resolver/knowledge_agent.py",      "Day 8B — Knowledge Agent (RAG)"),
    (9, "ticket_resolver/response_agent.py",       "Day 9A — Response Agent"),
    (9, "ticket_resolver/critic_agent.py",         "Day 9B — Critic Agent"),
    (10, "ticket_resolver/main.py --ticket 'My VPN keeps disconnecting after the Windows update'",
         "Day 10 — Capstone: Full Pipeline (1 ticket)"),
]

MAX_RETRIES = 5
RETRY_WAIT  = 65   # seconds to wait on rate limit (just over 1 minute)


def run_deliverable(script_args: str, label: str) -> bool:
    """Run a single deliverable. Returns True on success."""
    cmd_parts = shlex.split(script_args)
    cmd = [PYTHON] + cmd_parts
    print(f"\n{'='*60}")
    print(f"  🚀 {label}")
    print(f"  Command: python {script_args}")
    print(f"{'='*60}")

    for attempt in range(1, MAX_RETRIES + 1):
        result = subprocess.run(
            cmd,
            capture_output=False,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode == 0:
            print(f"\n  ✅ {label} — PASSED")
            return True

        # Check if it's a rate limit error
        output = (result.stdout or "") + (result.stderr or "")
        if "RESOURCE_EXHAUSTED" in output or "quota" in output.lower():
            if "limit: 20" in output or "GenerateRequestsPerDayPerProjectPerModel" in output:
                print(f"\n  ⛔ Daily quota exhausted (20 req/day). Cannot retry today.")
                print(f"     → Quota resets at midnight Pacific Time.")
                print(f"     → Run: python run_all.py --from {label.split()[1].rstrip('AB')}")
                return False
            if attempt < MAX_RETRIES:
                print(f"\n  ⏳ Rate limited. Waiting {RETRY_WAIT}s before retry {attempt}/{MAX_RETRIES}...")
                time.sleep(RETRY_WAIT)
            else:
                print(f"\n  ❌ {label} — Failed after {MAX_RETRIES} attempts (rate limited)")
                return False
        else:
            print(f"\n  ❌ {label} — Failed (non-quota error)")
            return False

    return False


def main():
    parser = argparse.ArgumentParser(description="Run all intern capstone deliverables")
    parser.add_argument("--from", dest="start_day", type=int, default=1,
                        help="Start from this day number (default: 1)")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  🤖 Intern Capstone — Running All Deliverables")
    print(f"  Starting from Day {args.start_day}")
    print("="*60)

    results = []
    for day, script, label in DELIVERABLES:
        if day < args.start_day:
            print(f"  ⏭️  Skipping Day {day}: {label}")
            continue

        success = run_deliverable(script, label)
        results.append((label, success))

        if not success and "Daily quota exhausted" in str(success):
            break

        # Small pause between deliverables to avoid burst rate limiting
        time.sleep(3)

    print(f"\n{'='*60}")
    print("  📊 RESULTS SUMMARY")
    print(f"{'='*60}")
    passed = 0
    for label, ok in results:
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status} — {label}")
        if ok:
            passed += 1
    print(f"\n  Total: {passed}/{len(results)} passed")
    print("="*60)


if __name__ == "__main__":
    main()
