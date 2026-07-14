"""
Day 7 — AutoGen GroupChat with Tools
=====================================
Demonstrates:
- GroupChat: orchestrating 3+ agents in a multi-agent conversation
- GroupChatManager: acts as conversation router/orchestrator
- speaker_selection_method: 'auto' (LLM selects next speaker)
- Tool registration: @register_for_llm + @register_for_execution
- Planner agent has a registered search_tool to look up information

Three agents:
  1. Planner  — decomposes the task, uses search_tool, creates an execution plan
  2. Coder    — implements the plan in Python
  3. Critic   — reviews code quality and correctness; approves or requests changes

Usage:
    python day7_group_chat_tools.py
    python day7_group_chat_tools.py "Build a web scraper for Hacker News headlines"
"""

import os
import sys
import argparse
import json
import re
import tempfile
import urllib.request
from typing import Annotated

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# LLM Config (same pattern as Day 6)
# ---------------------------------------------------------------------------

def get_llm_config() -> dict:
    """Build AutoGen LLM config from environment variables."""
    openai_key = os.environ.get("OPENAI_API_KEY")
    google_key  = os.environ.get("GOOGLE_API_KEY")

    if openai_key and not openai_key.startswith("your-"):
        config_list = [{"model": "gpt-4o-mini", "api_key": openai_key}]
    elif google_key:
        config_list = [{"model": "gemini-3.5-flash", "api_key": google_key, "api_type": "google"}]
    else:
        print("Error: No API key found in .env")
        sys.exit(1)

    return {"config_list": config_list, "temperature": 0.2, "timeout": 120}


# ---------------------------------------------------------------------------
# Mock Search Tool
# ---------------------------------------------------------------------------

def search_web(
    query: Annotated[str, "The search query to look up"],
) -> str:
    """
    Search for information related to the query.
    This is a mock implementation that returns curated programming knowledge.
    In production, this would call a real search API (SerpAPI, Brave Search, etc.).

    Args:
        query: The search query string.

    Returns:
        A string with relevant search results / knowledge.
    """
    query_lower = query.lower()

    # Curated mock responses based on keywords
    if any(kw in query_lower for kw in ["sort", "sorting", "algorithm"]):
        return (
            "Search results for sorting algorithms:\n"
            "• QuickSort: avg O(n log n), worst O(n²) — best for large random arrays\n"
            "• MergeSort: O(n log n) always, uses O(n) extra space — stable sort\n"
            "• HeapSort: O(n log n) in-place — good when memory is limited\n"
            "• TimSort (Python default): hybrid merge+insertion, O(n log n)\n"
            "• For small n (<20): insertion sort is fastest due to low overhead\n"
            "Recommendation: Use Python's built-in sorted() or list.sort() (TimSort)."
        )
    elif any(kw in query_lower for kw in ["web scraping", "scraper", "beautifulsoup", "requests"]):
        return (
            "Search results for Python web scraping:\n"
            "• requests library: fetch HTML content (pip install requests)\n"
            "• BeautifulSoup4: parse HTML/XML (pip install beautifulsoup4)\n"
            "• Pattern: response = requests.get(url); soup = BeautifulSoup(response.text, 'html.parser')\n"
            "• Ethical scraping: respect robots.txt, add delays, set User-Agent header\n"
            "• For JavaScript-heavy sites: use selenium or playwright instead\n"
            "• Common anti-patterns: scraping too fast, ignoring rate limits"
        )
    elif any(kw in query_lower for kw in ["api", "rest", "http", "flask", "fastapi"]):
        return (
            "Search results for REST API development in Python:\n"
            "• FastAPI: modern, async, auto-generates OpenAPI docs (pip install fastapi uvicorn)\n"
            "• Flask: lightweight, widely used (pip install flask)\n"
            "• Best practices: use proper HTTP status codes, validate input, add error handling\n"
            "• FastAPI example: @app.get('/items/{item_id}') def get_item(item_id: int): ...\n"
            "• Authentication: use JWT tokens (pip install python-jose)"
        )
    elif any(kw in query_lower for kw in ["fibonacci", "prime", "math", "number"]):
        return (
            "Search results for mathematical algorithms in Python:\n"
            "• Fibonacci (memoized): use functools.lru_cache or dict cache, O(n) time\n"
            "• Prime sieve (Sieve of Eratosthenes): O(n log log n), best for finding primes up to N\n"
            "• GCD/LCM: use math.gcd() built-in (Python 3.5+)\n"
            "• Big integers: Python handles arbitrary precision natively\n"
            "• For performance: consider numpy for numerical operations"
        )
    else:
        return (
            f"Search results for '{query}':\n"
            "• Python 3.10+ is recommended for modern features (match statements, union types)\n"
            "• Key principles: readability, explicit is better than implicit, DRY\n"
            "• Always: add docstrings, type hints, handle errors gracefully\n"
            "• Testing: use pytest for unit tests, aim for >80% coverage\n"
            "• Documentation: use Google-style or NumPy-style docstrings"
        )


# ---------------------------------------------------------------------------
# Main: 3-Agent GroupChat
# ---------------------------------------------------------------------------

def run_group_chat(task: str, work_dir: str):
    """
    Set up and run the Planner + Coder + Critic GroupChat.

    Args:
        task:     The programming task to solve.
        work_dir: Directory for code execution.
    """
    try:
        import autogen
    except ImportError:
        print("Error: pyautogen not installed. Run: pip install pyautogen")
        sys.exit(1)

    llm_config = get_llm_config()

    # ── Agent 1: Planner (with search tool) ──────────────────────────────
    planner = autogen.AssistantAgent(
        name="Planner",
        system_message=(
            "You are a senior software architect and technical planner.\n"
            "Your responsibilities:\n"
            "1. Analyze the given task carefully.\n"
            "2. Use the search_web tool to research best practices and relevant information.\n"
            "3. Create a clear, step-by-step implementation plan.\n"
            "4. Hand off to the Coder with a detailed plan.\n"
            "5. After the Critic approves, say 'TERMINATE'."
        ),
        llm_config=llm_config,
    )

    # ── Agent 2: Coder ───────────────────────────────────────────────────
    coder = autogen.AssistantAgent(
        name="Coder",
        system_message=(
            "You are an expert Python developer.\n"
            "Your responsibilities:\n"
            "1. Implement the Planner's plan as clean, production-quality Python code.\n"
            "2. Include type hints, docstrings, and error handling.\n"
            "3. Wrap code in ```python ... ``` blocks.\n"
            "4. Include a runnable demo/test at the bottom."
        ),
        llm_config=llm_config,
    )

    # ── Agent 3: Critic ──────────────────────────────────────────────────
    critic = autogen.UserProxyAgent(
        name="Critic",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=4,
        is_termination_msg=lambda msg: "TERMINATE" in (msg.get("content") or ""),
        code_execution_config={
            "work_dir": work_dir,
            "use_docker": False,
            "last_n_messages": 3,
        },
        system_message=(
            "You are a senior code critic and QA engineer.\n"
            "Your responsibilities:\n"
            "1. Execute any Python code provided by the Coder.\n"
            "2. Review for: correctness, edge cases, code quality, documentation.\n"
            "3. Provide specific, actionable feedback if improvements are needed.\n"
            "4. If the code is excellent, say 'APPROVED ✅' and allow the Planner to TERMINATE."
        ),
    )

    # ── Register search_web tool with Planner ────────────────────────────
    # Registering for LLM (so Planner knows it has this tool)
    autogen.register_function(
        search_web,
        caller=planner,
        executor=critic,
        name="search_web",
        description=(
            "Search for information on a topic. "
            "Use this to look up best practices, library options, or algorithm details "
            "before creating the implementation plan."
        ),
    )

    # ── GroupChat Setup ──────────────────────────────────────────────────
    group_chat = autogen.GroupChat(
        agents=[planner, coder, critic],
        messages=[],
        max_round=16,
        speaker_selection_method="auto",  # LLM decides who speaks next
    )

    manager = autogen.GroupChatManager(
        groupchat=group_chat,
        llm_config=llm_config,
    )

    print("=" * 60)
    print("  AutoGen GroupChat — Planner + Coder + Critic")
    print("  Planner has search_web tool | Critic executes code")
    print("=" * 60)
    print(f"\n📋 Task: {task}\n")

    # Start the group conversation
    critic.initiate_chat(
        recipient=manager,
        message=f"Task for the team:\n\n{task}\n\nPlanner, please start by researching and creating a plan.",
        max_turns=18,
    )

    print("\n" + "=" * 60)
    print("✅ GroupChat complete!")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

DEMO_TASK = (
    "Write a Python program that implements a binary search tree (BST) with the following operations:\n"
    "- insert(value): insert a new node\n"
    "- search(value): return True/False\n"
    "- inorder_traversal(): return sorted list of all values\n"
    "- delete(value): remove a node correctly\n"
    "Include a demo that creates a BST with 10 values, searches for existing and non-existing values, "
    "and prints the inorder traversal before and after deletion."
)


def main():
    parser = argparse.ArgumentParser(description="Day 7 — AutoGen GroupChat with Tools")
    parser.add_argument("task", nargs="*", help="Custom programming task")
    args = parser.parse_args()

    task = " ".join(args.task) if args.task else DEMO_TASK

    with tempfile.TemporaryDirectory(prefix="autogen_day7_") as work_dir:
        run_group_chat(task, work_dir)


if __name__ == "__main__":
    main()
