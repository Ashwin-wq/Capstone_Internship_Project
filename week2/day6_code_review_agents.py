"""
Day 6 — AutoGen Foundations: Code Review Agents
================================================
Demonstrates:
- ConversableAgent, AssistantAgent, UserProxyAgent classes
- Two-agent conversation: Coder writes code, Reviewer executes + critiques
- LLM config via config_list (reads GOOGLE_API_KEY or OPENAI_API_KEY from .env)
- code_execution_config for safe local code execution
- Termination conditions: is_termination_msg

Conversation flow:
    User (task prompt)
         ↓
    AssistantAgent (Coder) → writes Python solution
         ↓
    UserProxyAgent (Reviewer) → executes code, provides feedback
         ↓ (loop until APPROVED or max_turns)
    [TERMINATE]

Usage:
    python day6_code_review_agents.py
    python day6_code_review_agents.py "Write a function to find all prime numbers up to N using the Sieve of Eratosthenes"
"""

import os
import sys
import argparse
import tempfile

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# LLM Configuration for AutoGen
# ---------------------------------------------------------------------------

def get_llm_config() -> dict:
    """
    Build AutoGen LLM config from environment variables.
    Supports Google Gemini via OpenAI-compatible endpoint or OpenAI directly.

    Returns:
        AutoGen llm_config dict.
    """
    openai_key = os.environ.get("OPENAI_API_KEY")
    google_key  = os.environ.get("GOOGLE_API_KEY")

    if openai_key and not openai_key.startswith("your-"):
        # Use OpenAI GPT-4o-mini
        config_list = [
            {
                "model": "gpt-4o-mini",
                "api_key": openai_key,
            }
        ]
    elif google_key:
        # Use Google Gemini via the google-generativeai native connector
        # AutoGen 0.2.x supports this via the "google" api_type
        config_list = [
            {
                "model": "gemini-3.5-flash",
                "api_key": google_key,
                "api_type": "google",
            }
        ]
    else:
        print("Error: Neither OPENAI_API_KEY nor GOOGLE_API_KEY found in .env")
        sys.exit(1)

    return {
        "config_list": config_list,
        "temperature": 0,
        "timeout": 120,
    }


# ---------------------------------------------------------------------------
# Termination Condition
# ---------------------------------------------------------------------------

def is_termination_msg(message: dict) -> bool:
    """
    Return True if the conversation should stop.
    Termination triggers:
      - Message contains 'APPROVED' (Reviewer accepted the code)
      - Message contains 'TERMINATE'
    """
    content = message.get("content", "") or ""
    return "APPROVED" in content or "TERMINATE" in content.upper()


# ---------------------------------------------------------------------------
# Main: Build and Run the Two-Agent Conversation
# ---------------------------------------------------------------------------

def run_code_review(task: str, work_dir: str):
    """
    Set up and run the Coder + Reviewer two-agent conversation.

    Args:
        task:     The coding task description.
        work_dir: Temporary directory for code execution.
    """
    try:
        import autogen
    except ImportError:
        print("Error: pyautogen not installed. Run: pip install pyautogen")
        sys.exit(1)

    llm_config = get_llm_config()

    # ── Agent 1: Coder (AssistantAgent) ──────────────────────────────────
    coder = autogen.AssistantAgent(
        name="Coder",
        system_message=(
            "You are an expert Python developer. "
            "When given a coding task:\n"
            "1. Write clean, well-documented Python code with docstrings.\n"
            "2. Include type hints.\n"
            "3. Add a simple test/demo at the bottom that runs when the file is executed.\n"
            "4. Always wrap code in ```python ... ``` blocks.\n"
            "5. After the Reviewer runs and approves your code, reply with 'TERMINATE'."
        ),
        llm_config=llm_config,
    )

    # ── Agent 2: Reviewer (UserProxyAgent) ───────────────────────────────
    reviewer = autogen.UserProxyAgent(
        name="Reviewer",
        human_input_mode="NEVER",         # fully autonomous
        is_termination_msg=is_termination_msg,
        max_consecutive_auto_reply=5,
        code_execution_config={
            "work_dir": work_dir,
            "use_docker": False,           # run locally (no Docker needed)
            "last_n_messages": 3,
        },
        system_message=(
            "You are a senior Python code reviewer.\n"
            "After executing the code:\n"
            "1. Report the execution output.\n"
            "2. Check for: correctness, edge cases, code quality, documentation.\n"
            "3. If the code is correct and well-written, say 'APPROVED ✅' and then 'TERMINATE'.\n"
            "4. If there are issues, clearly describe them so the Coder can fix them."
        ),
    )

    print("=" * 60)
    print("  AutoGen — Code Review Agents")
    print("  Coder (AssistantAgent) ↔ Reviewer (UserProxyAgent)")
    print("=" * 60)
    print(f"\n📋 Task: {task}\n")

    # Initiate the conversation: Reviewer gives the task to Coder
    reviewer.initiate_chat(
        recipient=coder,
        message=task,
        max_turns=8,
    )

    print("\n" + "=" * 60)
    print("✅ Code review conversation complete!")
    print(f"   Generated files saved to: {work_dir}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

DEMO_TASK = (
    "Write a Python function called `fibonacci_memo(n)` that returns the nth Fibonacci number "
    "using memoization (dynamic programming). Include:\n"
    "- A clear docstring explaining the algorithm\n"
    "- Type hints\n"
    "- Edge case handling for n <= 0\n"
    "- A demo that prints the first 15 Fibonacci numbers\n"
    "Make sure it's efficient and well-tested."
)


def main():
    parser = argparse.ArgumentParser(description="Day 6 — AutoGen Code Review Agents")
    parser.add_argument("task", nargs="*", help="Custom coding task (default: Fibonacci memoization)")
    args = parser.parse_args()

    task = " ".join(args.task) if args.task else DEMO_TASK

    # Use a temp dir for code execution (auto-cleaned after run)
    with tempfile.TemporaryDirectory(prefix="autogen_day6_") as work_dir:
        run_code_review(task, work_dir)


if __name__ == "__main__":
    main()
