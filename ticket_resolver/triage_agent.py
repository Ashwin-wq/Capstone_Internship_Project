"""
Triage Agent — IT Support Ticket Classifier
============================================
Day 8 — Capstone Component

Classifies incoming IT support tickets into:
  Category: Network | Application | Access | Hardware
  Priority: P1 (Critical) | P2 (High) | P3 (Medium)

Uses AutoGen AssistantAgent with structured output (JSON).

P1: Complete service outage, account lockout, device won't boot
P2: Significant degradation — VPN issues, app crashes, access denied
P3: Minor issues — slow performance, cosmetic issues, low-impact problems

Usage (standalone test):
    python triage_agent.py
    python triage_agent.py "My VPN keeps disconnecting after the latest update"
"""

import os
import sys
import json
import re
import argparse

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ---------------------------------------------------------------------------
# Priority & Category Definitions
# ---------------------------------------------------------------------------

CATEGORIES = ["Network", "Application", "Access", "Hardware"]
PRIORITIES = {
    "P1": "Critical — complete outage, security incident, device won't boot",
    "P2": "High     — significant degradation, VPN issues, app crashes, access denied",
    "P3": "Medium   — minor issues, slow performance, cosmetic problems",
}

TRIAGE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert IT support triage specialist with 10+ years of experience.
Analyze the incoming support ticket and classify it.

CATEGORIES:
- Network: VPN, Wi-Fi, internet connectivity, firewall, network drives (if access via network path)
- Application: Software crashes, app errors, Microsoft 365, email, performance issues  
- Access: Password/account lockout, permissions, shared drive access denied, MFA issues
- Hardware: Physical device issues — screen, keyboard, mouse, battery, won't power on

PRIORITY RULES:
- P1 (Critical): Complete inability to work — account locked out of all systems, device won't boot, security breach, entire office network down
- P2 (High): Significantly impacts productivity — VPN disconnecting, app crashing repeatedly, access denied to work-critical resources
- P3 (Medium): Minor inconvenience — slow performance, cosmetic issues, intermittent problems

Respond ONLY with valid JSON in this exact format:
{{
  "category": "<Network|Application|Access|Hardware>",
  "priority": "<P1|P2|P3>",
  "priority_label": "<Critical|High|Medium>",
  "confidence": "<High|Medium|Low>",
  "issue_summary": "<One sentence describing the core issue>",
  "reasoning": "<2-3 sentences explaining your classification decision>"
}}"""
    ),
    ("human", "Ticket: {ticket_text}"),
])


# ---------------------------------------------------------------------------
# Triage Function (LangChain-based, reusable)
# ---------------------------------------------------------------------------

def triage_ticket(ticket_text: str, llm) -> dict:
    """
    Classify a support ticket by category and priority.

    Args:
        ticket_text: Raw text of the support ticket.
        llm: LangChain LLM instance.

    Returns:
        Dict with keys: category, priority, priority_label, confidence,
                        issue_summary, reasoning.

    Raises:
        ValueError: If the LLM response cannot be parsed as valid JSON.
    """
    chain = TRIAGE_PROMPT | llm | StrOutputParser()
    raw_response = chain.invoke({"ticket_text": ticket_text})

    # Extract JSON from the response (handle markdown code blocks)
    json_match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if not json_match:
        raise ValueError(f"Could not extract JSON from triage response:\n{raw_response}")

    result = json.loads(json_match.group())

    # Validate required fields
    required_fields = ["category", "priority", "priority_label", "confidence", "issue_summary", "reasoning"]
    missing = [f for f in required_fields if f not in result]
    if missing:
        raise ValueError(f"Triage response missing fields: {missing}")

    # Validate category and priority values
    if result["category"] not in CATEGORIES:
        result["category"] = "Application"  # safe default
    if result["priority"] not in PRIORITIES:
        result["priority"] = "P3"

    return result


def get_llm():
    """Build LLM: Google Gemini 2.5 Flash preferred, OpenAI fallback."""
    google_key = os.environ.get('GOOGLE_API_KEY', '')
    openai_key = os.environ.get('OPENAI_API_KEY', '')
    if google_key and not google_key.startswith('your-'):
        return ChatGoogleGenerativeAI(model='gemini-3.1-flash-lite', temperature=0.1, google_api_key=google_key)
    elif openai_key and not openai_key.startswith('your-'):
        return ChatOpenAI(model='gpt-4o-mini', temperature=0.1, api_key=openai_key)
    else:
        print('Error: No API key in .env'); import sys; sys.exit(1)


# ---------------------------------------------------------------------------
# Pretty Printer
# ---------------------------------------------------------------------------

def print_triage_result(ticket: str, result: dict):
    """Pretty-print a triage classification result."""
    priority_icons = {"P1": "🔴", "P2": "🟡", "P3": "🟢"}
    cat_icons = {"Network": "🌐", "Application": "💻", "Access": "🔑", "Hardware": "🖥️"}

    p_icon = priority_icons.get(result["priority"], "⚪")
    c_icon = cat_icons.get(result["category"], "📋")

    print(f"\n{'─'*60}")
    print(f"📥 TICKET: {ticket[:100]}{'...' if len(ticket) > 100 else ''}")
    print(f"{'─'*60}")
    print(f"  {c_icon} Category  : {result['category']}")
    print(f"  {p_icon} Priority  : {result['priority']} — {result['priority_label']}")
    print(f"  🎯 Confidence : {result['confidence']}")
    print(f"  📝 Summary    : {result['issue_summary']}")
    print(f"  💭 Reasoning  : {result['reasoning']}")
    print(f"{'─'*60}")


# ---------------------------------------------------------------------------
# Demo Tickets
# ---------------------------------------------------------------------------

DEMO_TICKETS = [
    "My VPN keeps disconnecting after the latest Windows update. This is impacting my work on the JPMC transmission project.",
    "I can't log in at all — my account says it's locked and I need to access the system urgently for a client presentation in 30 minutes.",
    "My laptop screen has been flickering since yesterday. It's still usable but quite distracting.",
    "I'm getting 'Access Denied' when I try to open the shared marketing drive at \\\\corpserver\\Marketing.",
    "Microsoft Teams keeps crashing every time I try to join a meeting. I've restarted my laptop twice already.",
]


def main():
    parser = argparse.ArgumentParser(description="Triage Agent — IT Ticket Classifier")
    parser.add_argument("ticket", nargs="*", help="Ticket text to classify")
    parser.add_argument("--demo", action="store_true", help="Run all demo tickets")
    args = parser.parse_args()

    llm = get_llm()

    print("\n" + "=" * 60)
    print("  IT Support Triage Agent")
    print("  Classifies: Network | Application | Access | Hardware")
    print("  Prioritizes: P1 (Critical) | P2 (High) | P3 (Medium)")
    print("=" * 60)

    if args.ticket:
        ticket_text = " ".join(args.ticket)
        result = triage_ticket(ticket_text, llm)
        print_triage_result(ticket_text, result)
    else:
        # Run demo tickets
        tickets = DEMO_TICKETS
        print(f"\nRunning {len(tickets)} demo tickets...\n")
        for ticket in tickets:
            try:
                result = triage_ticket(ticket, llm)
                print_triage_result(ticket, result)
            except Exception as e:
                print(f"  ❌ Error triaging ticket: {e}")

    print("\n✅ Triage agent test complete!")


if __name__ == "__main__":
    main()
