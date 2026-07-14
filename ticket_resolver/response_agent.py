"""
Response Agent — IT Support Email Drafter
==========================================
Day 9 — Capstone Component

Drafts a professional email response to the user based on:
  - Triage classification (category + priority)
  - Resolution steps from the Knowledge Agent (RAG)
  - SLA commitments based on priority level

Output format:
  Subject: ...
  Body: Greeting → Acknowledgement → Resolution Steps → SLA → Sign-off

Usage (standalone test):
    python response_agent.py
"""

import os
import sys
import json
import re
import argparse

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ---------------------------------------------------------------------------
# SLA Table
# ---------------------------------------------------------------------------

SLA_TABLE = {
    "P1": "1 business hour (24/7 emergency support available at +1-800-CORP-ITC)",
    "P2": "4 business hours (Mon–Fri, 9 AM – 9 PM EST)",
    "P3": "24 business hours (Mon–Fri, 9 AM – 9 PM EST)",
}

RESPONSE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a senior IT support specialist drafting professional email responses.

Write a clear, empathetic, and actionable email response to the user.

The email MUST follow this exact structure:
1. Subject line (concise, describes the issue)
2. Opening: Acknowledge receipt and the user's issue by name (use "Hello," if no name given)
3. Empathy line: Acknowledge the impact on their work
4. Resolution steps: Numbered list of exact steps to try, from the KB context
5. SLA commitment: State when they can expect resolution
6. Escalation path: What to do if steps don't work
7. Professional sign-off

TONE: Professional, warm, clear. No jargon. Write as if to a non-technical user.
FORMATTING: Use plain text with numbered lists. Do NOT use markdown headers in the email body.

Respond ONLY with valid JSON:
{{
  "subject": "<email subject line>",
  "body": "<complete email body>",
  "resolution_steps_count": <number of steps included>,
  "estimated_resolution": "<SLA commitment>"
}}"""
    ),
    (
        "human",
        """Ticket Information:
Ticket Text: {ticket_text}
Category: {category}
Priority: {priority} — {priority_label}
Issue Summary: {issue_summary}
SLA Target: {sla}

Knowledge Base Resolution Steps:
{kb_context}

Draft a professional email response addressing this ticket."""
    ),
])


# ---------------------------------------------------------------------------
# Draft Response Function
# ---------------------------------------------------------------------------

def draft_response(
    ticket_text: str,
    triage_result: dict,
    kb_context: str,
    llm,
) -> dict:
    """
    Draft a professional IT support email response.

    Args:
        ticket_text:   Original ticket text from the user.
        triage_result: Dict from triage_agent.triage_ticket() with category, priority, etc.
        kb_context:    Resolution steps string from knowledge_agent.get_resolution_context().
        llm:           LangChain LLM instance.

    Returns:
        Dict with:
          - 'subject': Email subject line
          - 'body': Full email body
          - 'resolution_steps_count': Number of steps included
          - 'estimated_resolution': SLA string
    """
    priority = triage_result.get("priority", "P3")
    sla = SLA_TABLE.get(priority, SLA_TABLE["P3"])

    # Fallback KB context if nothing retrieved
    if not kb_context or len(kb_context.strip()) < 20:
        kb_context = (
            "No specific KB article found. General guidance:\n"
            "1. Restart the affected application or device.\n"
            "2. Ensure your software is up to date.\n"
            "3. If issue persists, contact Level 2 support via IT Portal."
        )

    chain = RESPONSE_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "ticket_text": ticket_text,
        "category": triage_result.get("category", "General"),
        "priority": priority,
        "priority_label": triage_result.get("priority_label", "Medium"),
        "issue_summary": triage_result.get("issue_summary", "IT support issue"),
        "sla": sla,
        "kb_context": kb_context,
    })

    # Parse JSON from response
    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not json_match:
        # Fallback: return raw as body
        return {
            "subject": f"Re: {triage_result.get('issue_summary', 'Your IT Support Request')}",
            "body": raw,
            "resolution_steps_count": 0,
            "estimated_resolution": sla,
        }

    result = json.loads(json_match.group())
    result.setdefault("estimated_resolution", sla)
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

def print_draft(draft: dict):
    """Print the drafted email in a formatted way."""
    print(f"\n{'─'*60}")
    print(f"📧 DRAFT EMAIL")
    print(f"{'─'*60}")
    print(f"SUBJECT: {draft['subject']}")
    print(f"{'─'*60}")
    print(draft["body"])
    print(f"{'─'*60}")
    print(f"📊 Steps included: {draft.get('resolution_steps_count', 'N/A')}")
    print(f"⏱️  SLA: {draft.get('estimated_resolution', 'N/A')}")


# ---------------------------------------------------------------------------
# Standalone Test
# ---------------------------------------------------------------------------

def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from triage_agent import triage_ticket
    from knowledge_agent import get_resolution_context

    llm = get_llm()

    print("\n" + "=" * 60)
    print("  Response Agent — IT Email Drafter (Standalone Test)")
    print("=" * 60)

    test_ticket = "My VPN keeps disconnecting after the latest Windows update. This is impacting my work on the JPMC transmission project."

    print(f"\n📥 Test Ticket: {test_ticket}\n")

    # Step 1: Triage
    print("Step 1: Triaging ticket...")
    triage = triage_ticket(test_ticket, llm)
    print(f"  → Category: {triage['category']} | Priority: {triage['priority']}")

    # Step 2: Retrieve KB
    print("\nStep 2: Retrieving KB context...")
    kb_data = get_resolution_context(test_ticket)
    print(f"  → KB found: {kb_data['found']} | Docs: {len(kb_data['raw_docs'])}")

    # Step 3: Draft email
    print("\nStep 3: Drafting email response...")
    draft = draft_response(test_ticket, triage, kb_data["context"], llm)
    print_draft(draft)

    print("\n✅ Response Agent test complete!")


if __name__ == "__main__":
    main()
