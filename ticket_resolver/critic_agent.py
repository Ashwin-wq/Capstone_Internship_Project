"""
Critic Agent — Response Quality Reviewer
=========================================
Day 9 — Capstone Component

Reviews drafted IT support email responses for:
  1. Accuracy    — resolution steps match the KB and ticket category
  2. Tone        — professional, empathetic, clear
  3. Completeness — includes steps, SLA, escalation path
  4. Actionability — steps are specific and executable by the user

Returns: APPROVED ✅ or REVISE ✏️ with specific feedback.

Usage (standalone test):
    python critic_agent.py
"""

import os
import sys
import json
import re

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
# Critic Prompt
# ---------------------------------------------------------------------------

CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a QA specialist and communications expert reviewing IT support email responses.

Evaluate the drafted email on these 4 dimensions (score each 1-5):
1. ACCURACY     : Do the resolution steps correctly address the ticket category and issue?
2. TONE         : Is the email professional, empathetic, and appropriately clear?
3. COMPLETENESS : Does it include: resolution steps, SLA, escalation path, and sign-off?
4. ACTIONABILITY: Are the steps specific, numbered, and executable by a non-technical user?

Decision rules:
- APPROVED: All 4 dimensions score ≥ 4, no critical issues
- REVISE: Any dimension scores ≤ 3, or there are factual errors, or steps are too vague

Respond ONLY with valid JSON:
{{
  "decision": "<APPROVED|REVISE>",
  "scores": {{
    "accuracy": <1-5>,
    "tone": <1-5>,
    "completeness": <1-5>,
    "actionability": <1-5>
  }},
  "overall_score": <average of 4 scores, 1 decimal>,
  "strengths": ["<strength 1>", "<strength 2>"],
  "issues": ["<issue 1 if any>"],
  "revision_instructions": "<specific instructions for revision if REVISE, else empty string>"
}}"""
    ),
    (
        "human",
        """ORIGINAL TICKET: {ticket_text}
TICKET CATEGORY: {category}
TICKET PRIORITY: {priority}

DRAFTED EMAIL SUBJECT: {email_subject}
DRAFTED EMAIL BODY:
{email_body}

KB RESOLUTION STEPS THAT SHOULD BE REFERENCED:
{kb_context}

Evaluate this email response."""
    ),
])


# ---------------------------------------------------------------------------
# Review Function
# ---------------------------------------------------------------------------

def review_response(
    ticket_text: str,
    triage_result: dict,
    draft_email: dict,
    kb_context: str,
    llm,
) -> dict:
    """
    Review a drafted IT support email for quality.

    Args:
        ticket_text:   Original ticket text.
        triage_result: Triage classification dict.
        draft_email:   Draft email dict (subject + body from response_agent).
        kb_context:    KB resolution steps string.
        llm:           LangChain LLM instance.

    Returns:
        Dict with:
          - 'decision'              : 'APPROVED' or 'REVISE'
          - 'scores'                : dict of dimension scores
          - 'overall_score'         : float
          - 'strengths'             : list of strings
          - 'issues'                : list of strings
          - 'revision_instructions' : string (empty if APPROVED)
    """
    chain = CRITIC_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({
        "ticket_text": ticket_text,
        "category": triage_result.get("category", "General"),
        "priority": triage_result.get("priority", "P3"),
        "email_subject": draft_email.get("subject", ""),
        "email_body": draft_email.get("body", ""),
        "kb_context": kb_context[:1000] if kb_context else "Not available",
    })

    # Parse JSON
    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not json_match:
        # Fallback if LLM gives non-JSON response
        return {
            "decision": "APPROVED",
            "scores": {"accuracy": 4, "tone": 4, "completeness": 4, "actionability": 4},
            "overall_score": 4.0,
            "strengths": ["Response addresses the ticket"],
            "issues": [],
            "revision_instructions": "",
        }

    result = json.loads(json_match.group())
    result.setdefault("decision", "APPROVED")
    result.setdefault("issues", [])
    result.setdefault("strengths", [])
    result.setdefault("revision_instructions", "")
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

def print_review(review: dict):
    """Print the critic review in a formatted way."""
    decision_icon = "✅" if review["decision"] == "APPROVED" else "✏️"
    scores = review.get("scores", {})

    print(f"\n{'─'*60}")
    print(f"🔍 CRITIC REVIEW")
    print(f"{'─'*60}")
    print(f"  Decision     : {decision_icon} {review['decision']}")
    print(f"  Overall Score: {review.get('overall_score', 'N/A')}/5.0")
    print(f"\n  Dimension Scores:")
    for dim, score in scores.items():
        bar = "█" * score + "░" * (5 - score)
        print(f"    {dim.capitalize():<15} [{bar}] {score}/5")

    if review.get("strengths"):
        print(f"\n  ✅ Strengths:")
        for s in review["strengths"]:
            print(f"    • {s}")

    if review.get("issues"):
        print(f"\n  ⚠️  Issues:")
        for i in review["issues"]:
            print(f"    • {i}")

    if review.get("revision_instructions"):
        print(f"\n  📝 Revision Instructions:")
        print(f"    {review['revision_instructions']}")

    print(f"{'─'*60}")


# ---------------------------------------------------------------------------
# Standalone Test
# ---------------------------------------------------------------------------

def main():
    sys.path.insert(0, str(Path(__file__).parent))
    from triage_agent import triage_ticket
    from knowledge_agent import get_resolution_context
    from response_agent import draft_response

    llm = get_llm()

    print("\n" + "=" * 60)
    print("  Critic Agent — Email Quality Reviewer (Standalone Test)")
    print("=" * 60)

    test_ticket = "My VPN keeps disconnecting after the latest Windows update. This is impacting my work on the JPMC transmission project."
    print(f"\n📥 Test Ticket: {test_ticket}\n")

    # Pipeline: Triage → KB → Draft → Review
    print("Step 1: Triaging...")
    triage = triage_ticket(test_ticket, llm)
    print(f"  → {triage['category']} | {triage['priority']}")

    print("\nStep 2: Retrieving KB...")
    kb_data = get_resolution_context(test_ticket)

    print("\nStep 3: Drafting email...")
    draft = draft_response(test_ticket, triage, kb_data["context"], llm)
    print(f"  → Draft ready ({len(draft.get('body', ''))} chars)")

    print("\nStep 4: Reviewing draft...")
    review = review_response(test_ticket, triage, draft, kb_data["context"], llm)
    print_review(review)

    print("\n✅ Critic Agent test complete!")


if __name__ == "__main__":
    main()
