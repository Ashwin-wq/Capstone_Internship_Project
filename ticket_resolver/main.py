"""
Main — Automated IT Support Ticket Resolver
============================================
Day 9 — Capstone Integration

Integrates all 4 agents into a complete pipeline:
  1. Triage Agent    → classifies ticket (category + priority)
  2. Knowledge Agent → retrieves resolution steps from KB via RAG
  3. Response Agent  → drafts professional email response
  4. Critic Agent    → reviews and approves/revises the draft

Pipeline:
    [Input Ticket]
          ↓
    [Triage Agent] → category + priority + issue summary
          ↓
    [Knowledge Agent] → retrieves top-3 KB resolution steps (RAG)
          ↓
    [Response Agent] → drafts email (subject + body)
          ↓
    [Critic Agent] → reviews: APPROVED ✅ or REVISE ✏️
          ↓ (if REVISE, Response Agent redrafts once)
    [Final Output] → prints structured result

Usage:
    python main.py                          # processes all sample tickets
    python main.py --ticket "Your ticket"  # process a single ticket
    python main.py --ticket "..." --verbose # show all intermediate steps
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

# Add current directory to path for module imports
sys.path.insert(0, str(Path(__file__).parent))

from triage_agent import triage_ticket, print_triage_result
from knowledge_agent import get_resolution_context
from response_agent import draft_response, print_draft
from critic_agent import review_response, print_review

load_dotenv()

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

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
# Core Pipeline
# ---------------------------------------------------------------------------

def process_ticket(
    ticket_text: str,
    llm,
    verbose: bool = False,
    max_revision_attempts: int = 1,
) -> dict:
    """
    Run the full 4-agent pipeline on a single ticket.

    Args:
        ticket_text:           Raw ticket text from the user.
        llm:                   LangChain LLM instance (shared across agents).
        verbose:               If True, print intermediate agent outputs.
        max_revision_attempts: Max times to ask Response Agent to revise.

    Returns:
        Dict with:
          - 'ticket'         : original ticket text
          - 'triage'         : triage classification result
          - 'kb_context'     : KB resolution steps retrieved
          - 'draft_email'    : final email draft
          - 'critic_review'  : critic review result
          - 'revision_count' : how many revisions were made
          - 'status'         : 'APPROVED' or 'REVISED_APPROVED' or 'SENT_UNREVIEWED'
          - 'timestamp'      : ISO timestamp
    """
    print(f"\n{'='*65}")
    print(f"🎫 Processing Ticket")
    print(f"{'='*65}")
    print(f"📥 {ticket_text}")

    timestamp = datetime.now().isoformat()

    # ── Step 1: Triage ────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("🔀 Step 1/4 — Triage Agent: Classifying ticket...")
    triage = triage_ticket(ticket_text, llm)
    if verbose:
        print_triage_result(ticket_text, triage)
    else:
        print(f"  → Category: {triage['category']} | Priority: {triage['priority']} | "
              f"Confidence: {triage['confidence']}")

    # ── Step 2: Knowledge Retrieval ────────────────────────────────────
    print(f"\n{'─'*65}")
    print("📚 Step 2/4 — Knowledge Agent: Retrieving resolution steps...")
    # Use the issue summary for a more focused search
    search_query = f"{triage.get('issue_summary', ticket_text)} {triage.get('category', '')}"
    kb_data = get_resolution_context(search_query, k=3)

    if kb_data["found"]:
        print(f"  → Found {len(kb_data['raw_docs'])} relevant KB articles.")
    else:
        print("  ⚠️  No exact KB match found — using generic guidance.")

    if verbose:
        print("\n  KB Context Preview:")
        print("  " + kb_data["context"][:400].replace("\n", "\n  ") + "...")

    # ── Step 3: Draft Response ─────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("✉️  Step 3/4 — Response Agent: Drafting email...")
    draft = draft_response(ticket_text, triage, kb_data["context"], llm)
    if verbose:
        print_draft(draft)
    else:
        print(f"  → Draft ready: '{draft.get('subject', 'N/A')}'")

    # ── Step 4: Critic Review (with one revision loop) ─────────────────
    print(f"\n{'─'*65}")
    print("🔍 Step 4/4 — Critic Agent: Reviewing draft...")
    review = review_response(ticket_text, triage, draft, kb_data["context"], llm)
    if verbose:
        print_review(review)
    else:
        print(f"  → Decision: {review['decision']} | Score: {review.get('overall_score', 'N/A')}/5.0")

    revision_count = 0

    # If REVISE, attempt one redraft
    if review["decision"] == "REVISE" and max_revision_attempts > 0:
        print(f"\n  ✏️  Critic requested revision: {review.get('revision_instructions', '')[:120]}")
        print("  🔄 Re-running Response Agent with critic feedback...")

        # Enrich KB context with critic's revision instructions
        enriched_instructions = (
            f"{kb_data['context']}\n\n"
            f"[REVISION REQUIRED]\n"
            f"Please address these issues:\n{review.get('revision_instructions', '')}"
        )
        draft = draft_response(ticket_text, triage, enriched_instructions, llm)
        revision_count = 1

        # Re-review the revised draft
        print("  🔍 Re-reviewing revised draft...")
        review = review_response(ticket_text, triage, draft, kb_data["context"], llm)
        if verbose:
            print_review(review)
        else:
            print(f"  → Revised Decision: {review['decision']} | Score: {review.get('overall_score', 'N/A')}/5.0")

    # Determine final status
    if review["decision"] == "APPROVED":
        status = "APPROVED" if revision_count == 0 else "REVISED_APPROVED"
    else:
        status = "SENT_UNREVIEWED"  # sent despite critic's reservations

    return {
        "ticket": ticket_text,
        "triage": triage,
        "kb_context": kb_data["context"],
        "draft_email": draft,
        "critic_review": review,
        "revision_count": revision_count,
        "status": status,
        "timestamp": timestamp,
    }


# ---------------------------------------------------------------------------
# Output Printer
# ---------------------------------------------------------------------------

def print_final_result(result: dict):
    """Print the complete structured output for a processed ticket."""
    triage = result["triage"]
    draft = result["draft_email"]
    review = result["critic_review"]

    priority_icons = {"P1": "🔴", "P2": "🟡", "P3": "🟢"}
    p_icon = priority_icons.get(triage["priority"], "⚪")
    status_icon = {"APPROVED": "✅", "REVISED_APPROVED": "✅✏️", "SENT_UNREVIEWED": "⚠️"}.get(result["status"], "📤")

    print(f"\n{'═'*65}")
    print(f"  📊 TICKET RESOLUTION SUMMARY")
    print(f"{'═'*65}")
    print(f"  {p_icon} Priority    : {triage['priority']} — {triage['priority_label']}")
    print(f"  📂 Category   : {triage['category']}")
    print(f"  🎯 Confidence : {triage['confidence']}")
    print(f"  📝 Issue      : {triage['issue_summary']}")
    print(f"  📚 KB Match   : {'Yes' if result['kb_context'] else 'No (fallback used)'}")
    print(f"  ✏️  Revisions  : {result['revision_count']}")
    print(f"  {status_icon} Status     : {result['status']}")
    print(f"  ⭐ Quality    : {review.get('overall_score', 'N/A')}/5.0")
    print(f"\n{'─'*65}")
    print(f"  📧 FINAL EMAIL")
    print(f"{'─'*65}")
    print(f"  Subject: {draft.get('subject', 'N/A')}")
    print(f"\n{draft.get('body', '')}")
    print(f"{'═'*65}\n")


# ---------------------------------------------------------------------------
# Sample Tickets Loader
# ---------------------------------------------------------------------------

def load_sample_tickets(path: Path) -> list[str]:
    """Load tickets from sample_tickets.txt file."""
    if not path.exists():
        return []
    tickets = []
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Parse TICKET: blocks
    import re
    matches = re.findall(r"TICKET\s*\d*\s*:\s*(.*?)(?=TICKET\s*\d*\s*:|$)", content, re.DOTALL)
    for m in matches:
        t = m.strip()
        if t:
            tickets.append(t)
    return tickets if tickets else [line.strip() for line in content.splitlines() if line.strip() and not line.startswith("#")]


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="IT Support Ticket Resolver — 4-Agent Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --ticket "My VPN keeps disconnecting after the update"
  python main.py --ticket "Account locked" --verbose
  python main.py --all --verbose
        """,
    )
    parser.add_argument("--ticket", help="Process a single ticket text")
    parser.add_argument("--all", action="store_true", help="Process all sample tickets")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show intermediate agent outputs")
    parser.add_argument("--save", help="Save results to a JSON file")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  🤖 Automated IT Support Ticket Resolver")
    print("  Agents: Triage → Knowledge → Response → Critic")
    print("  RAG: HuggingFace + FAISS (free embeddings)")
    print("=" * 65)

    llm = get_llm()

    # Determine which tickets to process
    if args.ticket:
        tickets = [args.ticket]
    else:
        sample_path = Path(__file__).parent / "sample_tickets.txt"
        tickets = load_sample_tickets(sample_path)
        if not tickets:
            print("\n⚠️  No sample tickets found. Creating a demo ticket...")
            tickets = [
                "My VPN keeps disconnecting after the latest Windows update. This is impacting my JPMC transmission work."
            ]

    print(f"\n📋 Processing {len(tickets)} ticket(s)...\n")

    all_results = []
    for i, ticket in enumerate(tickets, 1):
        print(f"\n{'#'*65}")
        print(f"  TICKET {i}/{len(tickets)}")
        print(f"{'#'*65}")
        try:
            result = process_ticket(ticket, llm, verbose=args.verbose)
            print_final_result(result)
            all_results.append(result)
        except Exception as e:
            print(f"\n❌ Error processing ticket: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print(f"\n{'═'*65}")
    print(f"  📈 BATCH SUMMARY")
    print(f"{'═'*65}")
    approved = sum(1 for r in all_results if "APPROVED" in r.get("status", ""))
    print(f"  Total processed : {len(all_results)}")
    print(f"  Approved        : {approved}")
    print(f"  Revisions needed: {sum(r.get('revision_count', 0) for r in all_results)}")
    avg_score = sum(r["critic_review"].get("overall_score", 0) for r in all_results) / max(len(all_results), 1)
    print(f"  Avg quality     : {avg_score:.1f}/5.0")

    # Save results
    if args.save:
        output_path = Path(args.save)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to: {output_path}")

    print(f"\n✅ Done! Processed {len(all_results)} ticket(s).")


if __name__ == "__main__":
    main()
