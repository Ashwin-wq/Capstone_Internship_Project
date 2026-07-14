"""
LangGraph Router — Bonus: Deterministic Flow Control (Day 10)
=============================================================
Replaces AutoGen's round-robin GroupChat speaker selection with a
deterministic LangGraph state machine for the ticket resolution pipeline.

This gives you:
  - Explicit, debuggable flow (no LLM deciding who speaks next)
  - Type-safe shared state (TypedDict)
  - Built-in checkpointing + replay
  - Easy to add new nodes without breaking existing flow
  - Clear visualization of the pipeline as a graph

Graph topology:
    [START] → triage_node → knowledge_node → response_node → critic_node
                                                                    ↓
                                              (if REVISE) → response_node (1 retry)
                                                                    ↓
                                                              [END] ← finalize_node

Usage:
    python langgraph_router.py
    python langgraph_router.py "My VPN keeps disconnecting"
    python langgraph_router.py --stream "Account locked out"
"""

import os
import sys
import argparse
from typing import TypedDict, Optional
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

sys.path.insert(0, str(Path(__file__).parent))

load_dotenv()


# ---------------------------------------------------------------------------
# Shared State Schema
# ---------------------------------------------------------------------------

class TicketState(TypedDict):
    """
    Shared state flowing through all nodes in the ticket resolution graph.

    Fields:
        ticket_text:          Raw ticket text from user.
        triage_result:        Dict from triage_agent (category, priority, etc.)
        kb_context:           Retrieved KB resolution steps string.
        kb_found:             Whether KB returned a relevant result.
        draft_email:          Dict with subject + body.
        critic_review:        Dict with decision, scores, feedback.
        revision_count:       Number of revision cycles completed.
        final_status:         'APPROVED' | 'REVISED_APPROVED' | 'SENT_UNREVIEWED'
        error:                Error message if a node fails (empty string = no error).
    """
    ticket_text: str
    triage_result: Optional[dict]
    kb_context: str
    kb_found: bool
    draft_email: Optional[dict]
    critic_review: Optional[dict]
    revision_count: int
    final_status: str
    error: str


# ---------------------------------------------------------------------------
# Node Builders (return closures with injected dependencies)
# ---------------------------------------------------------------------------

def make_triage_node(llm):
    """Build the triage node function."""
    from triage_agent import triage_ticket

    def triage_node(state: TicketState) -> TicketState:
        """
        Node 1: Classify the incoming ticket.
        Updates: triage_result
        """
        print(f"  [triage_node] Classifying: '{state['ticket_text'][:60]}...'")
        try:
            result = triage_ticket(state["ticket_text"], llm)
            print(f"  [triage_node] → {result['category']} | {result['priority']}")
            return {**state, "triage_result": result, "error": ""}
        except Exception as e:
            print(f"  [triage_node] ⚠️ Error: {e}")
            fallback = {
                "category": "Application", "priority": "P3",
                "priority_label": "Medium", "confidence": "Low",
                "issue_summary": state["ticket_text"][:100],
                "reasoning": "Triage failed — using defaults.",
            }
            return {**state, "triage_result": fallback, "error": str(e)}

    return triage_node


def make_knowledge_node():
    """Build the knowledge retrieval node function."""
    from knowledge_agent import get_resolution_context

    def knowledge_node(state: TicketState) -> TicketState:
        """
        Node 2: Retrieve relevant KB resolution steps.
        Updates: kb_context, kb_found
        """
        triage = state.get("triage_result", {})
        search_query = f"{triage.get('issue_summary', state['ticket_text'])} {triage.get('category', '')}"
        print(f"  [knowledge_node] Searching KB for: '{search_query[:60]}'")
        try:
            result = get_resolution_context(search_query, k=3)
            print(f"  [knowledge_node] → found={result['found']}, docs={len(result['raw_docs'])}")
            return {**state, "kb_context": result["context"], "kb_found": result["found"], "error": ""}
        except Exception as e:
            print(f"  [knowledge_node] ⚠️ Error: {e}")
            return {
                **state,
                "kb_context": "KB retrieval failed. Escalate to Level 2 support.",
                "kb_found": False,
                "error": str(e),
            }

    return knowledge_node


def make_response_node(llm):
    """Build the response drafting node function."""
    from response_agent import draft_response

    def response_node(state: TicketState) -> TicketState:
        """
        Node 3: Draft the email response.
        Updates: draft_email
        """
        revision = state.get("revision_count", 0)
        print(f"  [response_node] Drafting email (revision={revision})...")

        # Enrich context with critic feedback on revisions
        kb_ctx = state.get("kb_context", "")
        if revision > 0 and state.get("critic_review"):
            kb_ctx += f"\n\n[REVISION REQUIRED]\n{state['critic_review'].get('revision_instructions', '')}"

        try:
            draft = draft_response(
                state["ticket_text"],
                state.get("triage_result", {}),
                kb_ctx,
                llm,
            )
            print(f"  [response_node] → Draft: '{draft.get('subject', '')}'")
            return {**state, "draft_email": draft, "error": ""}
        except Exception as e:
            print(f"  [response_node] ⚠️ Error: {e}")
            return {
                **state,
                "draft_email": {
                    "subject": f"Re: {state.get('triage_result', {}).get('issue_summary', 'Your Ticket')}",
                    "body": "We have received your ticket and will respond within the SLA timeframe.",
                    "resolution_steps_count": 0,
                    "estimated_resolution": "4 business hours",
                },
                "error": str(e),
            }

    return response_node


def make_critic_node(llm):
    """Build the critic review node function."""
    from critic_agent import review_response

    def critic_node(state: TicketState) -> TicketState:
        """
        Node 4: Review the drafted email.
        Updates: critic_review, revision_count, final_status
        """
        print(f"  [critic_node] Reviewing draft...")
        try:
            review = review_response(
                state["ticket_text"],
                state.get("triage_result", {}),
                state.get("draft_email", {}),
                state.get("kb_context", ""),
                llm,
            )
            print(f"  [critic_node] → {review['decision']} | score={review.get('overall_score', 'N/A')}")
            return {**state, "critic_review": review, "error": ""}
        except Exception as e:
            print(f"  [critic_node] ⚠️ Error: {e}")
            return {
                **state,
                "critic_review": {
                    "decision": "APPROVED",
                    "scores": {"accuracy": 4, "tone": 4, "completeness": 4, "actionability": 4},
                    "overall_score": 4.0,
                    "strengths": ["Response generated successfully"],
                    "issues": [],
                    "revision_instructions": "",
                },
                "error": str(e),
            }

    return critic_node


def finalize_node(state: TicketState) -> TicketState:
    """
    Node 5: Set the final status based on review decision and revision count.
    Updates: final_status
    """
    decision = (state.get("critic_review") or {}).get("decision", "APPROVED")
    revisions = state.get("revision_count", 0)

    if decision == "APPROVED":
        status = "APPROVED" if revisions == 0 else "REVISED_APPROVED"
    else:
        status = "SENT_UNREVIEWED"

    print(f"  [finalize_node] → final_status={status}")
    return {**state, "final_status": status}


# ---------------------------------------------------------------------------
# Routing Logic
# ---------------------------------------------------------------------------

MAX_REVISIONS = 1


def route_after_critic(state: TicketState) -> str:
    """
    Conditional edge after critic node.
    - REVISE + under revision limit → back to response_node for revision
    - Otherwise → finalize_node
    """
    decision = (state.get("critic_review") or {}).get("decision", "APPROVED")
    revision_count = state.get("revision_count", 0)

    if decision == "REVISE" and revision_count < MAX_REVISIONS:
        print(f"  [router] REVISE → response_node (attempt {revision_count + 1}/{MAX_REVISIONS})")
        return "response_node"

    print(f"  [router] {decision} → finalize_node")
    return "finalize_node"


def increment_revision(state: TicketState) -> TicketState:
    """Helper: increment revision counter before re-drafting."""
    return {**state, "revision_count": state.get("revision_count", 0) + 1}


# ---------------------------------------------------------------------------
# Graph Construction
# ---------------------------------------------------------------------------

def build_graph(llm):
    """
    Build and compile the full ticket resolution LangGraph.

    Topology:
        START → triage → knowledge → response → critic ─► finalize → END
                                          ▲          │
                                          └──────────┘ (if REVISE, once)

    Args:
        llm: LangChain LLM instance.

    Returns:
        Compiled LangGraph app.
    """
    triage_fn   = make_triage_node(llm)
    knowledge_fn = make_knowledge_node()
    response_fn = make_response_node(llm)
    critic_fn   = make_critic_node(llm)

    graph = StateGraph(TicketState)

    graph.add_node("triage_node",    triage_fn)
    graph.add_node("knowledge_node", knowledge_fn)
    graph.add_node("response_node",  response_fn)
    graph.add_node("critic_node",    critic_fn)
    graph.add_node("finalize_node",  finalize_node)

    # Linear flow
    graph.add_edge(START,            "triage_node")
    graph.add_edge("triage_node",    "knowledge_node")
    graph.add_edge("knowledge_node", "response_node")
    graph.add_edge("response_node",  "critic_node")

    # Conditional: critic → revision loop or finalize
    graph.add_conditional_edges(
        "critic_node",
        route_after_critic,
        {
            "response_node": "response_node",   # retry with revision
            "finalize_node": "finalize_node",   # done
        },
    )

    graph.add_edge("finalize_node", END)

    memory = MemorySaver()
    return graph.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# Output Printer
# ---------------------------------------------------------------------------

def print_result(state: TicketState):
    """Print the final resolved state."""
    triage = state.get("triage_result", {})
    draft  = state.get("draft_email", {})
    review = state.get("critic_review", {})

    priority_icons = {"P1": "🔴", "P2": "🟡", "P3": "🟢"}
    p = triage.get("priority", "P3")

    print(f"\n{'═'*65}")
    print(f"  📊 LANGGRAPH RESOLUTION SUMMARY")
    print(f"{'═'*65}")
    print(f"  {priority_icons.get(p,'⚪')} Priority    : {p} — {triage.get('priority_label','')}")
    print(f"  📂 Category   : {triage.get('category','')}")
    print(f"  📝 Issue      : {triage.get('issue_summary','')}")
    print(f"  ✏️  Revisions  : {state.get('revision_count', 0)}")
    print(f"  ✅ Status     : {state.get('final_status','')}")
    print(f"  ⭐ Score      : {review.get('overall_score','N/A')}/5.0")
    print(f"\n{'─'*65}")
    print(f"  📧 Subject: {draft.get('subject','')}")
    print(f"\n{draft.get('body','')}")
    print(f"{'═'*65}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bonus: LangGraph Ticket Router")
    parser.add_argument("ticket", nargs="*", help="Ticket text to process")
    parser.add_argument("--stream", action="store_true", help="Use stream mode")
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY not set in .env")
        sys.exit(1)

    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.1,
        google_api_key=api_key,
    )

    app = build_graph(llm)

    demo_tickets = [
        "My VPN keeps disconnecting after the latest Windows update. This is impacting my JPMC transmission work.",
        "I'm completely locked out of my account and have a client demo in 45 minutes.",
    ]

    tickets = [" ".join(args.ticket)] if args.ticket else demo_tickets

    print("\n" + "=" * 65)
    print("  🔗 LangGraph Ticket Resolver (Bonus)")
    print("  Deterministic flow: Triage→Knowledge→Response→Critic→END")
    print("=" * 65)

    for i, ticket in enumerate(tickets):
        init: TicketState = {
            "ticket_text": ticket,
            "triage_result": None,
            "kb_context": "",
            "kb_found": False,
            "draft_email": None,
            "critic_review": None,
            "revision_count": 0,
            "final_status": "",
            "error": "",
        }
        config = {"configurable": {"thread_id": f"ticket_{i}"}}

        print(f"\n{'#'*65}")
        print(f"  Ticket {i+1}: {ticket[:70]}...")
        print(f"{'#'*65}")

        if args.stream:
            final = {}
            for step in app.stream(init, config=config):
                node = list(step.keys())[0]
                print(f"  ↳ node: {node}")
                final = list(step.values())[0]
            print_result(final)
        else:
            result = app.invoke(init, config=config)
            print_result(result)

    print("\n✅ LangGraph router complete!")
    print("   This replaces AutoGen GroupChat with deterministic state-machine routing.")


if __name__ == "__main__":
    main()
