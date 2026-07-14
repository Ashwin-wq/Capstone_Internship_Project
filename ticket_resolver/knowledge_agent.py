"""
Knowledge Agent — RAG-Backed IT Resolution Retriever
=====================================================
Day 8 — Capstone Component

Wraps the FAISS RAG retriever as an AutoGen tool so agents can query
the IT Knowledge Base for resolution steps.

Provides:
  - knowledge_search(query)  : AutoGen-registered function for agents
  - get_resolution_context() : direct Python function for main.py integration

Usage (standalone test):
    python knowledge_agent.py
    python knowledge_agent.py "VPN keeps disconnecting"
"""

import sys
import argparse
from pathlib import Path
from typing import Annotated

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# Add parent to path so ticket_resolver modules can be imported
sys.path.insert(0, str(Path(__file__).parent))

from rag_retriever import build_retriever, retrieve

# ---------------------------------------------------------------------------
# AutoGen Tool: knowledge_search
# ---------------------------------------------------------------------------

def knowledge_search(
    query: Annotated[str, "The IT issue or ticket description to search the knowledge base for"],
    k: Annotated[int, "Number of resolution steps to retrieve (default 3)"] = 3,
) -> str:
    """
    Search the IT Knowledge Base for resolution steps relevant to the given query.

    This tool uses semantic search (FAISS + HuggingFace embeddings) to find
    the most relevant IT support procedures from the knowledge base.

    Args:
        query: Description of the IT issue (e.g., 'VPN disconnecting after update').
        k:     Number of KB entries to return.

    Returns:
        Formatted string with ranked resolution steps from the KB.
        Returns a fallback message if no relevant results are found.
    """
    try:
        results = retrieve(query, k=k)
    except Exception as e:
        return f"[Knowledge Base Error] Could not search KB: {e}"

    if not results:
        return (
            "No relevant information found in the Knowledge Base for this query.\n"
            "Recommendation: Escalate to Level 2 support or schedule an on-site visit."
        )

    # Format results as a readable context block
    formatted = [f"[Knowledge Base Search Results for: '{query}']\n"]
    for i, r in enumerate(results, 1):
        formatted.append(f"\n--- Result {i} ---\n{r['content']}")

    formatted.append(
        "\n\n[Note: If the above steps don't resolve the issue, "
        "escalate to Level 2 support via IT Portal > Escalate Ticket.]"
    )
    return "\n".join(formatted)


# ---------------------------------------------------------------------------
# Direct API for non-AutoGen usage (main.py integration)
# ---------------------------------------------------------------------------

def get_resolution_context(query: str, k: int = 3) -> dict:
    """
    Retrieve resolution context for a ticket query.
    Returns structured data for use in LangChain chains or as agent context.

    Args:
        query: The search query (ticket description or classified issue).
        k:     Number of KB results to return.

    Returns:
        Dict with:
          - 'context'  : formatted string of resolution steps (for LLM prompts)
          - 'raw_docs' : list of raw content strings
          - 'found'    : True if relevant results were found
    """
    try:
        results = retrieve(query, k=k)
    except Exception as e:
        return {
            "context": f"KB retrieval failed: {e}. Escalate to Level 2 support.",
            "raw_docs": [],
            "found": False,
        }

    if not results:
        return {
            "context": "No relevant KB article found. Recommend on-site support or Level 2 escalation.",
            "raw_docs": [],
            "found": False,
        }

    context_parts = []
    raw_docs = []
    for r in results:
        context_parts.append(r["content"])
        raw_docs.append(r["content"])

    return {
        "context": "\n\n---\n\n".join(context_parts),
        "raw_docs": raw_docs,
        "found": True,
    }


# ---------------------------------------------------------------------------
# Standalone Test
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Knowledge Agent — IT KB Retrieval Test")
    parser.add_argument("query", nargs="*", help="Query to search the KB for")
    parser.add_argument("--k", type=int, default=3, help="Number of results (default: 3)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Knowledge Agent — IT KB RAG Retrieval")
    print("  Source: kb_docs/it_knowledge_base.txt")
    print("  Embeddings: HuggingFace all-MiniLM-L6-v2 (free)")
    print("=" * 60)

    demo_queries = [
        "VPN keeps disconnecting after the latest update",
        "Account locked out, can't log in",
        "Laptop screen flickering",
        "Can't access shared network drive",
    ]

    queries = [" ".join(args.query)] if args.query else demo_queries

    for query in queries:
        print(f"\n🔍 Searching: '{query}'")
        print("─" * 50)
        result = get_resolution_context(query, k=args.k)
        if result["found"]:
            print(result["context"][:800] + ("..." if len(result["context"]) > 800 else ""))
        else:
            print("⚠️  " + result["context"])

    print("\n" + "=" * 60)
    print("✅ Knowledge Agent test complete!")
    print(f"   knowledge_search() is ready to be registered as an AutoGen tool.")


if __name__ == "__main__":
    main()
