"""
RAG Retriever — IT Support Knowledge Base
==========================================
Provides a LangChain RAG retriever over the IT knowledge base document.
Uses free HuggingFace embeddings (all-MiniLM-L6-v2) + FAISS — no embedding API costs.

This module is shared by:
  - knowledge_agent.py  (Day 8)
  - main.py             (Day 9 integration)
  - ui_streamlit.py     (Day 9 bonus UI)

Key functions:
  build_retriever()  — load/build the FAISS index and return a retriever
  retrieve(query)    — convenience wrapper for direct retrieval

Usage (standalone test):
    python rag_retriever.py
    python rag_retriever.py "VPN disconnecting after update"
    python rag_retriever.py --rebuild   # force re-index
"""

import sys
import argparse
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import VectorStoreRetriever

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
KB_DOC = HERE / "kb_docs" / "it_knowledge_base.txt"
FAISS_INDEX_DIR = HERE / "faiss_kb_index"

# ---------------------------------------------------------------------------
# Embeddings (free, no API key needed)
# ---------------------------------------------------------------------------

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Return a HuggingFace embedding model.
    Model: sentence-transformers/all-MiniLM-L6-v2
      - 384-dim embeddings
      - Fast, CPU-friendly, high quality for semantic search
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ---------------------------------------------------------------------------
# Document Loading & Chunking
# ---------------------------------------------------------------------------

def load_kb(kb_path: Path = KB_DOC) -> list:
    """
    Load the IT knowledge base and split into chunks.

    Chunking strategy:
      - Split on ISSUE/CATEGORY/RESOLUTION boundaries first
      - Then fall back to paragraph/sentence splits
      - Chunk size: 600 tokens (keeps a full issue + steps together)
      - Overlap: 100 tokens (preserves context across chunks)

    Args:
        kb_path: Path to the .txt knowledge base file.

    Returns:
        List of LangChain Document chunks.
    """
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {kb_path}")

    loader = TextLoader(str(kb_path), encoding="utf-8")
    docs = loader.load()
    print(f"  📄 Loaded KB: {kb_path.name} ({sum(len(d.page_content) for d in docs)} chars)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["---\n\n", "\nISSUE:", "\nCATEGORY:", "\nRESOLUTION", "\n\n", "\n", " "],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    print(f"  🔪 Split into {len(chunks)} chunks.")
    return chunks


# ---------------------------------------------------------------------------
# FAISS Index Builder
# ---------------------------------------------------------------------------

def build_vectorstore(chunks: list, embeddings: HuggingFaceEmbeddings, rebuild: bool = False) -> FAISS:
    """
    Create or load a FAISS vector store.

    Args:
        chunks:    Document chunks to embed.
        embeddings: HuggingFace embedding model.
        rebuild:   If True, re-embed even if index exists.

    Returns:
        FAISS vector store instance.
    """
    if FAISS_INDEX_DIR.exists() and not rebuild:
        print(f"  🗂️  Loading FAISS index from {FAISS_INDEX_DIR.name}/")
        return FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    print("  🔢 Embedding with HuggingFace all-MiniLM-L6-v2 (CPU, free)...")
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(FAISS_INDEX_DIR))
    print(f"  💾 Index saved to {FAISS_INDEX_DIR.name}/")
    return vs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_retriever(rebuild: bool = False, k: int = 3) -> VectorStoreRetriever:
    """
    Build and return the IT Knowledge Base retriever.

    Args:
        rebuild: Force re-index even if FAISS index exists.
        k:       Number of documents to retrieve per query.

    Returns:
        LangChain VectorStoreRetriever ready for use in chains.
    """
    embeddings = get_embeddings()
    chunks = load_kb()
    vs = build_vectorstore(chunks, embeddings, rebuild=rebuild)
    retriever = vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    return retriever


def retrieve(query: str, k: int = 3, rebuild: bool = False) -> list[dict]:
    """
    Retrieve the top-k most relevant KB entries for a query.

    Args:
        query:   The search query (e.g., ticket description).
        k:       Number of results to return.
        rebuild: Force re-index.

    Returns:
        List of dicts with 'content' and 'score' keys.
    """
    embeddings = get_embeddings()
    chunks = load_kb()
    vs = build_vectorstore(chunks, embeddings, rebuild=rebuild)
    results = vs.similarity_search_with_score(query, k=k)
    return [
        {
            "content": doc.page_content,
            "score": float(score),
            "source": doc.metadata.get("source", "KB"),
        }
        for doc, score in results
    ]


# ---------------------------------------------------------------------------
# Standalone Test / Demo
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="IT KB RAG Retriever — standalone test")
    parser.add_argument("query", nargs="*", help="Query to test (default: runs demo queries)")
    parser.add_argument("--rebuild", action="store_true", help="Force re-embed the KB")
    parser.add_argument("--k", type=int, default=3, help="Number of results (default: 3)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  IT KB RAG Retriever — Test Mode")
    print("  Embeddings: HuggingFace all-MiniLM-L6-v2 (free)")
    print("  Vector Store: FAISS (local)")
    print("=" * 60 + "\n")

    demo_queries = [
        "VPN keeps disconnecting after the latest update",
        "Account locked out, forgot password",
        "Laptop screen flickering when plugged in",
        "Can't access the shared network drive",
        "Outlook not syncing emails",
    ]

    queries = [" ".join(args.query)] if args.query else demo_queries

    for query in queries:
        print(f"\n🔍 Query: {query}")
        print("─" * 50)
        results = retrieve(query, k=args.k, rebuild=args.rebuild)
        for i, r in enumerate(results, 1):
            score_pct = max(0, (1 - r["score"]) * 100)  # FAISS L2: lower=better, convert to similarity %
            print(f"\n  [{i}] Similarity: {score_pct:.1f}%")
            print(f"  {r['content'][:300]}{'...' if len(r['content']) > 300 else ''}")

    print("\n" + "=" * 60)
    print("✅ Retriever test complete! FAISS index is ready for agents.")


if __name__ == "__main__":
    main()
