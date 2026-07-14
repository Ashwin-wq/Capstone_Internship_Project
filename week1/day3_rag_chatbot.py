"""
Day 3 — RAG Chatbot with LangChain (Modern LCEL Approach)
==========================================================
Demonstrates:
- Document loading with TextLoader
- RecursiveCharacterTextSplitter for chunking
- HuggingFaceEmbeddings (free, no API key needed)
- FAISS local vector store
- Pure LCEL retrieval chain (langchain.chains is removed in v1.3+)
- Source document citations

Usage:
    python week1/day3_rag_chatbot.py
    python week1/day3_rag_chatbot.py --demo     # run preset demo queries
    python week1/day3_rag_chatbot.py --query "What is the VPN reset process?"
"""

import os
import sys
import argparse
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCRIPT_DIR     = Path(__file__).parent
FAQ_PATH       = SCRIPT_DIR / "sample_faq.txt"
INDEX_DIR      = SCRIPT_DIR / "faiss_day3_index"
EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE     = 500
CHUNK_OVERLAP  = 50


# ---------------------------------------------------------------------------
# LLM Factory
# ---------------------------------------------------------------------------
def get_llm():
    """Build LLM: Google Gemini 2.5 Flash preferred, OpenAI fallback."""
    google_key = os.environ.get("GOOGLE_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    if google_key and not google_key.startswith("your-"):
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash", temperature=0, google_api_key=google_key
        )
    elif openai_key and not openai_key.startswith("your-"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_key)
    else:
        print("Error: No API key in .env")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Vector Store
# ---------------------------------------------------------------------------
def build_or_load_vectorstore() -> FAISS:
    """
    Build (or load from cache) a FAISS vector store from sample_faq.txt.

    Returns:
        FAISS vector store with the FAQ document embedded.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    if INDEX_DIR.exists():
        print(f"  📂 Loading cached FAISS index from {INDEX_DIR.name}/")
        return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)

    print(f"  📄 Loading document: {FAQ_PATH.name}")
    loader = TextLoader(str(FAQ_PATH), encoding="utf-8")
    docs = loader.load()

    print(f"  ✂️  Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    print(f"  → {len(chunks)} chunks created")

    print(f"  🔢 Embedding with {EMBED_MODEL} (CPU, free)...")
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"  💾 Index saved to {INDEX_DIR.name}/")
    return vs


# ---------------------------------------------------------------------------
# RAG Chain (pure LCEL — no langchain.chains)
# ---------------------------------------------------------------------------
def build_rag_chain(llm, vectorstore: FAISS):
    """
    Build a RAG chain using pure LCEL.

    Chain:
      question → retriever → format_docs + question → prompt → llm → parser

    Args:
        llm:         LangChain LLM instance.
        vectorstore: FAISS vectorstore with embedded FAQ chunks.

    Returns:
        (chain, retriever) tuple.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful IT support assistant. "
         "Answer the question using ONLY the context provided. "
         "If the answer is not in the context, say 'I don't have that information in the knowledge base.' "
         "Always be concise and professional.\n\n"
         "Context:\n{context}"),
        ("human", "{question}"),
    ])

    # Pure LCEL chain: parallel retrieval + pass-through question
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


# ---------------------------------------------------------------------------
# Query Runner
# ---------------------------------------------------------------------------
def ask(rag_chain, retriever, question: str, show_sources: bool = True):
    """
    Run a question through the RAG chain and print results with citations.

    Args:
        rag_chain:    Compiled LCEL RAG chain.
        retriever:    Vector store retriever (for fetching source docs).
        question:     User question string.
        show_sources: Whether to print retrieved source chunks.
    """
    print(f"\n{'─'*58}")
    print(f"  ❓ Q: {question}")
    print(f"{'─'*58}")

    answer = rag_chain.invoke(question)
    print(f"  💬 A: {answer}")

    if show_sources:
        source_docs = retriever.invoke(question)
        print(f"\n  📚 Sources ({len(source_docs)} chunks retrieved):")
        for i, doc in enumerate(source_docs, 1):
            preview = doc.page_content[:120].replace("\n", " ")
            print(f"    [{i}] {preview}...")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Day 3 — RAG Chatbot")
    parser.add_argument("--demo",  action="store_true", help="Run preset demo queries")
    parser.add_argument("--query", help="Ask a single question")
    args = parser.parse_args()

    print("\n" + "="*58)
    print("  Day 3 — RAG Chatbot (HuggingFace + FAISS + LCEL)")
    print("  Embeddings: all-MiniLM-L6-v2 (free, local)")
    print("  Vector Store: FAISS (persisted locally)")
    print("="*58 + "\n")

    # Build vector store
    vectorstore = build_or_load_vectorstore()

    # Build LLM + chain
    llm = get_llm()
    rag_chain, retriever = build_rag_chain(llm, vectorstore)

    print("\n✅ RAG chain ready!\n")

    if args.query:
        ask(rag_chain, retriever, args.query)
    elif args.demo or True:  # Always run demo when called standalone
        demo_questions = [
            "How do I reset my corporate password?",
            "What should I do if my VPN keeps disconnecting?",
            "How do I request access to a shared network drive?",
            "What is the SLA for P1 support tickets?",
        ]
        print("  Running demo queries...\n")
        for q in demo_questions:
            ask(rag_chain, retriever, q, show_sources=False)

    print(f"\n{'='*58}")
    print("  ✅ Day 3 complete — RAG chatbot working!")
    print("="*58)


if __name__ == "__main__":
    main()
