"""
Day 5 — LangGraph Multi-Agent RAG: Researcher + Writer
=======================================================
Demonstrates:
- Multi-agent pattern in LangGraph: Supervisor → Researcher → Writer
- Shared TypedDict state passed between agent nodes
- LangChain RAG retriever used as a tool inside the Researcher node
- Two-agent pipeline with conditional routing back to supervisor

Graph topology:
    [START] → supervisor → researcher → writer → [END]
                ↑__________________________↑  (if writer needs more context)

Architecture:
    Supervisor  : decides whether to research first or go straight to writing
    Researcher  : uses HuggingFace+FAISS RAG retriever to fetch relevant context
    Writer      : uses retrieved context + original question to draft a full answer

Usage:
    python day5_multi_agent_rag.py
    python day5_multi_agent_rag.py "What is TechCorp's pricing?"
    python day5_multi_agent_rag.py --stream "How do I set up 2FA?"
"""

import os
import sys
import argparse
from typing import TypedDict, List, Literal, Optional
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

HERE = Path(__file__).parent
FAQ_DOC = HERE / "sample_faq.txt"
FAISS_INDEX_DIR = HERE / "faiss_index_day3"   # reuse Day 3 index if built

# ---------------------------------------------------------------------------
# 1. Shared State Schema
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """
    Shared state flowing through all agent nodes.

    Fields:
        question:         Original user question.
        retrieved_docs:   List of retrieved document chunks (strings).
        draft_answer:     Draft answer from the Writer agent.
        final_answer:     Polished final answer.
        next:             Routing signal for the supervisor node.
        iteration:        How many research→write cycles have occurred.
    """
    question: str
    retrieved_docs: List[str]
    draft_answer: str
    final_answer: str
    next: str
    iteration: int


# ---------------------------------------------------------------------------
# 2. RAG Retriever (reusable component from Day 3)
# ---------------------------------------------------------------------------

def build_retriever(force_rebuild: bool = False):
    """
    Build or load a FAISS retriever over sample_faq.txt.
    Uses free HuggingFace embeddings — no API key needed.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if FAISS_INDEX_DIR.exists() and not force_rebuild:
        print(f"🗂️  Reusing FAISS index from {FAISS_INDEX_DIR}/")
        vs = FAISS.load_local(
            str(FAISS_INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )
    else:
        print(f"🔢 Building FAISS index from {FAQ_DOC.name}...")
        loader = TextLoader(str(FAQ_DOC), encoding="utf-8")
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
        chunks = splitter.split_documents(docs)
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(str(FAISS_INDEX_DIR))
        print(f"   Saved to {FAISS_INDEX_DIR}/")

    return vs.as_retriever(search_kwargs={"k": 3})


# ---------------------------------------------------------------------------
# 3. Agent Node Functions
# ---------------------------------------------------------------------------

def supervisor_node(state: AgentState, llm) -> AgentState:
    """
    Supervisor node: decides whether to route to researcher or end.
    For simplicity: always research first, then write, then end.
    On iteration 0 → researcher. After iteration 1 → end.
    """
    iteration = state.get("iteration", 0)
    if iteration == 0:
        next_node = "researcher"
    else:
        next_node = "end"

    print(f"  [supervisor] iteration={iteration} → routing to '{next_node}'")
    return {**state, "next": next_node, "iteration": iteration}


def researcher_node(state: AgentState, retriever) -> AgentState:
    """
    Researcher agent: uses the RAG retriever to find relevant context.
    Retrieves top-3 chunks from the knowledge base.
    """
    question = state["question"]
    print(f"  [researcher] retrieving context for: '{question[:60]}...'")
    docs = retriever.invoke(question)
    doc_texts = [doc.page_content for doc in docs]

    print(f"  [researcher] found {len(doc_texts)} relevant chunks.")
    return {
        **state,
        "retrieved_docs": doc_texts,
        "iteration": state.get("iteration", 0) + 1,
    }


def writer_node(state: AgentState, llm) -> AgentState:
    """
    Writer agent: uses retrieved context to draft a comprehensive answer.
    """
    context = "\n\n---\n\n".join(state.get("retrieved_docs", []))
    question = state["question"]

    print(f"  [writer] drafting answer using {len(state.get('retrieved_docs', []))} context chunks...")

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an expert technical writer and support specialist.\n"
         "Using ONLY the provided context below, write a thorough, professional answer to the question.\n"
         "Structure your answer with:\n"
         "  1. A direct answer in the first sentence\n"
         "  2. Step-by-step details (if applicable)\n"
         "  3. Any relevant caveats or additional info\n\n"
         "If the context does not contain the answer, say so clearly.\n\n"
         "Context:\n{context}"),
        ("human", "Question: {question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    draft = chain.invoke({"context": context, "question": question})

    print(f"  [writer] draft complete ({len(draft)} chars).")
    return {**state, "draft_answer": draft, "final_answer": draft}


# ---------------------------------------------------------------------------
# 4. Routing Logic
# ---------------------------------------------------------------------------

def route_supervisor(state: AgentState) -> Literal["researcher", "__end__"]:
    """Route based on supervisor's 'next' field."""
    nxt = state.get("next", "researcher")
    if nxt == "end":
        return END
    return nxt


# ---------------------------------------------------------------------------
# 5. Graph Construction
# ---------------------------------------------------------------------------

def build_graph(llm, retriever):
    """
    Build and compile the Researcher + Writer multi-agent LangGraph.

    Args:
        llm:       LangChain LLM instance.
        retriever: LangChain retriever (FAISS-backed).

    Returns:
        Compiled StateGraph app.
    """
    def _supervisor(state):  return supervisor_node(state, llm)
    def _researcher(state):  return researcher_node(state, retriever)
    def _writer(state):      return writer_node(state, llm)

    graph = StateGraph(AgentState)
    graph.add_node("supervisor",  _supervisor)
    graph.add_node("researcher",  _researcher)
    graph.add_node("writer",      _writer)

    # Entry → supervisor
    graph.add_edge(START, "supervisor")

    # Supervisor → researcher or END
    graph.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {"researcher": "researcher", END: END},
    )

    # researcher → writer → supervisor (loop back for quality check)
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer",     "supervisor")

    memory = MemorySaver()
    return graph.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# 6. Main / Demo
# ---------------------------------------------------------------------------

DEMO_QUESTIONS = [
    "What pricing plans does TechCorp offer?",
    "How do I enable two-factor authentication?",
    "What is TechCorp's uptime SLA guarantee?",
]


def run_query(app, question: str, stream: bool = False, thread_id: str = "t1"):
    """Run a single query through the multi-agent graph."""
    init_state: AgentState = {
        "question": question,
        "retrieved_docs": [],
        "draft_answer": "",
        "final_answer": "",
        "next": "",
        "iteration": 0,
    }
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n{'='*60}")
    print(f"❓ Question: {question}")
    print(f"{'='*60}")

    if stream:
        final = {}
        for step in app.stream(init_state, config=config):
            node = list(step.keys())[0]
            print(f"  ↳ [stream] {node}")
            final = list(step.values())[0]
        answer = final.get("final_answer", "(no answer)")
    else:
        result = app.invoke(init_state, config=config)
        answer = result.get("final_answer", "(no answer)")

    print(f"\n📝 Final Answer:\n{answer}")
    print(f"\n{'─'*60}")


def main():
    parser = argparse.ArgumentParser(description="Day 5 — Multi-Agent RAG LangGraph")
    parser.add_argument("query", nargs="*", help="Custom question")
    parser.add_argument("--stream", action="store_true", help="Use stream mode")
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY not set in .env")
        sys.exit(1)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0.3,
        google_api_key=api_key,
    )

    retriever = build_retriever()
    app = build_graph(llm, retriever)

    print("\n" + "=" * 60)
    print("  Day 5 — Multi-Agent LangGraph: Researcher + Writer")
    print("  Flow: START → Supervisor → Researcher → Writer → END")
    print("=" * 60)

    if args.query:
        run_query(app, " ".join(args.query), stream=args.stream, thread_id="user")
    else:
        for i, q in enumerate(DEMO_QUESTIONS):
            run_query(app, q, stream=args.stream, thread_id=f"demo_{i}")

    print("\n✅ Done! The Researcher+Writer graph ran successfully.")
    print("   Day 3's FAISS RAG retriever was reused as the research tool.")


if __name__ == "__main__":
    main()
