# Automated IT Support Ticket Resolver 🎫

> **Intern Capstone Project — AI & Automation Team**
> Days 8–10 | LangChain + LangGraph + AutoGen

---

## Overview

An end-to-end **multi-agent AI system** that automatically triages, researches, drafts, and quality-reviews IT support tickets — replacing hours of manual work with a 4-agent pipeline that runs in under 30 seconds per ticket.

### Problem Statement
IT support teams receive hundreds of tickets daily. Manual triage, knowledge-base lookup, and response drafting consumes significant time and introduces inconsistency. This system automates the entire pipeline.

### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                  IT Support Ticket Resolver                      │
│                                                                  │
│  Input Ticket (plain text)                                       │
│       │                                                          │
│       ▼                                                          │
│  ┌──────────────┐    Category: Network / App / Access / Hardware │
│  │ 1. Triage    │ →  Priority: P1 (1hr) / P2 (4hr) / P3 (24hr) │
│  │   Agent      │    Confidence + Reasoning                       │
│  └──────┬───────┘                                                │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────┐    RAG over IT KB (15 issues)                  │
│  │ 2. Knowledge │ →  HuggingFace embeddings (free)               │
│  │   Agent      │    FAISS vector store (local)                  │
│  └──────┬───────┘    Top-3 relevant resolution steps             │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────┐    Professional email: Subject + Body          │
│  │ 3. Response  │ →  Numbered resolution steps                   │
│  │   Agent      │    SLA commitment + escalation path            │
│  └──────┬───────┘                                                │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────┐    Scores: Accuracy/Tone/Completeness/Action   │
│  │ 4. Critic    │ →  APPROVED ✅ or REVISE ✏️                    │
│  │   Agent      │    (Response Agent redrafts once if REVISE)    │
│  └──────┬───────┘                                                │
│         │                                                        │
│         ▼                                                        │
│  Final Output: Structured Report + Ready-to-Send Email           │
└─────────────────────────────────────────────────────────────────┘

BONUS: LangGraph Router replaces AutoGen GroupChat for deterministic flow
BONUS: Streamlit UI for web-based ticket submission
```

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- A Google (Gemini) API key **or** OpenAI API key

### 2. Install Dependencies

```bash
# From intern_capstone/ (parent directory)
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux

pip install -r ticket_resolver/requirements.txt
```

### 3. Configure API Key

```bash
# Copy the example .env file to the parent directory
cp ticket_resolver/.env.example .env
```

Edit `.env`:
```env
GOOGLE_API_KEY=your-google-gemini-api-key-here
```

> **Note:** Only the LLM calls cost money. Embeddings use **HuggingFace** (100% free).

### 4. Run the Ticket Resolver

```bash
# Process all 5 sample tickets
python ticket_resolver/main.py

# Process a single ticket
python ticket_resolver/main.py --ticket "My VPN keeps disconnecting after the update"

# Verbose mode (shows all intermediate agent outputs)
python ticket_resolver/main.py --ticket "Account locked out" --verbose

# Save results to JSON
python ticket_resolver/main.py --save results.json
```

### 5. Launch the Streamlit UI (Bonus)

```bash
streamlit run ticket_resolver/ui_streamlit.py
```
Then open `http://localhost:8501` in your browser.

### 6. Run the LangGraph Router (Bonus)

```bash
python ticket_resolver/langgraph_router.py
python ticket_resolver/langgraph_router.py "VPN disconnecting" --stream
```

---

## Project Structure

```
ticket_resolver/
├── kb_docs/
│   └── it_knowledge_base.txt    # 15 IT issues with resolution steps
├── rag_retriever.py             # HuggingFace + FAISS RAG pipeline
├── triage_agent.py              # Ticket classifier (category + priority)
├── knowledge_agent.py           # RAG tool wrapper for agents
├── response_agent.py            # Email drafter
├── critic_agent.py              # Quality reviewer (scores + APPROVED/REVISE)
├── main.py                      # ⭐ Main integration (run this!)
├── sample_tickets.txt           # 5 test tickets across all categories
├── ui_streamlit.py              # 🎁 BONUS: Streamlit web UI
├── langgraph_router.py          # 🎁 BONUS: LangGraph deterministic router
├── requirements.txt
├── .env.example
└── README.md                    # ← You are here
```

---

## Individual Agent Testing

Each agent can be tested standalone:

```bash
# Test RAG retriever (no LLM needed)
python ticket_resolver/rag_retriever.py
python ticket_resolver/rag_retriever.py "VPN disconnecting" --rebuild

# Test triage agent
python ticket_resolver/triage_agent.py
python ticket_resolver/triage_agent.py "My screen is flickering"

# Test knowledge agent (RAG)
python ticket_resolver/knowledge_agent.py
python ticket_resolver/knowledge_agent.py "account locked"

# Test response agent (full pipeline to draft)
python ticket_resolver/response_agent.py

# Test critic agent (full pipeline to review)
python ticket_resolver/critic_agent.py
```

---

## Sample Tickets

The 5 test cases in `sample_tickets.txt` cover all 4 categories:

| # | Category | Priority | Issue |
|---|---|---|---|
| 1 | Network | P2 | VPN disconnecting after Windows update |
| 2 | Access | P1 | Account locked out — critical meeting in 45 min |
| 3 | Hardware | P3 | Laptop screen flickering intermittently |
| 4 | Access | P2 | Access denied to shared marketing drive |
| 5 | Application | P2 | Microsoft Teams crashing on every meeting join |

---

## Technology Stack

| Component | Technology | Notes |
|---|---|---|
| LLM | Google Gemini 2.5 Flash | Configurable via .env |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace) | **Free, no API key** |
| Vector Store | FAISS (local) | Persisted in `faiss_kb_index/` |
| Orchestration | LangChain LCEL | Chains for each agent |
| Flow Control | LangGraph (bonus) | Deterministic state machine |
| UI | Streamlit (bonus) | Web interface |

---

## Bonus Features

### 🎁 Streamlit UI
- Submit tickets via a web form
- Real-time agent step display
- Priority badges (P1=red, P2=orange, P3=green)
- Critic quality scores with visual bars
- Email preview with copy-to-clipboard
- Processing history sidebar

### 🎁 LangGraph Router
Replaces AutoGen's round-robin GroupChat speaker selection with a **deterministic state machine**:
- Explicit, debuggable flow (no LLM choosing who speaks next)
- Type-safe shared state (`TypedDict`)
- Built-in checkpointing + conversation replay
- Conditional revision loop (Critic → Response → Critic)

**Why LangGraph over AutoGen GroupChat?**
- AutoGen GroupChat: flexible but non-deterministic (LLM chooses next speaker)
- LangGraph Router: predictable, faster, easier to debug, production-ready

---

## Evaluation Rubric Coverage

| Criterion | Implementation |
|---|---|
| LangChain RAG (20pts) | `rag_retriever.py` + `knowledge_agent.py` — HuggingFace+FAISS, top-3 retrieval |
| Multi-Agent Setup (20pts) | 4-agent pipeline in `main.py`: Triage→Knowledge→Response→Critic |
| Triage Accuracy (15pts) | `triage_agent.py` — JSON output with category, priority, confidence, reasoning |
| Response Quality (15pts) | `response_agent.py` — professional email with numbered steps + SLA |
| Code Quality (10pts) | Docstrings, type hints, `.env`, modular structure, README |
| Demo Presentation (10pts) | See demo notes below |
| Streamlit UI Bonus (+5pts) | `ui_streamlit.py` — full web interface |
| LangGraph Bonus (+5pts) | `langgraph_router.py` — deterministic routing |

---

## Demo Presentation Notes (Day 10)

### 15-Minute Demo Script

**[0:00–2:00] Problem Statement**
- IT teams get 100+ tickets/day
- Manual triage + research + drafting = ~15 min per ticket
- Our system: under 30 seconds, consistent quality

**[2:00–5:00] Architecture Walkthrough**
- Show the ASCII diagram above
- Explain each agent's role
- Highlight: RAG uses free embeddings (no extra API costs)
- Highlight: LangGraph bonus adds deterministic routing

**[5:00–12:00] Live Demo**
```bash
python ticket_resolver/main.py --verbose
```
- Ticket 1: VPN (Network/P2) — show KB retrieval + email
- Ticket 2: Account Lockout (Access/P1) — show P1 urgency handling
- Ticket 5: Teams Crash (Application/P2) — show app-specific steps

Also demo the Streamlit UI:
```bash
streamlit run ticket_resolver/ui_streamlit.py
```

**[12:00–14:00] Challenges & Solutions**

| Challenge | Solution |
|---|---|
| AutoGen speaker selection non-deterministic | Added LangGraph bonus router for deterministic flow |
| Critic might reject all drafts | Added 1-revision retry loop; fallback to SENT_UNREVIEWED |
| KB retrieval sometimes misses edge cases | Used issue summary + category as enriched search query |
| Embedding cost | HuggingFace all-MiniLM-L6-v2 — completely free, CPU-only |

**[14:00–15:00] Q&A**

---

## Development Notes

- FAISS index is built once and cached in `faiss_kb_index/` — delete this folder to force rebuild
- The `rag_retriever.py --rebuild` flag re-embeds the KB
- Conversation history is handled per-ticket (no cross-ticket contamination)
- The revision loop runs at most once (configurable via `max_revision_attempts` in `main.py`)

---

## Contact

**Intern:** 2nd Year CSE — AI & Automation Team
**Training Period:** July 1–14, 2026
**Mentor:** IT Automation Lead
