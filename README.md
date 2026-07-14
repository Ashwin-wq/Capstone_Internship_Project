# AI & Automation Intern Capstone 🤖
**10-Day Training Program | July 1–14, 2026**
**LangChain · LangGraph · AutoGen**

---

## Program Overview

| Days | Topic | Key Skills |
|---|---|---|
| 1–3 | LangChain Foundations | LCEL, Memory, RAG |
| 4–5 | LangGraph | State graphs, multi-agent |
| 6–7 | AutoGen | GroupChat, tool registration |
| 8–10 | Capstone | IT Ticket Resolver (4-agent system) |

---

## Quick Start

```bash
# 1. Activate virtual environment
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# 2. Set your API key in .env
# GOOGLE_API_KEY=your-key-here

# 3. Run any day's deliverable
python simple_chain.py                        # Day 1
python week1/day2_chatbot_with_memory.py      # Day 2
python week1/day3_rag_chatbot.py --demo       # Day 3
python week1/day4_intent_router_graph.py      # Day 4
python week1/day5_multi_agent_rag.py          # Day 5
python week2/day6_code_review_agents.py       # Day 6
python week2/day7_group_chat_tools.py         # Day 7
python ticket_resolver/main.py               # ⭐ Capstone
streamlit run ticket_resolver/ui_streamlit.py # 🎁 Bonus UI
```

---

## Week 1 — LangChain & LangGraph

### Day 1 — [`simple_chain.py`](simple_chain.py)
**3-step LCEL chain:** Translate → Summarize → Reformat as blockquote
- `ChatPromptTemplate` + pipe `|` operator + `StrOutputParser`
- `invoke()`, `batch()`, `stream()` Runnable interface

### Day 2 — [`week1/day2_chatbot_with_memory.py`](week1/day2_chatbot_with_memory.py) + [`week1/day2_agent_tools.py`](week1/day2_agent_tools.py)
**Memory chatbot:** `ConversationBufferMemory` vs `ConversationSummaryMemory`
**ReAct agent:** `@tool` decorator, `AgentExecutor`, calculator + string reverser

### Day 3 — [`week1/day3_rag_chatbot.py`](week1/day3_rag_chatbot.py)
**Full RAG pipeline:**
- `TextLoader` → `RecursiveCharacterTextSplitter` → HuggingFace embeddings → FAISS
- `create_retrieval_chain` + `RunnableWithMessageHistory`
- Source citations in every answer

### Day 4 — [`week1/day4_intent_router_graph.py`](week1/day4_intent_router_graph.py)
**LangGraph intent router:**
- `StateGraph` + `TypedDict` state schema
- Conditional edges: question / task / chitchat routing
- `MemorySaver` checkpointing

### Day 5 — [`week1/day5_multi_agent_rag.py`](week1/day5_multi_agent_rag.py)
**Multi-agent LangGraph:**
- Supervisor → Researcher (RAG) → Writer nodes
- Reuses Day 3's FAISS retriever as a research tool

---

## Week 2 — AutoGen

### Day 6 — [`week2/day6_code_review_agents.py`](week2/day6_code_review_agents.py)
**Two-agent code review:**
- `AssistantAgent` (Coder) + `UserProxyAgent` (Reviewer + executor)
- `code_execution_config`, `is_termination_msg`

### Day 7 — [`week2/day7_group_chat_tools.py`](week2/day7_group_chat_tools.py)
**3-agent GroupChat:**
- Planner + Coder + Critic
- `GroupChatManager`, `speaker_selection_method="auto"`
- `register_function` for Planner's search tool

---

## Capstone — [`ticket_resolver/`](ticket_resolver/)

**Automated IT Support Ticket Resolver** — see [`ticket_resolver/README.md`](ticket_resolver/README.md) for full docs.

```
Input ticket → Triage → KB Lookup (RAG) → Email Draft → Quality Review → Output
```

**Bonus features included:**
- 🎁 Streamlit web UI (`ui_streamlit.py`)
- 🎁 LangGraph deterministic router (`langgraph_router.py`)

---

## Environment Setup

```bash
# Create and activate venv
python -m venv .venv
.venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt

# Copy .env template
copy .env.example .env
# Then edit .env and add: GOOGLE_API_KEY=your-key-here
```

### `.env` file
```env
GOOGLE_API_KEY=your-google-gemini-api-key-here
OPENAI_API_KEY=your-openai-key-here-optional
```

> **Free tier note:** Embeddings use HuggingFace `all-MiniLM-L6-v2` — no API key or cost for vector search.

---

## Key Concepts Learned

| Concept | Where Used |
|---|---|
| LCEL pipe `\|` operator | Day 1, all chains |
| `PromptTemplate` / `ChatPromptTemplate` | All days |
| `ConversationBufferMemory` | Day 2 |
| RAG pipeline (load → split → embed → retrieve) | Day 3, Day 8 |
| `StateGraph` + `TypedDict` | Days 4, 5, bonus |
| Conditional edges in LangGraph | Days 4, 5, bonus |
| `MemorySaver` checkpointing | Days 4, 5, bonus |
| AutoGen `AssistantAgent` + `UserProxyAgent` | Day 6 |
| AutoGen `GroupChat` + `GroupChatManager` | Day 7 |
| Tool registration in AutoGen | Day 7 |
| FAISS vector store (local) | Days 3, 8 |
| HuggingFace embeddings | Days 3, 8 |
| Structured JSON output from LLM | Days 8–10 |
| Streamlit UI | Bonus |
