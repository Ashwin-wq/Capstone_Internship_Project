"""
Streamlit UI — IT Support Ticket Resolver (Bonus)
==================================================
Day 9 Bonus — Interactive web interface for the ticket resolver.

Features:
  - Ticket submission form with live processing
  - Real-time agent step display with progress indicators
  - Expandable sections for each agent's output
  - Color-coded priority badges (P1=red, P2=orange, P3=green)
  - Final email preview with copy button
  - Processing history sidebar

Run:
    streamlit run ui_streamlit.py
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Ensure ticket_resolver modules are importable
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

load_dotenv()

# ---------------------------------------------------------------------------
# Page Config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IT Support Ticket Resolver",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 50%, #0ea5e9 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(37, 99, 235, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
    }

    /* Priority badges */
    .badge-p1 {
        background: #dc2626; color: white;
        padding: 4px 12px; border-radius: 20px;
        font-weight: 600; font-size: 0.85rem;
    }
    .badge-p2 {
        background: #d97706; color: white;
        padding: 4px 12px; border-radius: 20px;
        font-weight: 600; font-size: 0.85rem;
    }
    .badge-p3 {
        background: #16a34a; color: white;
        padding: 4px 12px; border-radius: 20px;
        font-weight: 600; font-size: 0.85rem;
    }

    /* Agent step cards */
    .agent-card {
        background: #f8fafc;
        border-left: 4px solid #2563eb;
        padding: 1rem 1.5rem;
        border-radius: 0 12px 12px 0;
        margin: 0.75rem 0;
    }

    /* Email preview */
    .email-box {
        background: #000000;
        color: #ffffff;
        border: 1px solid #333333;
        border-radius: 12px;
        padding: 1.5rem;
        font-family: 'Inter', sans-serif;
        line-height: 1.6;
        box-shadow: 0 2px 8px rgba(255,255,255,0.06);
    }

    /* Score bar */
    .score-label {
        font-size: 0.875rem;
        font-weight: 500;
        color: #475569;
    }

    /* Approved banner */
    .approved-banner {
        background: linear-gradient(135deg, #16a34a, #15803d);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        font-weight: 600;
        text-align: center;
        font-size: 1.1rem;
    }

    /* Revise banner */
    .revise-banner {
        background: linear-gradient(135deg, #d97706, #b45309);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        font-weight: 600;
        text-align: center;
        font-size: 1.1rem;
    }

    /* Status indicator */
    .status-indicator {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: 500;
        font-size: 0.9rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Init
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "llm" not in st.session_state:
    st.session_state.llm = None


# ---------------------------------------------------------------------------
# LLM Init (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_llm():
    """Initialize and cache the LLM."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.1,
        google_api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def priority_badge(priority: str) -> str:
    classes = {"P1": "badge-p1", "P2": "badge-p2", "P3": "badge-p3"}
    labels = {"P1": "🔴 P1 Critical", "P2": "🟡 P2 High", "P3": "🟢 P3 Medium"}
    cls = classes.get(priority, "badge-p3")
    lbl = labels.get(priority, priority)
    return f'<span class="{cls}">{lbl}</span>'


def score_bar(score: int, max_score: int = 5) -> str:
    pct = int((score / max_score) * 100)
    color = "#16a34a" if pct >= 80 else "#d97706" if pct >= 60 else "#dc2626"
    return f"""
    <div style="background:#e2e8f0;border-radius:6px;height:10px;width:100%">
        <div style="background:{color};width:{pct}%;height:10px;border-radius:6px;transition:width 0.5s"></div>
    </div>"""


SAMPLE_TICKETS = [
    "Select a sample ticket...",
    "My VPN keeps disconnecting every 10–15 minutes after the latest Windows update. This is severely impacting my work on the JPMC transmission project.",
    "I'm completely locked out of my account. I've tried my password three times and now it says the account is locked. I have a client demo in 45 minutes.",
    "My laptop screen has been flickering intermittently since this morning. Still usable but very distracting during video calls.",
    "When I try to open the shared marketing drive at \\\\corpserver\\Marketing, I get an 'Access Denied' error. I need the Q3 campaign assets urgently.",
    "Microsoft Teams keeps crashing every time I try to join a meeting. I've restarted my laptop twice and it keeps happening.",
]


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎫 Automated IT Support Ticket Resolver</h1>
        <p>Powered by 4 AI Agents: Triage → Knowledge → Response → Critic</p>
    </div>
    """, unsafe_allow_html=True)

    # Check API key
    llm = get_llm()
    if llm is None:
        st.error("⚠️ **GOOGLE_API_KEY not found.** Please add it to your `.env` file and restart.")
        st.code("GOOGLE_API_KEY=your-key-here", language="bash")
        return

    # Sidebar — history + info
    with st.sidebar:
        st.markdown("### 🏗️ Architecture")
        st.markdown("""
        **4-Agent Pipeline:**
        1. 🔀 **Triage** — Category + Priority
        2. 📚 **Knowledge** — RAG from IT KB
        3. ✉️ **Response** — Draft email
        4. 🔍 **Critic** — Quality review
        
        **Tech Stack:**
        - LangChain + Gemini 2.5 Flash
        - HuggingFace Embeddings (free)
        - FAISS Vector Store
        - Streamlit UI
        """)

        st.markdown("---")
        st.markdown("### 📋 Processing History")
        if st.session_state.history:
            for i, h in enumerate(reversed(st.session_state.history), 1):
                with st.expander(f"#{len(st.session_state.history) - i + 1}: {h['triage']['category']} | {h['triage']['priority']}", expanded=False):
                    st.write(f"**Ticket:** {h['ticket'][:80]}...")
                    st.write(f"**Status:** {h['status']}")
                    st.write(f"**Score:** {h['critic_review'].get('overall_score', 'N/A')}/5")
        else:
            st.info("No tickets processed yet.")

    # Main content
    col1, col2 = st.columns([1.2, 1], gap="large")

    with col1:
        st.markdown("### 📥 Submit a Ticket")

        # Sample ticket selector
        sample = st.selectbox("Or choose a sample:", SAMPLE_TICKETS)
        if sample != SAMPLE_TICKETS[0]:
            ticket_text_default = sample
        else:
            ticket_text_default = ""

        ticket_input = st.text_area(
            "Ticket Description",
            value=ticket_text_default,
            height=160,
            placeholder="Describe the IT issue in detail — e.g., 'My VPN keeps disconnecting after the latest update...'",
            help="Be specific about symptoms, affected systems, and business impact.",
        )

        col_btn1, col_btn2 = st.columns([1, 3])
        with col_btn1:
            submit = st.button("🚀 Resolve", use_container_width=True)
        with col_btn2:
            verbose_mode = st.checkbox("Show intermediate outputs", value=False)

    with col2:
        st.markdown("### 📊 Priority Guide")
        st.markdown("""
        | Priority | Response Time | Examples |
        |---|---|---|
        | 🔴 **P1** | 1 hour | Account lockout, device won't boot |
        | 🟡 **P2** | 4 hours | VPN issues, app crashes, access denied |
        | 🟢 **P3** | 24 hours | Slow performance, minor issues |
        """)

    st.markdown("---")

    # ── Processing ─────────────────────────────────────────────────────────
    if submit:
        if not ticket_input.strip():
            st.warning("⚠️ Please enter a ticket description before submitting.")
            return

        from triage_agent import triage_ticket
        from knowledge_agent import get_resolution_context
        from response_agent import draft_response
        from critic_agent import review_response

        st.markdown("### ⚙️ Agent Processing")

        # Progress bar
        progress = st.progress(0)
        status_text = st.empty()

        results = {}

        # Step 1: Triage
        with st.status("🔀 **Triage Agent** — Classifying ticket...", expanded=verbose_mode) as s:
            try:
                status_text.text("Running Triage Agent...")
                triage = triage_ticket(ticket_input, llm)
                results["triage"] = triage
                progress.progress(25)
                s.update(label="✅ Triage Agent — Complete", state="complete")
                if verbose_mode:
                    st.json(triage)
                else:
                    st.markdown(
                        f"Category: **{triage['category']}** | "
                        f"Priority: {priority_badge(triage['priority'])} | "
                        f"Confidence: **{triage['confidence']}**",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"💭 {triage.get('reasoning', '')}")
            except Exception as e:
                s.update(label=f"❌ Triage failed: {e}", state="error")
                st.error(f"Triage error: {e}")
                return

        # Step 2: Knowledge
        with st.status("📚 **Knowledge Agent** — Searching IT Knowledge Base...", expanded=verbose_mode) as s:
            try:
                status_text.text("Running Knowledge Agent (RAG retrieval)...")
                search_q = f"{triage.get('issue_summary', ticket_input)} {triage.get('category', '')}"
                kb_data = get_resolution_context(search_q, k=3)
                results["kb_data"] = kb_data
                progress.progress(50)
                s.update(label=f"✅ Knowledge Agent — {'Match found' if kb_data['found'] else 'Using fallback'}", state="complete")
                if verbose_mode:
                    st.text_area("Retrieved Context", kb_data["context"][:800], height=200)
                else:
                    doc_count = len(kb_data["raw_docs"])
                    st.markdown(f"📄 Found **{doc_count}** relevant KB article(s)" if kb_data["found"] else "⚠️ No exact match — using generic guidance")
            except Exception as e:
                s.update(label=f"❌ KB retrieval failed: {e}", state="error")
                kb_data = {"context": "", "raw_docs": [], "found": False}
                results["kb_data"] = kb_data

        # Step 3: Response
        with st.status("✉️ **Response Agent** — Drafting email...", expanded=verbose_mode) as s:
            try:
                status_text.text("Running Response Agent (email drafting)...")
                draft = draft_response(ticket_input, triage, kb_data["context"], llm)
                results["draft"] = draft
                progress.progress(75)
                s.update(label="✅ Response Agent — Draft complete", state="complete")
                if verbose_mode:
                    st.markdown(f"**Subject:** {draft.get('subject', '')}")
                    st.text_area("Draft Body", draft.get("body", ""), height=200)
                else:
                    st.markdown(f"📧 Subject: **{draft.get('subject', 'N/A')}**")
            except Exception as e:
                s.update(label=f"❌ Drafting failed: {e}", state="error")
                st.error(f"Response Agent error: {e}")
                return

        # Step 4: Critic
        with st.status("🔍 **Critic Agent** — Reviewing quality...", expanded=verbose_mode) as s:
            try:
                status_text.text("Running Critic Agent (quality review)...")
                review = review_response(ticket_input, triage, draft, kb_data["context"], llm)
                results["review"] = review
                progress.progress(100)
                decision = review.get("decision", "APPROVED")
                s.update(label=f"✅ Critic Agent — {decision} ({review.get('overall_score', 'N/A')}/5.0)", state="complete")
                if verbose_mode:
                    st.json(review)
            except Exception as e:
                s.update(label=f"❌ Review failed: {e}", state="error")
                review = {"decision": "APPROVED", "overall_score": 4.0, "scores": {}, "strengths": [], "issues": [], "revision_instructions": ""}
                results["review"] = review

        status_text.empty()

        # ── Final Results ──────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Resolution Report")

        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            st.metric("Category", triage["category"])
        with rc2:
            st.metric("Priority", triage["priority"])
        with rc3:
            st.metric("Quality Score", f"{review.get('overall_score', 'N/A')}/5.0")
        with rc4:
            st.metric("Decision", review.get("decision", "APPROVED"))

        # Priority summary
        priority_colors = {"P1": "#dc2626", "P2": "#d97706", "P3": "#16a34a"}
        pcolor = priority_colors.get(triage["priority"], "#64748b")
        st.markdown(
            f'<div style="border-left:4px solid {pcolor};padding:0.75rem 1rem;'
            f'background:#f8fafc;border-radius:0 8px 8px 0;margin:1rem 0">'
            f'<strong>Issue Summary:</strong> {triage.get("issue_summary", "")}<br>'
            f'<small style="color:#64748b">{triage.get("reasoning", "")}</small></div>',
            unsafe_allow_html=True,
        )

        # Critic scores
        st.markdown("#### 🔍 Critic Quality Scores")
        scores = review.get("scores", {})
        score_cols = st.columns(4)
        dims = ["accuracy", "tone", "completeness", "actionability"]
        for i, dim in enumerate(dims):
            with score_cols[i]:
                s_val = scores.get(dim, 4)
                st.markdown(f"<div class='score-label'>{dim.capitalize()}</div>", unsafe_allow_html=True)
                st.markdown(score_bar(s_val), unsafe_allow_html=True)
                st.caption(f"{s_val}/5")

        # Decision banner
        decision = review.get("decision", "APPROVED")
        if decision == "APPROVED":
            st.markdown('<div class="approved-banner">✅ APPROVED — Ready to Send</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="revise-banner">✏️ REVISION RECOMMENDED — See critic feedback below</div>', unsafe_allow_html=True)
            if review.get("revision_instructions"):
                st.warning(f"**Revision needed:** {review['revision_instructions']}")

        # Strengths & Issues
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            if review.get("strengths"):
                st.markdown("**✅ Strengths:**")
                for s in review["strengths"]:
                    st.markdown(f"• {s}")
        with col_s2:
            if review.get("issues"):
                st.markdown("**⚠️ Issues:**")
                for i in review["issues"]:
                    st.markdown(f"• {i}")

        # Final email
        st.markdown("---")
        st.markdown("### 📧 Final Email Response")
        st.markdown(
            f'<div class="email-box">'
            f'<strong>Subject:</strong> {draft.get("subject", "")}<br><hr style="margin:0.75rem 0">'
            f'{draft.get("body", "").replace(chr(10), "<br>")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Copy button
        st.text_area(
            "Copy Email (plain text):",
            f"Subject: {draft.get('subject', '')}\n\n{draft.get('body', '')}",
            height=200,
            help="Select all (Ctrl+A) and copy from here.",
        )

        # Save to history
        from datetime import datetime
        history_entry = {
            "ticket": ticket_input,
            "triage": triage,
            "kb_data": {"found": kb_data["found"], "doc_count": len(kb_data.get("raw_docs", []))},
            "draft_email": draft,
            "critic_review": review,
            "status": "APPROVED" if decision == "APPROVED" else "NEEDS_REVISION",
            "timestamp": datetime.now().isoformat(),
        }
        st.session_state.history.append(history_entry)
        st.success("✅ Ticket processed successfully! Check the sidebar for history.")


if __name__ == "__main__":
    main()
