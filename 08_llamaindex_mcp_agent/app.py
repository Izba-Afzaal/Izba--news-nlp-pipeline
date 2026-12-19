"""Official Streamlit Web UI for the LlamaIndex Multi-Tool + MCP AI Agent (Obsidian & Warm Amber Theme)."""

import asyncio
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from llama_index.core.agent.workflow import ToolCallResult
from llama_index.core.workflow import Context

from agent import BASE_DIR, build_agent
from setup_db import DB_PATH, create_student_db

TOKEN_PATH = BASE_DIR / "token.json"
CREDS_PATH = BASE_DIR / "credentials.json"
GDRIVE_MCP_SCRIPT = BASE_DIR / "mcp_servers" / "gdrive_mcp.py"

st.set_page_config(
    page_title="Campus, Web & MCP Intelligence Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- Multi-Theme Selector (Atlas Frosted Glass + 5 Custom Themes) --------------------
THEMES = {
    "🧊 Atlas Frosted Glass": {
        "bg": "radial-gradient(circle at 75% 20%, #FFFFFF 0%, #D9E4F0 42%, #B8C7D9 100%)",
        "sidebar": "rgba(255, 255, 255, 0.52)",
        "card": "rgba(255, 255, 255, 0.48)",
        "hero_bg": "linear-gradient(135deg, rgba(255,255,255,0.72) 0%, rgba(226,236,247,0.52) 100%)",
        "border": "rgba(255, 255, 255, 0.72)",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#0284C7",
        "secondary": "#38BDF8",
        "tag_bg": "rgba(255, 255, 255, 0.58)",
        "tag_border": "rgba(255, 255, 255, 0.85)",
        "tag_text": "#0F172A",
        "btn_bg": "rgba(255, 255, 255, 0.55)",
        "btn_text": "#0F172A",
        "btn_hover_text": "#FFFFFF",
        "input_bg": "rgba(255, 255, 255, 0.72)",
        "glow": "0 12px 36px rgba(15, 23, 42, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.8)",
        "blur": "blur(18px)",
    },
    "⚡ Cyberpunk Neon Dark": {
        "bg": "#0A0E17",
        "sidebar": "#111827",
        "card": "#111827",
        "hero_bg": "linear-gradient(135deg, #0A0E17 0%, #111827 55%, #1E1B4B 100%)",
        "border": "#1F2937",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "accent": "#00F5D4",
        "secondary": "#9B5DE5",
        "tag_bg": "rgba(155, 93, 229, 0.14)",
        "tag_border": "#9B5DE5",
        "tag_text": "#E9D5FF",
        "btn_bg": "#111827",
        "btn_text": "#F8FAFC",
        "btn_hover_text": "#0A0E17",
        "input_bg": "#0F172A",
        "glow": "0 0 24px rgba(0, 245, 212, 0.12), 0 8px 24px rgba(0, 0, 0, 0.45)",
        "blur": "none",
    },
    "🌲 Deep Forest & Sage": {
        "bg": "#0D1311",
        "sidebar": "#141E1B",
        "card": "#141E1B",
        "hero_bg": "linear-gradient(135deg, #0D1311 0%, #141E1B 60%, #1B2E27 100%)",
        "border": "#22332D",
        "text": "#ECFDF5",
        "muted": "#9CA3AF",
        "accent": "#4ADE80",
        "secondary": "#FBBF24",
        "tag_bg": "rgba(251, 191, 36, 0.14)",
        "tag_border": "#FBBF24",
        "tag_text": "#FEF3C7",
        "btn_bg": "#141E1B",
        "btn_text": "#ECFDF5",
        "btn_hover_text": "#0D1311",
        "input_bg": "#101916",
        "glow": "0 0 20px rgba(74, 222, 128, 0.10), 0 8px 22px rgba(0, 0, 0, 0.4)",
    },
    "🍷 Velvet Burgundy & Gold": {
        "bg": "#120E10",
        "sidebar": "#1C1518",
        "card": "#1C1518",
        "hero_bg": "linear-gradient(135deg, #120E10 0%, #1C1518 55%, #3B121E 100%)",
        "border": "#33242A",
        "text": "#FAF5F5",
        "muted": "#B8A9AE",
        "accent": "#F43F5E",
        "secondary": "#F59E0B",
        "tag_bg": "rgba(245, 158, 11, 0.14)",
        "tag_border": "#F59E0B",
        "tag_text": "#FDE68A",
        "btn_bg": "#1C1518",
        "btn_text": "#FAF5F5",
        "btn_hover_text": "#FAF5F5",
        "input_bg": "#171114",
        "glow": "0 0 20px rgba(244, 63, 94, 0.12), 0 8px 22px rgba(0, 0, 0, 0.45)",
    },
    "🌅 Sunset Slate & Coral": {
        "bg": "#0F111A",
        "sidebar": "#1A1C2A",
        "card": "#1A1C2A",
        "hero_bg": "linear-gradient(135deg, #0F111A 0%, #1A1C2A 55%, #2B1D2C 100%)",
        "border": "#2A2D42",
        "text": "#EAECEF",
        "muted": "#9CA3B8",
        "accent": "#FF6B6B",
        "secondary": "#4ECDC4",
        "tag_bg": "rgba(78, 205, 196, 0.14)",
        "tag_border": "#4ECDC4",
        "tag_text": "#CCFBF1",
        "btn_bg": "#1A1C2A",
        "btn_text": "#EAECEF",
        "btn_hover_text": "#0F111A",
        "input_bg": "#141622",
        "glow": "0 0 20px rgba(255, 107, 107, 0.12), 0 8px 22px rgba(0, 0, 0, 0.45)",
    },
    "☀️ Editorial Paper Light": {
        "bg": "#FBF9F6",
        "sidebar": "#F3EFEA",
        "card": "#FFFFFF",
        "hero_bg": "#FFFFFF",
        "border": "#E7E2DA",
        "text": "#1C1917",
        "muted": "#57534E",
        "accent": "#C2410C",
        "secondary": "#C2410C",
        "tag_bg": "#FFF7ED",
        "tag_border": "#FDBA74",
        "tag_text": "#9A3412",
        "btn_bg": "#FFFFFF",
        "btn_text": "#1C1917",
        "btn_hover_text": "#FFFFFF",
        "input_bg": "#FFFFFF",
        "glow": "0 4px 16px rgba(0, 0, 0, 0.06)",
    },
}

_, theme_col = st.columns([8, 3])
with theme_col:
    selected_theme = st.selectbox("🎨 Interface Theme", list(THEMES.keys()), index=0)

t = THEMES[selected_theme]

# -------------------- Apply Theme CSS --------------------
blur_css = t.get("blur", "none")
st.markdown(
    f"""
    <style>
      .stApp {{
        background: {t["bg"]};
        color: {t["text"]};
      }}
      .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp p {{
        color: {t["text"]};
      }}
      section[data-testid="stSidebar"] {{
        background: {t["sidebar"]};
        backdrop-filter: {blur_css};
        -webkit-backdrop-filter: {blur_css};
        border-right: 1px solid {t["border"]};
      }}
      section[data-testid="stSidebar"] * {{
        color: {t["text"]} !important;
      }}
      .stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {{
        background-color: {t["input_bg"]} !important;
        color: {t["text"]} !important;
        border-color: {t["border"]} !important;
        backdrop-filter: {blur_css};
      }}
      .hero-card {{
        background: {t["hero_bg"]};
        backdrop-filter: {blur_css};
        -webkit-backdrop-filter: {blur_css};
        color: {t["text"]};
        padding: 1.5rem 1.9rem;
        border-radius: 20px;
        border: 1px solid {t["border"]};
        box-shadow: {t["glow"]};
        margin-bottom: 1.25rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
      }}
      .hero-kicker {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.22em;
        text-transform: uppercase;
        color: {t["muted"]};
        margin-bottom: 0.35rem;
      }}
      .hero-card h1 {{
        margin: 0 0 0.35rem 0;
        font-size: 1.95rem;
        font-weight: 600;
        color: {t["text"]};
        letter-spacing: -0.03em;
      }}
      .hero-card h1 span {{
        font-weight: 300;
        opacity: 0.82;
      }}
      .hero-card p {{
        margin: 0 0 0.9rem 0;
        font-size: 0.94rem;
        color: {t["muted"]};
      }}
      .hero-orb {{
        width: 112px;
        height: 112px;
        flex-shrink: 0;
        border-radius: 28px;
        background: radial-gradient(circle at 35% 30%, #FFFFFF 0%, #CBD5E1 48%, #64748B 100%);
        border: 1px solid rgba(255, 255, 255, 0.85);
        box-shadow: 0 14px 32px rgba(15, 23, 42, 0.18), inset 0 2px 8px rgba(255,255,255,0.9);
        display: flex;
        align-items: center;
        justify-content: center;
      }}
      .hero-visor {{
        width: 68px;
        height: 52px;
        border-radius: 18px;
        background: linear-gradient(145deg, #090D16 0%, #1E293B 100%);
        border: 2px solid {t["secondary"]};
        box-shadow: 0 0 16px {t["secondary"]};
        display: flex;
        align-items: center;
        justify-content: center;
      }}
      .hero-eye {{
        width: 5px;
        height: 22px;
        border-radius: 999px;
        background: #E0F2FE;
        box-shadow: 0 0 12px {t["secondary"]}, 0 0 22px {t["accent"]};
      }}
      .pill-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
      }}
      .pill {{
        background: {t["tag_bg"]};
        backdrop-filter: {blur_css};
        border: 1px solid {t["tag_border"]};
        color: {t["tag_text"]};
        padding: 0.24rem 0.78rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
      }}
      .kpi-card {{
        background: {t["card"]};
        backdrop-filter: {blur_css};
        -webkit-backdrop-filter: {blur_css};
        border: 1px solid {t["border"]};
        border-radius: 16px;
        padding: 0.95rem 1.2rem;
        box-shadow: {t["glow"]};
      }}
      .kpi-label {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {t["muted"]};
        font-weight: 600;
      }}
      .kpi-val {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {t["accent"]};
        margin-top: 0.15rem;
      }}
      .tool-badge {{
        display: inline-block;
        background: {t["tag_bg"]};
        backdrop-filter: {blur_css};
        color: {t["tag_text"]};
        border: 1px solid {t["secondary"]};
        padding: 0.2rem 0.68rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-top: 0.25rem;
      }}
      div.stButton > button {{
        background: {t["btn_bg"]};
        backdrop-filter: {blur_css};
        color: {t["btn_text"]};
        border: 1px solid {t["border"]};
        border-radius: 14px;
        font-weight: 600;
        box-shadow: {t["glow"]};
        transition: all 0.18s ease;
      }}
      div.stButton > button:hover {{
        background: {t["accent"]};
        color: {t["btn_hover_text"]};
        border-color: {t["accent"]};
        transform: translateY(-1px);
      }}
      button[data-baseweb="tab"] {{
        color: {t["muted"]} !important;
        font-weight: 600 !important;
      }}
      button[data-baseweb="tab"][aria-selected="true"] {{
        color: {t["accent"]} !important;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_students_df() -> pd.DataFrame:
    if not Path(DB_PATH).exists():
        create_student_db(100)
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM students ORDER BY student_id ASC", conn)
    conn.close()
    return df


@st.cache_resource(show_spinner="Connecting MCP Servers (Google Drive/Docs + Firecrawl)...")
def get_cached_agent():
    return asyncio.run(build_agent())


async def run_agent_with_trace(react_agent, prompt: str, ctx: Context, retries: int = 3):
    """Run LlamaIndex ReActAgent with retry on 503/429 and capture called tool names."""
    for attempt in range(1, retries + 1):
        tool_traces = []
        try:
            handler = react_agent.run(prompt, ctx=ctx)
            async for event in handler.stream_events():
                if isinstance(event, ToolCallResult):
                    tool_traces.append(
                        {
                            "tool": event.tool_name,
                            "args": event.tool_kwargs,
                        }
                    )
            result = await handler
            text = str(result).strip()
            if len(text) < 10 and attempt < retries:
                await asyncio.sleep(1)
                continue
            return text, tool_traces
        except Exception as exc:
            msg = str(exc)
            if ("503" in msg or "UNAVAILABLE" in msg or "429" in msg) and attempt < retries:
                await asyncio.sleep(2 * attempt)
                continue
            raise


react_agent, loaded_tool_names = get_cached_agent()

# -------------------- Session State --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_ctx" not in st.session_state:
    st.session_state.agent_ctx = Context(react_agent)
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

df_students = load_students_df()

# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("### ⚡ Agent Architecture")
    st.markdown(
        """
        - **Orchestrator:** LlamaIndex `ReActAgent`
        - **LLM:** `gemini-3.5-flash-lite`
        - **Protocol:** `MCP (FastMCP stdio)`
        """
    )
    st.divider()
    st.markdown("### 🔌 MCP Connections")
    if TOKEN_PATH.exists():
        st.success("Google Drive & Docs: Authorized ✅")
    elif CREDS_PATH.exists():
        st.warning("Google Drive & Docs: Needs 1-Time Login")
        if st.button("🔐 Authorize Google Drive Now", use_container_width=True):
            subprocess.Popen([sys.executable, str(GDRIVE_MCP_SCRIPT), "--auth"])
            st.info("Browser window opening for Google OAuth... Complete login, then refresh!")
    else:
        st.error("Missing credentials.json")

    fc_key = (os.getenv("FIRECRAWL_API_KEY") or "").strip()
    if fc_key and fc_key != "your_firecrawl_api_key_here":
        st.success("Firecrawl MCP: API Key Active ✅")
    else:
        st.info("Firecrawl MCP: Fallback Mode (add FIRECRAWL_API_KEY in .env for full Markdown)")

    st.divider()
    st.markdown(f"### 🛠️ Loaded Tools ({len(loaded_tool_names)})")
    for tname in loaded_tool_names:
        st.markdown(f"- `{tname}`")

    st.divider()
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_ctx = Context(react_agent)
        st.rerun()

# -------------------- Hero Banner --------------------
st.markdown(
    """
    <div class="hero-card">
      <div>
        <div class="hero-kicker">AGENT · PLAN · SCRAPE · EXECUTE</div>
        <h1>Atlas <span>Campus &amp; MCP Intelligence</span></h1>
        <p>Multi-Tool LlamaIndex ReActAgent · 100-Student SQLite DB · Live Web Search · Google Drive/Docs MCP · Firecrawl MCP</p>
        <div class="pill-row">
          <span class="pill">LlamaIndex ReActAgent</span>
          <span class="pill">LangGraph Essay Tool</span>
          <span class="pill">Google Drive &amp; Docs MCP</span>
          <span class="pill">Firecrawl MCP</span>
          <span class="pill">100-Student SQLite DB</span>
        </div>
      </div>
      <div class="hero-orb">
        <div class="hero-visor">
          <div class="hero-eye"></div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------- Live DB Snapshot KPIs --------------------
total_students = len(df_students)
active_students = int((df_students["status"] == "Active").sum())
dept_count = int(df_students["department"].nunique())
avg_gpa = round(float(df_students["gpa"].mean()), 2)

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Total Students</div><div class="kpi-val">{total_students}</div></div>',
    unsafe_allow_html=True,
)
k2.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Active Status</div><div class="kpi-val">{active_students}</div></div>',
    unsafe_allow_html=True,
)
k3.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Departments</div><div class="kpi-val">{dept_count}</div></div>',
    unsafe_allow_html=True,
)
k4.markdown(
    f'<div class="kpi-card"><div class="kpi-label">Average GPA</div><div class="kpi-val">{avg_gpa}</div></div>',
    unsafe_allow_html=True,
)

st.write("")

# -------------------- Main Tabs --------------------
tab_chat, tab_db = st.tabs(["💬 AI Agent Chat", "🗄️ Live DB Snapshot (100 Students)"])

with tab_chat:
    st.markdown("**Quick Demo Prompts (1-Click Test):**")
    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("🎓 Lookup Student #12", use_container_width=True):
        st.session_state.pending_prompt = "What is the name, department, GPA, and status of student ID 12?"
    if b2.button("📝 Save AI Report to G-Doc", use_container_width=True):
        st.session_state.pending_prompt = (
            "Check how many Active students are in Artificial Intelligence and create a Google Doc "
            "titled 'AI Department Active Students Report' with a clean summary."
        )
    if b3.button("🔥 Firecrawl Scrape URL", use_container_width=True):
        st.session_state.pending_prompt = (
            "Use firecrawl_scrape_url on https://docs.llamaindex.ai/en/stable/ and summarize what LlamaIndex is in 3 bullets."
        )
    if b4.button("🔗 Scrape + Save to Drive", use_container_width=True):
        st.session_state.pending_prompt = (
            "Check student ID 5's department, search latest 2026 trends in that field, and save a short briefing as a Google Doc."
        )
    if b5.button("✍️ LangGraph Essay + G-Doc", use_container_width=True):
        st.session_state.pending_prompt = (
            "Use generate_structured_essay to write an essay titled 'Future of AI Agents in Education' "
            "covering personalized tutoring, automated grading, and ethics, then save it as a Google Doc."
        )

    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tools"):
                badges = "".join(f'<span class="tool-badge">⚙ {t["tool"]}</span>' for t in msg["tools"])
                st.markdown(badges, unsafe_allow_html=True)
                with st.expander("View Tool Call Arguments"):
                    st.json(msg["tools"])

    user_input = st.chat_input("Ask about students, live web info, Firecrawl URLs, or Google Drive Docs...")
    active_query = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if active_query:
        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            with st.spinner("Agent thinking & calling MCP / DB tools..."):
                try:
                    answer, traces = asyncio.run(
                        run_agent_with_trace(react_agent, active_query, st.session_state.agent_ctx)
                    )
                    st.markdown(answer)
                    if traces:
                        badges = "".join(
                            f'<span class="tool-badge">⚙ {t["tool"]}</span>' for t in traces
                        )
                        st.markdown(badges, unsafe_allow_html=True)
                        with st.expander("View Tool Call Arguments"):
                            st.json(traces)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "tools": traces}
                    )
                except Exception as exc:
                    st.error(f"Error: {exc}")

with tab_db:
    st.subheader("Live Snapshot of Temporary SQLite Database (`students.db`)")
    f1, f2, f3 = st.columns([2, 2, 3])
    dept_filter = f1.selectbox(
        "Filter by Department",
        ["All"] + sorted(df_students["department"].unique().tolist()),
    )
    status_filter = f2.selectbox(
        "Filter by Status",
        ["All"] + sorted(df_students["status"].unique().tolist()),
    )
    search_text = f3.text_input("Search by Student Name or ID", placeholder="e.g. Ayesha or 12")

    filtered = df_students.copy()
    if dept_filter != "All":
        filtered = filtered[filtered["department"] == dept_filter]
    if status_filter != "All":
        filtered = filtered[filtered["status"] == status_filter]
    if search_text.strip():
        q = search_text.strip().lower()
        filtered = filtered[
            filtered["name"].str.lower().str.contains(q)
            | filtered["student_id"].astype(str).str.contains(q)
        ]

    st.caption(f"Showing **{len(filtered)}** of **{len(df_students)}** student records")
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=380)

    st.markdown("#### Department Breakdown")
    dept_counts = df_students["department"].value_counts()
    st.bar_chart(dept_counts, color=t["secondary"])
