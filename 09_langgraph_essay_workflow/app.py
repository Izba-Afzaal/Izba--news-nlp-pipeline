"""Editorial Light Streamlit UI for the LangGraph Essay Generator (Introduction + 3 Headings)."""

import streamlit as st

from essay_graph import EssayState, essay_app

st.set_page_config(
    page_title="Essay Studio — LangGraph Workflow",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -------------------- Theme Toggle (Top Right) --------------------
_, toggle_col = st.columns([9, 2])
with toggle_col:
    dark_mode = st.toggle("🌙 Dark Theme", value=False)

if dark_mode:
    t = {
        "bg": "#141210",
        "card": "#1E1B18",
        "border": "#332E2A",
        "text": "#F5F2EC",
        "muted": "#B8B0A6",
        "accent": "#EA580C",
        "accent_hover": "#C2410C",
        "tag_bg": "#2E1A10",
        "tag_border": "#9A3412",
        "tag_text": "#FDBA74",
        "pill_bg": "#26221E",
        "pill_text": "#A8A29E",
        "input_bg": "#26221E",
    }
else:
    t = {
        "bg": "#FBF9F6",
        "card": "#FFFFFF",
        "border": "#E7E2DA",
        "text": "#1C1917",
        "muted": "#57534E",
        "accent": "#C2410C",
        "accent_hover": "#9A3412",
        "tag_bg": "#FFF7ED",
        "tag_border": "#FDBA74",
        "tag_text": "#9A3412",
        "pill_bg": "#F5F2EC",
        "pill_text": "#78716C",
        "input_bg": "#FFFFFF",
    }

# -------------------- Clean Editorial Theme (Light Paper or Dark Charcoal) --------------------
st.markdown(
    f"""
    <style>
      .stApp {{
        background-color: {t["bg"]};
        color: {t["text"]};
      }}
      .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp p {{
        color: {t["text"]};
      }}
      .stTextInput input, .stTextArea textarea {{
        background-color: {t["input_bg"]} !important;
        color: {t["text"]} !important;
        border: 1px solid {t["border"]} !important;
      }}
      .top-header {{
        background: {t["card"]};
        border: 1px solid {t["border"]};
        border-top: 4px solid {t["accent"]};
        border-radius: 14px;
        padding: 1.35rem 1.75rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        margin-bottom: 1.25rem;
      }}
      .top-header h1 {{
        margin: 0;
        font-size: 1.75rem;
        font-weight: 750;
        color: {t["text"]};
        letter-spacing: -0.02em;
      }}
      .top-header p {{
        margin: 0.35rem 0 0.75rem 0;
        color: {t["muted"]};
        font-size: 0.95rem;
      }}
      .tag {{
        display: inline-block;
        background: {t["tag_bg"]};
        color: {t["tag_text"]};
        border: 1px solid {t["tag_border"]};
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.4rem;
      }}
      .panel-card {{
        background: {t["card"]};
        border: 1px solid {t["border"]};
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.06);
      }}
      .step-row {{
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 0.5rem;
        margin-bottom: 1rem;
      }}
      .step-pill {{
        background: {t["pill_bg"]};
        border: 1px solid {t["border"]};
        color: {t["pill_text"]};
        border-radius: 10px;
        padding: 0.45rem 0.5rem;
        text-align: center;
        font-size: 0.75rem;
        font-weight: 600;
      }}
      .step-pill.done {{
        background: {t["tag_bg"]};
        border-color: {t["accent"]};
        color: {t["tag_text"]};
      }}
      .essay-paper {{
        background: {t["card"]};
        border: 1px solid {t["border"]};
        border-radius: 14px;
        padding: 1.75rem 2rem;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.08);
        line-height: 1.7;
        color: {t["text"]};
      }}
      .stat-chip {{
        display: inline-block;
        background: {t["pill_bg"]};
        color: {t["text"]};
        border: 1px solid {t["border"]};
        padding: 0.22rem 0.7rem;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.45rem;
        margin-bottom: 0.75rem;
      }}
      div.stButton > button, div.stDownloadButton > button {{
        background-color: {t["accent"]};
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1rem;
      }}
      div.stButton > button:hover, div.stDownloadButton > button:hover {{
        background-color: {t["accent_hover"]};
        color: #FFFFFF;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- Header --------------------
st.markdown(
    """
    <div class="top-header">
      <h1>📝 LangGraph Essay Studio</h1>
      <p>Enter a Title and Description — a 6-node LangGraph workflow plans 3 headings and writes a complete structured essay.</p>
      <span class="tag">LangGraph StateGraph</span>
      <span class="tag">Introduction + 3 Headings</span>
      <span class="tag">Gemini 3.5 Flash Lite</span>
    </div>
    """,
    unsafe_allow_html=True,
)

NODE_ORDER = [
    ("plan_outline", "1. Outline"),
    ("write_introduction", "2. Intro"),
    ("write_section_1", "3. Heading 1"),
    ("write_section_2", "4. Heading 2"),
    ("write_section_3", "5. Heading 3"),
    ("compile_essay", "6. Final"),
]


def render_stepper(done_set: set[str]) -> str:
    items = []
    for key, label in NODE_ORDER:
        cls = "step-pill done" if key in done_set else "step-pill"
        mark = "✓ " if key in done_set else ""
        items.append(f'<div class="{cls}">{mark}{label}</div>')
    return '<div class="step-row">' + "".join(items) + "</div>"


stepper_box = st.empty()
stepper_box.markdown(render_stepper(set()), unsafe_allow_html=True)

# -------------------- Layout: Input Left / Essay Right --------------------
col_left, col_right = st.columns([4, 7], gap="large")

with col_left:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Essay Brief")
    title = st.text_input(
        "Essay Title",
        value="Artificial Intelligence in Modern Healthcare",
        placeholder="e.g. Role of Renewable Energy in 2030",
    )
    description = st.text_area(
        "Description / Key Points",
        value="Discuss how AI assists doctors in medical imaging, personalized treatment plans, and ethical challenges like patient data privacy.",
        height=150,
        placeholder="Write what topics or angle the essay should cover...",
    )
    generate_btn = st.button("Generate Structured Essay", use_container_width=True)
    outline_box = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    essay_box = st.empty()
    essay_box.markdown(
        """
        <div class="essay-paper">
          <h3 style="margin-top:0; color:#57534E;">Your generated essay will appear here</h3>
          <p style="color:#78716C; margin-bottom:0;">
            Click <strong>Generate Structured Essay</strong> to watch the 6 LangGraph nodes execute step by step and produce an Introduction + 3 Headings.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if generate_btn:
    if not title.strip() or not description.strip():
        st.warning("Please enter both Title and Description.")
    else:
        init_state: EssayState = {
            "title": title.strip(),
            "description": description.strip(),
            "headings": [],
            "introduction": "",
            "section_1": "",
            "section_2": "",
            "section_3": "",
            "final_essay": "",
        }
        done_nodes: set[str] = set()
        final_state = dict(init_state)

        with st.spinner("Writing essay through LangGraph nodes..."):
            for step in essay_app.stream(init_state):
                for node_name, update in step.items():
                    final_state.update(update)
                    done_nodes.add(node_name)
                    stepper_box.markdown(render_stepper(done_nodes), unsafe_allow_html=True)
                    if node_name == "plan_outline" and update.get("headings"):
                        h_md = "\n".join(f"{i+1}. **{h}**" for i, h in enumerate(update["headings"]))
                        outline_box.info(f"**Planned 3 Headings:**\n{h_md}")

        essay_md = final_state.get("final_essay", "")
        words = len(essay_md.split())
        read_min = max(1, round(words / 200))

        with essay_box.container():
            st.markdown(
                f'<span class="stat-chip">📄 {words} words</span>'
                f'<span class="stat-chip">⏱️ ~{read_min} min read</span>'
                f'<span class="stat-chip">📑 Intro + 3 Headings</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="essay-paper">\n\n{essay_md}\n\n</div>', unsafe_allow_html=True)
            st.write("")
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Markdown (.md)",
                data=essay_md,
                file_name="generated_essay.md",
                mime="text/markdown",
                use_container_width=True,
            )
            d2.download_button(
                "Download Plain Text (.txt)",
                data=essay_md.replace("# ", "").replace("## ", ""),
                file_name="generated_essay.txt",
                mime="text/plain",
                use_container_width=True,
            )
