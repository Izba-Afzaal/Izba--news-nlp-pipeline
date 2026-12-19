# Stage 09 — LangGraph Stateful Essay Generation Workflow (Introduction + 3 Headings)

- **Goal:** Build a stateful, multi-step **LangGraph `StateGraph`** workflow that accepts an essay **Title** and **Description** and orchestrates **6 dedicated nodes** to produce a structured essay (`Introduction + 3 Headings`).
- **Graph Architecture (`essay_graph.py`):**
  `START -> plan_outline -> write_introduction -> write_section_1 -> write_section_2 -> write_section_3 -> compile_essay -> END`
  - **Shared State (`EssayState` `TypedDict`):** `title`, `description`, `headings`, `introduction`, `section_1`, `section_2`, `section_3`, `final_essay`
  - **LLM:** `gemini-3.5-flash-lite` via `langchain-google-genai` with automatic `503`/`429` retry
- **Streamlit UI (`app.py`):**
  - Editorial Paper Light theme with a top-right `🌙 Dark Theme` toggle.
  - Live 6-step horizontal progress stepper streaming `essay_app.stream(init_state)`.
  - Word count, reading time, and 1-click `.md` / `.txt` essay downloads.
- **Run Commands:**
```bash
pip install -r requirements.txt
copy .env.example .env    # Add GEMINI_API_KEY
python -m streamlit run app.py --server.port 8502
# Or CLI:
python essay_graph.py
```
