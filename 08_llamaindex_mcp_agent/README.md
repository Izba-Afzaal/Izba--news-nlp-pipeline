# Stage 08 — LlamaIndex Multi-Tool + MCP AI Agent (Student DB, Web Search, Firecrawl & Google Drive/Docs)

- **Goal:** Extend the pipeline with an autonomous **LlamaIndex `ReActAgent`** (`gemini-3.5-flash-lite`) capable of reasoning across local SQLite data, live web search, **Firecrawl MCP**, **Google Drive & Google Docs MCP**, and the **Stage 09 LangGraph Essay Generator**.
- **Connected Tools (`10` Total):**
  1. **Local SQLite Student DB (`setup_db.py`, `100` reproducible rows):** `lookup_student`, `query_department_stats`
  2. **Resilient Live Web Search:** `web_search` (`DDGS` text/news + Google News RSS fallback)
  3. **LangGraph Essay Integration (`09_langgraph_essay_workflow`):** `generate_structured_essay`
  4. **Google Drive & Docs MCP (`mcp_servers/gdrive_mcp.py`, FastMCP `stdio`):** `create_google_doc`, `save_text_file_to_drive`, `list_drive_files`, `read_google_doc`
  5. **Firecrawl MCP (`mcp_servers/firecrawl_mcp.py`, FastMCP `stdio`):** `firecrawl_scrape_url`, `firecrawl_search_web`
- **Streamlit UI (`app.py`):**
  - Multi-theme switcher (`🧊 Atlas Frosted Glass` default + `⚡ Cyberpunk Neon Dark`, `🌲 Deep Forest & Sage`, `🍷 Velvet Burgundy & Gold`, `🌅 Sunset Slate & Coral`, `☀️ Editorial Paper Light`).
  - Live tool-call badges + expandable `View Tool Call Arguments` trace (`ToolCallResult`).
  - Live DB Snapshot tab with department/status filters, search, and bar chart.
- **Run Commands:**
```bash
pip install -r requirements.txt
copy .env.example .env    # Add GEMINI_API_KEY & optional FIRECRAWL_API_KEY
# Place your Google OAuth Desktop credentials.json in this folder for Google Drive/Docs MCP
python setup_db.py
python -m streamlit run app.py --server.port 8501
```
