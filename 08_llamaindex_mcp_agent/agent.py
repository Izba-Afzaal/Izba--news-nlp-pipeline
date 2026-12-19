"""LlamaIndex Multi-Tool AI Agent: Temporary Student DB + Live Web Search + MCP (Google Drive/Docs & Firecrawl)."""

import asyncio
import os
import sqlite3
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from ddgs import DDGS
from dotenv import load_dotenv
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

from setup_db import DB_PATH, create_student_db

BASE_DIR = Path(__file__).resolve().parent
MCP_DIR = BASE_DIR / "mcp_servers"

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY or API_KEY == "your_gemini_api_key_here":
    raise ValueError(
        "Missing GEMINI_API_KEY! Create a .env file from .env.example and paste your Gemini API key."
    )

if not DB_PATH.exists():
    create_student_db(100)


# -------------------- TOOL 1: Student Lookup --------------------
def lookup_student(identifier: str) -> str:
    """Look up a student in the 100-student database by numeric student_id or partial/full name.

    Args:
        identifier: Student ID (e.g. '12') or student name (e.g. 'Ayesha' or 'Ali Khan').
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    clean_id = identifier.strip()
    if clean_id.isdigit():
        cur.execute(
            "SELECT student_id, name, department, semester, gpa, status FROM students WHERE student_id = ?",
            (int(clean_id),),
        )
    else:
        cur.execute(
            "SELECT student_id, name, department, semester, gpa, status FROM students WHERE LOWER(name) LIKE ?",
            (f"%{clean_id.lower()}%",),
        )

    rows = cur.fetchall()
    conn.close()

    if not rows:
        return f"No student found matching '{identifier}'."

    formatted = [
        f"ID: {r[0]} | Name: {r[1]} | Department: {r[2]} | Semester: {r[3]} | GPA: {r[4]} | Status: {r[5]}"
        for r in rows[:10]
    ]
    extra = f"\n(...showing first 10 of {len(rows)} matches)" if len(rows) > 10 else ""
    return "\n".join(formatted) + extra


# -------------------- TOOL 2: Department & Status Stats --------------------
def query_department_stats(department: str = "", status: str = "") -> str:
    """Count and list students filtered by department and/or status from the temporary student database.

    Args:
        department: Optional department name (e.g. 'Computer Science', 'Artificial Intelligence', 'Data Science').
        status: Optional status filter ('Active', 'Graduated', 'On Probation', 'Suspended').
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    clauses = []
    params = []
    if department.strip():
        clauses.append("LOWER(department) LIKE ?")
        params.append(f"%{department.strip().lower()}%")
    if status.strip():
        clauses.append("LOWER(status) LIKE ?")
        params.append(f"%{status.strip().lower()}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    cur.execute(
        f"SELECT student_id, name, department, semester, gpa, status FROM students {where_sql}",
        params,
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return f"No students matched department='{department}' and status='{status}'."

    sample = "\n".join(
        f"- ID {r[0]}: {r[1]} ({r[2]}, Sem {r[3]}, GPA {r[4]}, {r[5]})"
        for r in rows[:10]
    )
    return f"Total matching students: {len(rows)}\nSample records:\n{sample}"


# -------------------- TOOL 3: Live Web / Google Search --------------------
def _google_news_rss_fallback(query: str, max_results: int = 6) -> list[str]:
    """Fetch latest headlines from Google News RSS as a reliable fallback."""
    q = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        root = ET.fromstring(resp.read())
    lines = []
    for item in root.findall(".//item")[:max_results]:
        title = item.findtext("title") or "No Title"
        pub = item.findtext("pubDate") or ""
        link = item.findtext("link") or ""
        lines.append(f"- {title} ({pub}) (Source: {link})")
    return lines


def web_search(query: str) -> str:
    """Search the web for latest real-time information, weather, news, prices, jobs, or external facts.

    Args:
        query: Clean, well-spelled search query string.
    """
    print(f"  [Tool -> web_search] Searching: '{query}'")
    for method in ("text", "news"):
        try:
            ddgs = DDGS(timeout=10)
            results = list(getattr(ddgs, method)(query, max_results=6))
            if results:
                return "\n".join(
                    f"- {r.get('title', 'No Title')}: {r.get('body', r.get('excerpt', ''))} (Source: {r.get('href', r.get('url', ''))})"
                    for r in results
                )
        except Exception:
            continue

    try:
        rss_lines = _google_news_rss_fallback(query, max_results=6)
        if rss_lines:
            return "\n".join(rss_lines)
    except Exception as exc:
        return f"Web search temporarily unavailable: {exc}"

    return "No web results found."


# -------------------- TOOL 4: LangGraph Structured Essay Generator --------------------
LANGGRAPH_DIR = (
    BASE_DIR.parent / "09_langgraph_essay_workflow"
    if (BASE_DIR.parent / "09_langgraph_essay_workflow").exists()
    else BASE_DIR.parent / "langgraph_essay_workflow"
)


def generate_structured_essay(title: str, description: str) -> str:
    """Generate a full structured essay (Introduction + 3 Headings) using the LangGraph StateGraph workflow.

    Args:
        title: Essay title.
        description: Key points, focus, or topic description for the essay.
    """
    if str(LANGGRAPH_DIR) not in sys.path:
        sys.path.insert(0, str(LANGGRAPH_DIR))
    from essay_graph import essay_app

    print(f"  [Tool -> LangGraph] Generating essay: '{title}'")
    result = essay_app.invoke(
        {
            "title": title.strip(),
            "description": description.strip(),
            "headings": [],
            "introduction": "",
            "section_1": "",
            "section_2": "",
            "section_3": "",
            "final_essay": "",
        }
    )
    return result["final_essay"]


# -------------------- Load MCP Servers + Build LlamaIndex ReActAgent --------------------
async def load_mcp_tools():
    """Connect to local stdio MCP servers (Google Drive/Docs + Firecrawl) and return LlamaIndex tools."""
    mcp_tools = []
    server_specs = [
        ("GoogleDriveAndDocsMCP", MCP_DIR / "gdrive_mcp.py"),
        ("FirecrawlMCP", MCP_DIR / "firecrawl_mcp.py"),
    ]
    for label, script_path in server_specs:
        if not script_path.exists():
            continue
        try:
            client = BasicMCPClient(sys.executable, args=[str(script_path)])
            spec = McpToolSpec(client=client)
            tools = await spec.to_tool_list_async()
            mcp_tools.extend(tools)
            print(f"  [MCP] Loaded {len(tools)} tools from {label}")
        except Exception as exc:
            print(f"  [MCP Warning] Could not load {label}: {exc}")
    return mcp_tools


async def build_agent():
    """Build the full ReActAgent with local tools + LangGraph + MCP tools."""
    base_tools = [
        FunctionTool.from_defaults(fn=lookup_student),
        FunctionTool.from_defaults(fn=query_department_stats),
        FunctionTool.from_defaults(fn=web_search),
        FunctionTool.from_defaults(fn=generate_structured_essay),
    ]
    mcp_tools = await load_mcp_tools()
    all_tools = base_tools + mcp_tools

    llm = GoogleGenAI(model="gemini-3.5-flash-lite", api_key=API_KEY)
    react_agent = ReActAgent(
        tools=all_tools,
        llm=llm,
        system_prompt=(
            "You are a helpful AI assistant with access to:\n"
            "1) A temporary 100-student SQLite database (lookup_student, query_department_stats).\n"
            "2) Live web search (web_search) and Firecrawl MCP tools (firecrawl_scrape_url, firecrawl_search_web).\n"
            "3) Google Drive & Google Docs MCP tools (create_google_doc, save_text_file_to_drive, list_drive_files, read_google_doc).\n"
            "4) LangGraph Essay Generator tool (generate_structured_essay) that produces an Introduction + 3 Headings.\n"
            "CRITICAL RULES:\n"
            "- NEVER say 'I do not have real-time access' for current weather, news, prices, or external facts — ALWAYS call web_search or firecrawl tools.\n"
            "- When the user gives a specific URL to read/summarize/scrape, use firecrawl_scrape_url(url).\n"
            "- When the user asks to write/generate an essay (especially with an Introduction + 3 Headings), ALWAYS call generate_structured_essay(title, description).\n"
            "- When the user asks to create a Google Doc or save a report/essay/file to Google Drive, use create_google_doc or save_text_file_to_drive and return the exact link.\n"
            "- When a task combines steps (e.g. look up a student, generate a LangGraph essay on their field, and save to Google Drive), chain the tools step by step."
        ),
    )
    tool_names = [t.metadata.name for t in all_tools]
    return react_agent, tool_names


async def ask_with_retry(react_agent: ReActAgent, user_q: str, ctx: Context, retries: int = 3) -> str:
    """Run agent with automatic retry on temporary Gemini 503/429 spikes."""
    for attempt in range(1, retries + 1):
        try:
            response = await react_agent.run(user_q, ctx=ctx)
            return str(response)
        except Exception as exc:
            msg = str(exc)
            if ("503" in msg or "UNAVAILABLE" in msg or "429" in msg) and attempt < retries:
                wait_sec = 2 * attempt
                print(f"  [Temporary API spike, retrying in {wait_sec}s... ({attempt}/{retries})]")
                await asyncio.sleep(wait_sec)
                continue
            raise


async def chat_loop() -> None:
    react_agent, tool_names = await build_agent()
    ctx = Context(react_agent)
    print("\n=== LlamaIndex Multi-Tool + MCP AI Agent ===")
    print(f"Loaded Tools ({len(tool_names)}): {', '.join(tool_names)}")
    print("Type 'exit' to quit.\n")

    while True:
        user_q = input("You: ").strip()
        if not user_q:
            continue
        if user_q.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        try:
            response = await ask_with_retry(react_agent, user_q, ctx)
            print(f"\nAgent: {response}\n")
        except Exception as exc:
            print(f"\n[Error] {exc}\n")


if __name__ == "__main__":
    asyncio.run(chat_loop())
