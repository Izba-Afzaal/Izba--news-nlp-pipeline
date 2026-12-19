"""LangGraph Essay Generation Workflow: Title + Description -> Introduction + 3 Headings."""

import json
import os
import re
import time
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env!")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=API_KEY,
    temperature=0.6,
)


def _invoke_with_retry(prompt: str, retries: int = 3) -> str:
    """Call Gemini LLM with retry on temporary 503/429 spikes."""
    for attempt in range(1, retries + 1):
        try:
            resp = llm.invoke(prompt)
            content = resp.content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return str(content).strip()
        except Exception as exc:
            msg = str(exc)
            if ("503" in msg or "UNAVAILABLE" in msg or "429" in msg) and attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise


class EssayState(TypedDict):
    title: str
    description: str
    headings: list[str]
    introduction: str
    section_1: str
    section_2: str
    section_3: str
    final_essay: str


def plan_outline(state: EssayState) -> dict:
    """Node 1: Plan exactly 3 distinct, logical essay headings from Title + Description."""
    prompt = (
        f"You are an expert academic essay planner.\n"
        f"Title: {state['title']}\n"
        f"Description: {state['description']}\n\n"
        f"Generate EXACTLY 3 clear, compelling body section headings (do NOT include Introduction or Conclusion).\n"
        f"Return ONLY a JSON array of 3 strings, e.g. [\"Heading 1\", \"Heading 2\", \"Heading 3\"]."
    )
    raw = _invoke_with_retry(prompt)
    match = re.search(r"\[.*\]", raw, flags=re.S)
    headings = []
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                headings = [str(h).strip() for h in parsed if str(h).strip()][:3]
        except json.JSONDecodeError:
            pass
    if len(headings) < 3:
        lines = [ln.lstrip("0123456789.-*• ").strip() for ln in raw.splitlines() if ln.strip()]
        headings = lines[:3]
    while len(headings) < 3:
        headings.append(f"Key Perspective {len(headings) + 1}")
    return {"headings": headings}


def write_introduction(state: EssayState) -> dict:
    """Node 2: Write an engaging Introduction covering the Title, Description, and 3 planned headings."""
    h_list = "\n".join(f"- {h}" for h in state["headings"])
    prompt = (
        f"Write a well-structured, engaging **Introduction** (1-2 rich paragraphs, ~130-180 words) for an essay.\n"
        f"Title: {state['title']}\n"
        f"Description / Focus: {state['description']}\n"
        f"Upcoming 3 Headings:\n{h_list}\n\n"
        f"Write ONLY the Introduction body paragraphs (do not repeat the title or add a heading)."
    )
    return {"introduction": _invoke_with_retry(prompt)}


def _write_body_section(state: EssayState, idx: int) -> str:
    heading = state["headings"][idx]
    prompt = (
        f"Write a detailed, well-reasoned essay section for the heading below.\n"
        f"Essay Title: {state['title']}\n"
        f"Essay Description: {state['description']}\n"
        f"Current Section Heading ({idx + 1} of 3): {heading}\n\n"
        f"Write 2 cohesive, informative paragraphs (~150-220 words) with concrete examples or explanation.\n"
        f"Write ONLY the section paragraphs (do not repeat the heading itself)."
    )
    return _invoke_with_retry(prompt)


def write_section_1(state: EssayState) -> dict:
    """Node 3: Write body section for Heading 1."""
    return {"section_1": _write_body_section(state, 0)}


def write_section_2(state: EssayState) -> dict:
    """Node 4: Write body section for Heading 2."""
    return {"section_2": _write_body_section(state, 1)}


def write_section_3(state: EssayState) -> dict:
    """Node 5: Write body section for Heading 3."""
    return {"section_3": _write_body_section(state, 2)}


def compile_essay(state: EssayState) -> dict:
    """Node 6: Assemble Title + Introduction + 3 Headings into the final formatted Markdown essay."""
    h1, h2, h3 = state["headings"][0], state["headings"][1], state["headings"][2]
    final = (
        f"# {state['title']}\n\n"
        f"## Introduction\n"
        f"{state['introduction']}\n\n"
        f"## 1. {h1}\n"
        f"{state['section_1']}\n\n"
        f"## 2. {h2}\n"
        f"{state['section_2']}\n\n"
        f"## 3. {h3}\n"
        f"{state['section_3']}\n"
    )
    return {"final_essay": final}


def build_essay_graph():
    """Construct and compile the LangGraph StateGraph workflow."""
    graph = StateGraph(EssayState)

    graph.add_node("plan_outline", plan_outline)
    graph.add_node("write_introduction", write_introduction)
    graph.add_node("write_section_1", write_section_1)
    graph.add_node("write_section_2", write_section_2)
    graph.add_node("write_section_3", write_section_3)
    graph.add_node("compile_essay", compile_essay)

    graph.add_edge(START, "plan_outline")
    graph.add_edge("plan_outline", "write_introduction")
    graph.add_edge("write_introduction", "write_section_1")
    graph.add_edge("write_section_1", "write_section_2")
    graph.add_edge("write_section_2", "write_section_3")
    graph.add_edge("write_section_3", "compile_essay")
    graph.add_edge("compile_essay", END)

    return graph.compile()


essay_app = build_essay_graph()


if __name__ == "__main__":
    print("=== LangGraph Essay Generator (Introduction + 3 Headings) ===")
    title = input("Enter Essay Title: ").strip()
    description = input("Enter Essay Description: ").strip()

    init_state: EssayState = {
        "title": title,
        "description": description,
        "headings": [],
        "introduction": "",
        "section_1": "",
        "section_2": "",
        "section_3": "",
        "final_essay": "",
    }

    print("\nRunning LangGraph workflow...\n")
    result = essay_app.invoke(init_state)
    print(result["final_essay"])
