"""Preprocessing/summarizer.py — Step 3: Batched Single-Model LLM Article Summarizer.

Strictly enforces:
- Single platform (Google AI Studio), single model (gemini-3.5-flash-lite), .env keys only
- 25-article batching per API call (~2,800 calls for 69,976 articles -> finishes in ~2.5-3 hours!)
- Concise, factual summary of strictly <= 5 sentences per article
- Crash-safe CSV checkpointing (Processed_Data/summaries_checkpoint.csv) for exact resume
- Balanced round-robin ordering across all 7 categories
- Writes Processed_Data/summarized_data.csv, Processed_Data/summary.json, and Step 3 Report
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.logger import get_logger
from src.utils.reproducibility import set_global_seed

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
CHECKPOINT_COLS = [
    "Article_ID",
    "Summary",
    "Sentence_Count",
    "Model",
    "Prompt_Tokens",
    "Completion_Tokens",
    "Summarized_At",
]

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
LINE_PARSE_RE = re.compile(r"^ID\|(\d+)\|(.+)$")


def load_dotenv_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ[key] = val


def is_internet_available(timeout: float = 3.0) -> bool:
    try:
        socket.getaddrinfo("generativelanguage.googleapis.com", 443)
        with socket.create_connection(("8.8.8.8", 53), timeout=timeout):
            return True
    except OSError:
        return False


def enforce_max_sentences(text: str, max_sentences: int = 5) -> tuple[str, int]:
    cleaned = re.sub(
        r"^(here\s+is\s+(a\s+)?summary[^:]*:\s*|summary\s*:\s*)",
        "",
        str(text).strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if len(sentences) > max_sentences:
        sentences = sentences[:max_sentences]
    final_text = " ".join(sentences).strip()
    if final_text and final_text[-1] not in ".!?":
        final_text += "."
    return final_text, len(sentences)


def truncate_article(content: str, max_chars: int) -> str:
    body = str(content).strip()
    if len(body) <= max_chars:
        return body
    head_len = int(max_chars * 0.80)
    tail_len = max_chars - head_len - 10
    return body[:head_len].rsplit(" ", 1)[0] + " ... " + body[-tail_len:].split(" ", 1)[-1]


def interleave_by_category(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.assign(_rr_rank=df.groupby("Category").cumcount())
        .sort_values(["_rr_rank", "Category"], kind="mergesort")
        .drop(columns=["_rr_rank"])
        .reset_index(drop=True)
    )


class RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.min_interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_for = self._next_allowed - now
                self._next_allowed += self.min_interval
            else:
                sleep_for = 0.0
                self._next_allowed = now + self.min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)


def build_batch_prompt(batch_rows: list[dict[str, Any]], max_input_chars: int) -> str:
    blocks = []
    for r in batch_rows:
        aid = int(r["Article_ID"])
        title = str(r["Title"]).strip()
        desc = "" if pd.isna(r.get("Description")) else str(r.get("Description", "")).strip()
        content = truncate_article(r["Content"], max_input_chars)
        desc_line = f"\nDescription: {desc[:250]}" if desc else ""
        blocks.append(f"[{aid}] Title: {title}{desc_line}\nContent: {content}")

    return (
        f"You are an expert news editor. Summarize each of the {len(batch_rows)} news articles below in "
        "3 to 5 concise, factual sentences preserving the main topic, key entities, and core developments. "
        "Do not invent facts or add bullet points. Output ONLY one line per article in the exact format:\n"
        "ID|<Article_ID>|<3 to 5 sentence summary on a single line>\n\n"
        "Articles:\n\n" + "\n\n".join(blocks)
    )


def call_gemini_batch(
    session: requests.Session,
    api_base_url: str,
    api_keys: list[str],
    daily_exhausted_keys: set[str],
    key_idx_ref: list[int],
    key_lock: threading.Lock,
    model: str,
    batch_rows: list[dict[str, Any]],
    max_input_chars: int,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    retry_backoff_sec: float,
    limiter: RateLimiter,
) -> tuple[dict[int, str], int, int, str]:
    prompt = build_batch_prompt(batch_rows, max_input_chars=max_input_chars)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }

    last_err = "unknown_error"
    attempt = 0
    while attempt < max_retries:
        # If internet is down, PAUSE and wait until internet comes back without consuming retries!
        if not is_internet_available():
            while not is_internet_available():
                time.sleep(15.0)
            time.sleep(3.0)

        limiter.wait()
        with key_lock:
            avail_keys = [k for k in api_keys if k not in daily_exhausted_keys]
            if not avail_keys:
                return {}, 0, 0, "daily_quota_exhausted"
            active_key = avail_keys[key_idx_ref[0] % len(avail_keys)]
            key_idx_ref[0] += 1

        attempt += 1
        url = f"{api_base_url.rstrip('/')}/{model}:generateContent?key={active_key}"
        try:
            resp = session.post(url, json=payload, timeout=90)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    last_err = "empty_candidates"
                    continue
                parts = candidates[0].get("content", {}).get("parts", [])
                non_thought = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                text = non_thought[-1] if non_thought else ""
                usage = data.get("usageMetadata", {})
                p_tok = int(usage.get("promptTokenCount", 0))
                c_tok = int(usage.get("candidatesTokenCount", 0))

                result_map: dict[int, str] = {}
                for raw_line in text.splitlines():
                    line = raw_line.strip().lstrip("*-• ")
                    m = LINE_PARSE_RE.match(line)
                    if m:
                        result_map[int(m.group(1))] = m.group(2).strip()
                if result_map:
                    return result_map, p_tok, c_tok, "ok"
                last_err = "parse_0_lines"
            elif resp.status_code == 429:
                body_low = resp.text.lower()
                if "perday" in body_low or "per_day" in body_low or "requests per day" in body_low:
                    with key_lock:
                        daily_exhausted_keys.add(active_key)
                        if len(daily_exhausted_keys) >= len(api_keys):
                            return {}, 0, 0, "daily_quota_exhausted"
                    attempt -= 1  # Try remaining keys without burning retry
                    continue
                last_err = "rate_limited_429"
                time.sleep(min(retry_backoff_sec * attempt * 3.0, 50.0))
                continue
            elif resp.status_code in (500, 502, 503, 504):
                last_err = f"server_{resp.status_code}"
                time.sleep(retry_backoff_sec * attempt)
                continue
            elif resp.status_code in (401, 403):
                with key_lock:
                    daily_exhausted_keys.add(active_key)
                    if len(daily_exhausted_keys) >= len(api_keys):
                        return {}, 0, 0, f"fatal_http_{resp.status_code}"
                attempt -= 1
                continue
            elif resp.status_code in (400, 404):
                return {}, 0, 0, f"fatal_http_{resp.status_code}:{resp.text[:160]}"
            else:
                last_err = f"http_{resp.status_code}"
        except requests.RequestException as exc:
            if not is_internet_available():
                attempt -= 1  # Do not count internet outage as a failed attempt
                continue
            last_err = type(exc).__name__

        time.sleep(retry_backoff_sec * attempt)

    return {}, 0, 0, last_err


def write_step_03_report(report_path: Path, stats: dict[str, Any]) -> None:
    lines = [
        "# Step 3 Report: LLM API Article Summarization",
        "",
        f"- **Generated (UTC):** `{stats['generated_at_utc']}`",
        f"- **Status:** `{stats['status']}`",
        f"- **Provider / Model:** `{stats['provider']}` / `{stats['model']}` (Single Consistent Model)",
        f"- **Batch Size:** `{stats['batch_size']}` articles/request",
        f"- **Total Clean Input Articles:** `{stats['total_input_articles']:,}`",
        f"- **Summarized (Completed):** `{stats['summarized_count']:,}` (`{stats['completion_pct']}%`)",
        f"- **Saved This Session:** `{stats['saved_in_session']:,}` | **Failed Batches:** `{stats['failed_batches_in_session']:,}`",
        f"- **Max Sentences Enforced:** `<= {stats['max_sentences']}` (Avg: `{stats['avg_sentences']}` sentences, `{stats['avg_summary_words']}` words)",
        f"- **Total Tokens Used (Prompt / Completion):** `{stats['total_prompt_tokens']:,}` / `{stats['total_completion_tokens']:,}`",
        f"- **Checkpoint CSV:** `{stats['checkpoint_csv']}`",
        f"- **Output CSV:** `{stats['summarized_csv']}`",
        "",
        "## Category Balance of Summarized Articles",
        "",
        "| Category | Summarized |",
        "| --- | ---: |",
    ]
    for cat, cnt in stats.get("category_summarized_counts", {}).items():
        lines.append(f"| `{cat}` | {cnt:,} |")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_outputs(
    df: pd.DataFrame,
    checkpoint_csv: Path,
    summarized_csv: Path,
    summary_json: Path,
    report_md: Path,
    cfg: dict[str, Any],
    saved_this_run: int,
    failed_batches: int,
    stop_reason: str,
) -> dict[str, Any]:
    scfg = cfg["summarization"]
    ckpt_final = pd.read_csv(checkpoint_csv, encoding="utf-8-sig").drop_duplicates(
        subset=["Article_ID"], keep="last"
    )
    merged = df.merge(
        ckpt_final[["Article_ID", "Summary", "Sentence_Count"]],
        on="Article_ID",
        how="inner",
    )
    tmp_out = summarized_csv.with_suffix(".csv.tmp")
    merged.to_csv(tmp_out, index=False, encoding="utf-8-sig")
    tmp_out.replace(summarized_csv)

    total_input = len(df)
    status = "COMPLETE" if len(merged) >= total_input else f"IN_PROGRESS_CHECKPOINTED ({stop_reason})"
    stats = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "provider": scfg["provider"],
        "model": scfg["model"],
        "batch_size": int(scfg["batch_size"]),
        "max_sentences": int(scfg["max_sentences"]),
        "total_input_articles": int(total_input),
        "summarized_count": int(len(merged)),
        "completion_pct": round(len(merged) / max(total_input, 1) * 100.0, 2),
        "saved_in_session": int(saved_this_run),
        "failed_batches_in_session": int(failed_batches),
        "avg_sentences": round(float(merged["Sentence_Count"].mean()), 2) if len(merged) else 0.0,
        "avg_summary_words": round(
            float(merged["Summary"].astype(str).str.split().str.len().mean()), 2
        )
        if len(merged)
        else 0.0,
        "total_prompt_tokens": int(ckpt_final["Prompt_Tokens"].sum()) if len(ckpt_final) else 0,
        "total_completion_tokens": int(ckpt_final["Completion_Tokens"].sum())
        if len(ckpt_final)
        else 0,
        "category_summarized_counts": {
            str(k): int(v) for k, v in merged["Category"].value_counts().to_dict().items()
        }
        if len(merged)
        else {},
        "checkpoint_csv": scfg["checkpoint_csv"],
        "summarized_csv": cfg["summarized_csv"],
    }

    existing_summary = {}
    if summary_json.exists():
        try:
            existing_summary = json.loads(summary_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_summary = {}
    existing_summary["summarization"] = stats
    summary_json.write_text(json.dumps(existing_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_step_03_report(report_md, stats)
    return stats


def run_summarization(limit: int | None = None) -> dict[str, Any]:
    load_dotenv_file(ROOT_DIR / ".env")
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    scfg = cfg["summarization"]
    set_global_seed(int(cfg["random_state"]))
    logger = get_logger("summarizer", log_dir=ROOT_DIR / "logs")

    k_list = [
        os.environ.get(scfg["api_key_env_var"], "").strip(),
        os.environ.get(scfg.get("backup_api_key_env_var", ""), "").strip(),
    ]
    for idx in range(3, 15):
        v = os.environ.get(f"GEMINI_API_KEY_{idx}", "").strip()
        if v:
            k_list.append(v)
    api_keys = list(dict.fromkeys(k for k in k_list if k and "your_" not in k.lower()))
    if not api_keys:
        raise RuntimeError(
            f"Missing valid API key! Set {scfg['api_key_env_var']} inside {ROOT_DIR / '.env'}."
        )

    input_csv = ROOT_DIR / cfg["input_csv"]
    checkpoint_csv = ROOT_DIR / scfg["checkpoint_csv"]
    summarized_csv = ROOT_DIR / cfg["summarized_csv"]
    summary_json = ROOT_DIR / cfg["summary_json"]
    report_md = ROOT_DIR / cfg["report_md"]
    checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)

    df = interleave_by_category(pd.read_csv(input_csv, encoding="utf-8-sig"))
    total_input = len(df)

    done_ids: set[int] = set()
    if checkpoint_csv.exists() and checkpoint_csv.stat().st_size > 0:
        ckpt_df = pd.read_csv(checkpoint_csv, encoding="utf-8-sig")
        done_ids = set(ckpt_df["Article_ID"].astype(int).tolist())
    else:
        with checkpoint_csv.open("w", encoding="utf-8-sig", newline="") as fh:
            csv.DictWriter(fh, fieldnames=CHECKPOINT_COLS).writeheader()

    pending_df = df[~df["Article_ID"].isin(done_ids)]
    if limit is not None:
        pending_df = pending_df.head(limit)

    batch_size = int(scfg["batch_size"])
    report_every = int(scfg["checkpoint_report_every"])
    limiter = RateLimiter(rpm=int(scfg["requests_per_minute_limit"]))
    write_lock = threading.Lock()
    key_lock = threading.Lock()
    key_idx_ref = [0]
    daily_exhausted_keys: set[str] = set()

    logger.info(
        "Step 3 Batched Summarizer | Provider=%s Model=%s | Keys=%d | Batch=%d | Done=%d/%d | Pending=%d",
        scfg["provider"],
        scfg["model"],
        len(api_keys),
        batch_size,
        len(done_ids),
        total_input,
        len(pending_df),
    )

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)

    saved_this_run = 0
    failed_batches = 0
    last_report_saved = 0
    stop_reason = "completed_run"

    rows = pending_df[["Article_ID", "Title", "Description", "Content"]].to_dict("records")
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]

    def process_batch(batch: list[dict[str, Any]]) -> tuple[int, int, int, str]:
        res_map, p_tok, c_tok, status = call_gemini_batch(
            session=session,
            api_base_url=scfg["api_base_url"],
            api_keys=api_keys,
            daily_exhausted_keys=daily_exhausted_keys,
            key_idx_ref=key_idx_ref,
            key_lock=key_lock,
            model=scfg["model"],
            batch_rows=batch,
            max_input_chars=int(scfg["max_input_chars_per_article"]),
            temperature=float(scfg["temperature"]),
            max_tokens=int(scfg["max_tokens"]),
            max_retries=int(scfg["max_retries"]),
            retry_backoff_sec=float(scfg["retry_backoff_sec"]),
            limiter=limiter,
        )
        if status != "ok" or not res_map:
            return 0, 0, 0, status

        now_iso = datetime.now(timezone.utc).isoformat()
        per_p = p_tok // max(len(res_map), 1)
        per_c = c_tok // max(len(res_map), 1)
        valid_ids = {int(r["Article_ID"]) for r in batch}
        batch_saved = 0

        with write_lock:
            with checkpoint_csv.open("a", encoding="utf-8-sig", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=CHECKPOINT_COLS)
                for aid, raw_sum in res_map.items():
                    if aid not in valid_ids or aid in done_ids:
                        continue
                    clean_sum, sent_cnt = enforce_max_sentences(
                        raw_sum, max_sentences=int(scfg["max_sentences"])
                    )
                    if len(clean_sum) < int(scfg["min_summary_chars"]):
                        continue
                    writer.writerow(
                        {
                            "Article_ID": aid,
                            "Summary": clean_sum,
                            "Sentence_Count": sent_cnt,
                            "Model": scfg["model"],
                            "Prompt_Tokens": per_p,
                            "Completion_Tokens": per_c,
                            "Summarized_At": now_iso,
                        }
                    )
                    done_ids.add(aid)
                    batch_saved += 1
                fh.flush()
        return batch_saved, p_tok, c_tok, "ok"

    try:
        max_workers = int(scfg["max_workers"])
        chunk_step = max_workers * 10
        quota_exhausted = False
        pass_num = 0
        while not quota_exhausted:
            pass_num += 1
            rem_df = df[~df["Article_ID"].isin(done_ids)]
            if limit is not None:
                rem_df = rem_df.head(max(0, limit - saved_this_run))
            if len(rem_df) == 0:
                break
            if len(rem_df) <= 40:
                cur_batch_size = 1
            elif pass_num == 1 and len(rem_df) > 2500:
                cur_batch_size = batch_size
            else:
                cur_batch_size = min(20, batch_size)
            rem_rows = rem_df[["Article_ID", "Title", "Description", "Content"]].to_dict("records")
            cur_batches = [rem_rows[i : i + cur_batch_size] for i in range(0, len(rem_rows), cur_batch_size)]
            logger.info("Pass %d | Remaining articles=%d | Batch size=%d", pass_num, len(rem_df), cur_batch_size)
            made_progress_in_pass = False

            for start_i in range(0, len(cur_batches), chunk_step):
                chunk_batches = cur_batches[start_i : start_i + chunk_step]
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futs = [pool.submit(process_batch, b) for b in chunk_batches]
                    for fut in as_completed(futs):
                        b_saved, p_tok, c_tok, status = fut.result()
                        if status == "ok" and b_saved > 0:
                            made_progress_in_pass = True
                            saved_this_run += b_saved
                            logger.info(
                                "Batch +%d saved | Total=%d/%d (%.2f%%) | tokens=%d+%d",
                                b_saved,
                                len(done_ids),
                                total_input,
                                len(done_ids) / max(total_input, 1) * 100.0,
                                p_tok,
                                c_tok,
                            )
                        elif status == "daily_quota_exhausted":
                            quota_exhausted = True
                            stop_reason = "daily_quota_exhausted"
                        else:
                            failed_batches += 1
                            logger.warning("Batch failed: %s", status)

                if quota_exhausted:
                    logger.warning("All configured API keys hit daily quota. Stopping cleanly & saving checkpoint!")
                    break

                if saved_this_run - last_report_saved >= report_every:
                    export_outputs(
                        df,
                        checkpoint_csv,
                        summarized_csv,
                        summary_json,
                        report_md,
                        cfg,
                        saved_this_run,
                        failed_batches,
                        "running",
                    )
                    last_report_saved = saved_this_run
                    logger.info("Checkpoint report updated at %d/%d articles.", len(done_ids), total_input)

            if not made_progress_in_pass:
                break

    except KeyboardInterrupt:
        stop_reason = "interrupted_by_user"
        logger.warning("Interrupted by user. Checkpoints safely flushed.")
    finally:
        session.close()
        stats = export_outputs(
            df,
            checkpoint_csv,
            summarized_csv,
            summary_json,
            report_md,
            cfg,
            saved_this_run,
            failed_batches,
            stop_reason,
        )
        logger.info(
            "Step 3 session finished (%s) | Total summarized=%d/%d (%.2f%%)",
            stop_reason,
            stats["summarized_count"],
            total_input,
            stats["completion_pct"],
        )

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 3: Batched Single-Model LLM Summarizer")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for testing.")
    args = parser.parse_args()
    run_summarization(limit=args.limit)
