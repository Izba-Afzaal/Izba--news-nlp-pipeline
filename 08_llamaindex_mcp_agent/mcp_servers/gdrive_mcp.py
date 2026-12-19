"""Google Drive & Google Docs MCP Server (FastMCP over stdio)."""

import io
import os
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

BASE_DIR = Path(__file__).resolve().parent.parent
CREDENTIALS_PATH = BASE_DIR / "credentials.json"
TOKEN_PATH = BASE_DIR / "token.json"

SCOPES = [
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/documents",
]

mcp = MCPServer("GoogleDriveAndDocsMCP")


def get_google_credentials() -> Credentials:
    """Load cached OAuth token or run Desktop OAuth browser flow."""
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS_PATH.exists():
                raise FileNotFoundError(
                    f"Missing '{CREDENTIALS_PATH}'. Download Desktop OAuth JSON from Google Cloud Console."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    return creds


@mcp.tool()
def create_google_doc(title: str, content: str) -> str:
    """Create a new Google Doc in Google Drive with the given title and text content.

    Args:
        title: Document title in Google Drive.
        content: Full text body to write into the Google Doc.
    """
    creds = get_google_credentials()
    docs_service = build("docs", "v1", credentials=creds)

    doc = docs_service.documents().create(body={"title": title}).execute()
    doc_id = doc["documentId"]

    if content.strip():
        docs_service.documents().batchUpdate(
            documentId=doc_id,
            body={
                "requests": [
                    {
                        "insertText": {
                            "location": {"index": 1},
                            "text": content,
                        }
                    }
                ]
            },
        ).execute()

    return (
        f"Created Google Doc '{title}' successfully!\n"
        f"Document ID: {doc_id}\n"
        f"Link: https://docs.google.com/document/d/{doc_id}/edit"
    )


@mcp.tool()
def save_text_file_to_drive(filename: str, content: str) -> str:
    """Create and upload a text/markdown/CSV file directly into Google Drive.

    Args:
        filename: File name with extension (e.g. 'student_report.txt' or 'summary.md').
        content: Text content of the file.
    """
    creds = get_google_credentials()
    drive_service = build("drive", "v3", credentials=creds)

    mime = "text/markdown" if filename.lower().endswith(".md") else "text/plain"
    media = MediaIoBaseUpload(
        io.BytesIO(content.encode("utf-8")),
        mimetype=mime,
        resumable=False,
    )
    file_meta = {"name": filename}
    created = (
        drive_service.files()
        .create(body=file_meta, media_body=media, fields="id, name, webViewLink")
        .execute()
    )
    return (
        f"Uploaded '{created.get('name')}' to Google Drive!\n"
        f"File ID: {created.get('id')}\n"
        f"Link: {created.get('webViewLink')}"
    )


@mcp.tool()
def list_drive_files(query: str = "", max_results: int = 10) -> str:
    """List files in Google Drive, optionally filtered by name substring.

    Args:
        query: Optional filename substring to search for.
        max_results: Maximum number of files to return (default 10).
    """
    creds = get_google_credentials()
    drive_service = build("drive", "v3", credentials=creds)

    q_parts = ["trashed = false"]
    if query.strip():
        safe_q = query.strip().replace("'", "\\'")
        q_parts.append(f"name contains '{safe_q}'")

    res = (
        drive_service.files()
        .list(
            q=" and ".join(q_parts),
            pageSize=max(1, min(max_results, 25)),
            fields="files(id, name, mimeType, webViewLink)",
        )
        .execute()
    )
    files = res.get("files", [])
    if not files:
        return "No matching files found in Google Drive."
    return "\n".join(
        f"- {f['name']} (ID: {f['id']} | Type: {f['mimeType']} | Link: {f.get('webViewLink', '')})"
        for f in files
    )


@mcp.tool()
def read_google_doc(document_id: str) -> str:
    """Read plain text content from an existing Google Doc using its document ID.

    Args:
        document_id: The Google Doc ID from its URL or list_drive_files output.
    """
    creds = get_google_credentials()
    docs_service = build("docs", "v1", credentials=creds)
    doc = docs_service.documents().get(documentId=document_id.strip()).execute()
    title = doc.get("title", "Untitled")

    chunks = []
    for elem in doc.get("body", {}).get("content", []):
        para = elem.get("paragraph")
        if not para:
            continue
        for run in para.get("elements", []):
            txt = run.get("textRun", {}).get("content", "")
            if txt:
                chunks.append(txt)
    body_text = "".join(chunks).strip()
    return f"Title: {title}\n\n{body_text[:6000]}"


if __name__ == "__main__":
    if "--auth" in sys.argv:
        get_google_credentials()
        print(f"Google OAuth authorized! Token saved to: {TOKEN_PATH}")
    else:
        mcp.run(transport="stdio")
