"""Custom CrewAI tools for job search, JD scraping, and human-approved HR emails."""

from __future__ import annotations

import json
import mimetypes
import os
import re
import smtplib
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup
from crewai.tools import tool
from ddgs import DDGS

from src.config import PROJECT_ROOT, load_candidate_profile

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


@tool("search_jobs")
def search_jobs_tool(query: str, max_results: int = 8) -> str:
    """Search the web for fresher IT job postings and return titles, URLs, and snippets."""
    try:
        results: list[dict[str, str]] = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("href", ""),
                        "snippet": item.get("body", ""),
                    }
                )
        return json.dumps(results, indent=2, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": f"Job search failed: {exc}"})


@tool("fetch_job_details")
def fetch_job_details_tool(url: str) -> str:
    """Fetch a job posting URL, extract clean JD text, and find any HR/recruiter emails."""
    try:
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=15)
        resp.raise_for_status()
    except Exception as exc:
        return json.dumps({"url": url, "error": f"Failed to fetch page: {exc}"})

    soup = BeautifulSoup(resp.text, "html.parser")

    mailto_emails: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href: str = anchor["href"]
        if href.lower().startswith("mailto:"):
            addr = href.split(":", 1)[1].split("?", 1)[0].strip()
            if addr:
                mailto_emails.append(addr)

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    text = " ".join(soup.get_text(separator=" ").split())
    regex_emails = EMAIL_REGEX.findall(text)

    # Deduplicate while preserving order, filtering out common image/asset false positives
    seen: set[str] = set()
    found_emails: list[str] = []
    for email in [*mailto_emails, *regex_emails]:
        lower = email.lower()
        if lower.endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")):
            continue
        if lower not in seen:
            seen.add(lower)
            found_emails.append(email)

    return json.dumps(
        {
            "url": url,
            "extracted_emails": found_emails,
            "jd_text": text[:6000],
        },
        indent=2,
        ensure_ascii=False,
    )


def _save_draft(recipient: str, subject: str, body: str, resume_path: str) -> Path:
    """Save a local copy (and JSON metadata) of the drafted email under drafts/."""
    drafts_dir = PROJECT_ROOT / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_recipient = re.sub(r"[^a-zA-Z0-9_.-]", "_", recipient or "no_email")
    stem = f"{timestamp}_{safe_recipient}"
    draft_file = drafts_dir / f"{stem}.txt"
    draft_file.write_text(
        f"To: {recipient}\n"
        f"Subject: {subject}\n"
        f"Attachment: {resume_path or 'None'}\n"
        f"{'-' * 60}\n"
        f"{body}\n",
        encoding="utf-8",
    )
    meta_file = drafts_dir / f"{stem}.json"
    meta_file.write_text(
        json.dumps(
            {
                "id": stem,
                "recipient_email": recipient,
                "subject": subject,
                "body": body,
                "attachment_path": resume_path,
                "status": "pending",
                "created_at": timestamp,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return draft_file


def _send_via_gmail_smtp(
    recipient_email: str,
    subject: str,
    body: str,
    attachment_path: str,
) -> None:
    """Send an email with optional attachment using Gmail SMTP SSL."""
    sender_email = os.getenv("GMAIL_SENDER_EMAIL", "").strip()
    app_password = os.getenv("GMAIL_APP_PASSWORD", "").strip()

    if not sender_email or not app_password:
        raise EnvironmentError(
            "GMAIL_SENDER_EMAIL or GMAIL_APP_PASSWORD is missing in .env."
        )

    msg = EmailMessage()
    msg["From"] = sender_email
    msg["To"] = recipient_email
    msg["Subject"] = subject
    msg.set_content(body)

    if attachment_path:
        path = Path(attachment_path)
        if not path.exists():
            raise FileNotFoundError(f"Resume file not found: {path}")
        mime_type, _ = mimetypes.guess_type(str(path))
        maintype, subtype = (mime_type or "application/octet-stream").split("/", 1)
        msg.add_attachment(
            path.read_bytes(),
            maintype=maintype,
            subtype=subtype,
            filename=path.name,
        )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
        smtp.login(sender_email, app_password)
        smtp.send_message(msg)


@tool("send_hr_email")
def send_hr_email_tool(recipient_email: str, subject: str, body: str) -> str:
    """Save an HR email draft, ask for human approval in the terminal, and send via Gmail SMTP."""
    profile: dict[str, Any] = load_candidate_profile()
    resume_path = profile.get("resolved_resume_path", "")
    draft_file = _save_draft(recipient_email, subject, body, resume_path)

    dry_run = os.getenv("DRY_RUN", "false").lower() == "true"

    print("\n" + "=" * 70)
    print("HUMAN APPROVAL REQUIRED - HR APPLICATION EMAIL")
    print("=" * 70)
    print(f"To        : {recipient_email}")
    print(f"Subject   : {subject}")
    print(f"Attachment: {resume_path or 'None'}")
    print(f"Draft Copy: {draft_file}")
    print("-" * 70)
    print(body)
    print("=" * 70)

    if dry_run:
        return (
            f"DRY_RUN enabled. Draft saved to {draft_file}. Email was NOT sent."
        )

    if not EMAIL_REGEX.fullmatch(recipient_email.strip()):
        return (
            f"Invalid or missing recipient email '{recipient_email}'. "
            f"Draft saved to {draft_file}. Email was NOT sent."
        )

    auto_send = os.getenv("AUTO_SEND_EMAIL", "false").lower() == "true"
    if auto_send:
        try:
            _send_via_gmail_smtp(recipient_email.strip(), subject, body, resume_path)
            meta_file = draft_file.with_suffix(".json")
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                meta["status"] = "sent"
                meta_file.write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            return f"Email automatically sent to {recipient_email} (saved at {draft_file})."
        except Exception as exc:
            return (
                f"Auto-send failed for {recipient_email}: {exc}. "
                f"Draft is preserved at {draft_file} for manual approval."
            )

    if os.getenv("UI_MODE", "false").lower() == "true":
        return (
            f"Draft queued for user approval in the UI ({draft_file}). "
            "Email will be sent when approved."
        )

    try:
        answer = input("Send this email via Gmail SMTP? [y/N]: ").strip().lower()
    except EOFError:
        answer = "n"

    if answer not in {"y", "yes"}:
        return f"User declined to send. Draft saved to {draft_file}."

    try:
        _send_via_gmail_smtp(recipient_email.strip(), subject, body, resume_path)
        return f"Email successfully sent to {recipient_email} (draft saved at {draft_file})."
    except Exception as exc:
        return (
            f"Failed to send email to {recipient_email}: {exc}. "
            f"Draft is preserved at {draft_file}."
        )


@tool("save_portal_application")
def save_portal_application_tool(
    company: str,
    role: str,
    portal_url: str,
    fit_score: str,
    cover_note: str,
    key_requirements: str = "",
) -> str:
    """Save a ready-to-paste Portal Application Kit (cover note + link) for jobs without an HR email."""
    portal_dir = PROJECT_ROOT / "portal_apps"
    portal_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_company = re.sub(r"[^a-zA-Z0-9_-]", "_", company or "company")[:30]
    safe_role = re.sub(r"[^a-zA-Z0-9_-]", "_", role or "role")[:30]
    stem = f"{timestamp}_{safe_company}_{safe_role}"
    out_file = portal_dir / f"{stem}.json"
    out_file.write_text(
        json.dumps(
            {
                "id": stem,
                "company": company,
                "role": role,
                "portal_url": portal_url,
                "fit_score": fit_score,
                "cover_note": cover_note,
                "key_requirements": key_requirements,
                "status": "ready",
                "created_at": timestamp,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return f"Saved Portal Application Kit for {company} ({role}) -> {out_file}"
