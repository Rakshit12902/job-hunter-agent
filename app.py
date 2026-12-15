"""Streamlit live UI for the CrewAI Job Hunter Agent."""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

import streamlit as st

from src.config import PROJECT_ROOT, load_candidate_profile
from src.crew import build_job_hunter_crew
from src.tools import _send_via_gmail_smtp

ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


class _ThreadSafeLogBuffer(io.StringIO):
    """Thread-safe stdout buffer; never calls Streamlit APIs from worker threads."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._buffer = ""

    def write(self, text: str) -> int:
        clean = ANSI_ESCAPE.sub("", text)
        with self._lock:
            self._buffer += clean
        return len(text)

    def get_tail(self, max_lines: int = 120) -> str:
        with self._lock:
            lines = self._buffer.splitlines()[-max_lines:]
            return "\n".join(lines)

    def flush(self) -> None:
        pass


def _load_json_items(folder_name: str) -> list[tuple[Path, dict]]:
    target_dir = PROJECT_ROOT / folder_name
    if not target_dir.exists():
        return []
    items: list[tuple[Path, dict]] = []
    for path in sorted(target_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append((path, data))
        except Exception:
            continue
    return items


def _sync_streamlit_secrets() -> None:
    """Copy Streamlit Cloud secrets into os.environ when running on Streamlit Cloud."""
    try:
        for key in ("MODEL", "GEMINI_API_KEY", "GMAIL_SENDER_EMAIL", "GMAIL_APP_PASSWORD"):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


def main() -> None:
    st.set_page_config(
        page_title="Job Hunter Agent (CrewAI)",
        page_icon="💼",
        layout="wide",
    )
    _sync_streamlit_secrets()
    st.title("💼 Fresher IT Job Hunter Agent (Live View)")
    st.caption(
        "Watch the 3-agent CrewAI pipeline search jobs, read JDs, extract HR emails, "
        "and queue personalized applications for your approval."
    )

    profile_path = PROJECT_ROOT / "candidate_profile.json"
    profile = load_candidate_profile(profile_path)

    with st.sidebar:
        st.header("Candidate Profile")
        name = st.text_input("Full Name", value=profile.get("name", ""))
        email = st.text_input("Email", value=profile.get("email", ""))
        phone = st.text_input("Phone", value=profile.get("phone", ""))
        course = st.text_input("Course", value=profile.get("course", ""))
        branch = st.text_input("Branch", value=profile.get("branch", ""))
        grad_year = st.number_input(
            "Graduation Year", value=int(profile.get("graduation_year", 2026)), step=1
        )
        cgpa = st.text_input("CGPA", value=profile.get("cgpa", ""))
        location = st.text_input("Preferred Location", value=profile.get("location", ""))
        skills_str = st.text_area(
            "Skills (comma-separated)",
            value=", ".join(profile.get("skills", [])),
        )
        projects_summary = st.text_area(
            "Projects Summary", value=profile.get("projects_summary", "")
        )
        resume_file = st.file_uploader(
            "Upload Resume (PDF/TXT/DOCX)", type=["pdf", "txt", "docx"]
        )

        if st.button("Save Profile", use_container_width=True):
            updated = dict(profile)
            updated.update(
                {
                    "name": name,
                    "email": email,
                    "phone": phone,
                    "course": course,
                    "branch": branch,
                    "graduation_year": int(grad_year),
                    "cgpa": cgpa,
                    "location": location,
                    "skills": [s.strip() for s in skills_str.split(",") if s.strip()],
                    "projects_summary": projects_summary,
                }
            )
            if resume_file is not None:
                saved_resume = PROJECT_ROOT / resume_file.name
                saved_resume.write_bytes(resume_file.getvalue())
                updated["resume_path"] = resume_file.name
            updated.pop("resolved_resume_path", None)
            profile_path.write_text(
                json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            st.success("Profile saved!")
            st.rerun()

        st.divider()
        gmail_ok = bool(
            os.getenv("GMAIL_SENDER_EMAIL", "").strip()
            and os.getenv("GMAIL_APP_PASSWORD", "").strip()
        )
        if gmail_ok:
            st.success(f"Gmail SMTP ready ({os.getenv('GMAIL_SENDER_EMAIL')})")
        else:
            st.warning(
                "GMAIL_APP_PASSWORD is not set in `.env`. "
                "You can still search, read JDs, and preview/edit drafts."
            )

    st.subheader("🔍 Job Search Filters")
    f1, f2, f3, f4 = st.columns([2, 1.5, 1.5, 1])
    with f1:
        default_role = (profile.get("target_roles") or ["Software Engineer"])[0]
        role_input = st.text_input("Target Role", value=default_role)
    with f2:
        exp_level = st.selectbox(
            "Experience Level",
            ["Fresher (0 years)", "0-1 years", "1-2 years", "Internship"],
            index=0,
        )
    with f3:
        loc_input = st.text_input("Location", value=profile.get("location", "Bengaluru, India"))
    with f4:
        work_mode = st.selectbox("Work Mode", ["Any", "Remote", "Hybrid", "On-site"], index=0)

    k1, k2, k3, k4 = st.columns([2.5, 1.5, 1.5, 1])
    with k1:
        extra_keywords = st.text_input(
            "Tech Stack / Keywords",
            value=" ".join((profile.get("skills") or ["Python", "SQL"])[:3]),
        )
    with k2:
        include_hr_email = st.checkbox("Prioritize HR email postings", value=True)
    with k3:
        auto_send = st.checkbox(
            "Auto-send HR emails",
            value=gmail_ok,
            help="Automatically send via Gmail SMTP whenever an HR email is found (requires GMAIL_APP_PASSWORD).",
        )
    with k4:
        max_jobs = st.number_input("Max Jobs", min_value=1, max_value=10, value=3)

    query_parts = [role_input.strip()]
    if exp_level == "Fresher (0 years)":
        query_parts.append("fresher")
    elif exp_level == "Internship":
        query_parts.append("internship")
    else:
        query_parts.append(exp_level)
    if loc_input.strip():
        query_parts.append(loc_input.strip())
    if work_mode != "Any":
        query_parts.append(work_mode.lower())
    if extra_keywords.strip():
        query_parts.append(extra_keywords.strip())
    if include_hr_email:
        query_parts.append('"send resume" "hr@" -site:linkedin.com -site:naukri.com -site:indeed.com')

    composed_query = " ".join(part for part in query_parts if part)
    col_q, col_run = st.columns([4.5, 1.5])
    with col_q:
        final_query = st.text_input("Final Search Query (editable)", value=composed_query)
    with col_run:
        st.write("")
        st.write("")
        run_clicked = st.button("🚀 Run Agent (Live)", type="primary", use_container_width=True)

    if run_clicked:
        os.environ["UI_MODE"] = "true"
        os.environ["DRY_RUN"] = "false"
        os.environ["AUTO_SEND_EMAIL"] = "true" if auto_send else "false"
        fresh_profile = load_candidate_profile(profile_path)
        fresh_profile["experience_level"] = exp_level
        fresh_profile["work_mode"] = work_mode

        st.subheader("🔴 Live Agent Activity")
        status_text = st.empty()
        log_box = st.empty()

        log_buffer = _ThreadSafeLogBuffer()
        outcome: dict[str, object] = {"result": None, "error": None}

        def _worker() -> None:
            try:
                with redirect_stdout(log_buffer):
                    crew = build_job_hunter_crew(
                        profile=fresh_profile,
                        search_query=final_query.strip(),
                        max_jobs=int(max_jobs),
                    )
                    outcome["result"] = crew.kickoff()
            except Exception as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        status_text.info("Agents are running: Job Researcher → JD Analyst → Outreach Specialist...")
        while thread.is_alive():
            tail = log_buffer.get_tail()
            if tail:
                log_box.code(tail, language="text")
            time.sleep(0.4)

        thread.join()
        tail = log_buffer.get_tail()
        if tail:
            log_box.code(tail, language="text")

        if outcome["error"] is not None:
            status_text.error(f"Agent run failed: {outcome['error']}")
        else:
            status_text.success("Agent run completed!")
            st.subheader("📋 Final Summary & Direct Portal Links")
            st.markdown(str(outcome["result"]))

    st.divider()
    st.subheader("✉️ HR Email Drafts (Human Approval Queue)")
    drafts = _load_json_items("drafts")
    if not drafts:
        st.info("No HR email drafts queued yet. Run the agent above to generate drafts.")
    else:
        for meta_path, data in drafts:
            status = data.get("status", "pending")
            badge = {
                "pending": "🟡 Pending Approval",
                "sent": "🟢 Sent",
                "discarded": "⚪ Discarded",
            }.get(status, status)
            with st.expander(
                f"{badge} — To: {data.get('recipient_email')} | {data.get('subject')}",
                expanded=(status == "pending"),
            ):
                to_val = st.text_input(
                    "To", value=data.get("recipient_email", ""), key=f"to_{meta_path.stem}"
                )
                subj_val = st.text_input(
                    "Subject", value=data.get("subject", ""), key=f"subj_{meta_path.stem}"
                )
                body_val = st.text_area(
                    "Body", value=data.get("body", ""), height=220, key=f"body_{meta_path.stem}"
                )
                st.caption(f"Attachment: `{data.get('attachment_path') or 'None'}`")

                if status == "pending":
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button(
                            "✅ Approve & Send via Gmail",
                            key=f"send_{meta_path.stem}",
                            type="primary",
                        ):
                            try:
                                _send_via_gmail_smtp(
                                    to_val.strip(),
                                    subj_val.strip(),
                                    body_val,
                                    data.get("attachment_path", ""),
                                )
                                data["status"] = "sent"
                                data["recipient_email"] = to_val.strip()
                                data["subject"] = subj_val.strip()
                                data["body"] = body_val
                                meta_path.write_text(
                                    json.dumps(data, indent=2, ensure_ascii=False),
                                    encoding="utf-8",
                                )
                                st.success(f"Sent to {to_val}!")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Send failed: {exc}")
                    with c2:
                        if st.button("🗑️ Discard", key=f"discard_{meta_path.stem}"):
                            data["status"] = "discarded"
                            meta_path.write_text(
                                json.dumps(data, indent=2, ensure_ascii=False),
                                encoding="utf-8",
                            )
                            st.rerun()

    st.divider()
    st.subheader("🌐 Portal Application Kits (LinkedIn / Naukri / Lever / Indeed)")
    portal_apps = _load_json_items("portal_apps")
    if not portal_apps:
        st.info(
            "No portal application kits queued yet. When the agent finds jobs without "
            "direct HR emails, it prepares a ready-to-paste cover note and tracker here."
        )
    else:
        quick_profile = (
            f"Name: {profile.get('name', '')}\n"
            f"Course & Branch: {profile.get('course', '')} in {profile.get('branch', '')} "
            f"({profile.get('graduation_year', '')})\n"
            f"CGPA: {profile.get('cgpa', '')}\n"
            f"Phone: {profile.get('phone', '')} | Email: {profile.get('email', '')}\n"
            f"GitHub: {profile.get('portfolio_or_github', '')}\n"
            f"LinkedIn: {profile.get('linkedin', '')}\n"
            f"Resume: {profile.get('resolved_resume_path', '')}"
        )
        for p_path, p_data in portal_apps:
            p_status = p_data.get("status", "ready")
            p_badge = {
                "ready": "🔵 Ready to Apply",
                "applied": "✅ Applied",
                "skipped": "⚪ Skipped",
            }.get(p_status, p_status)
            with st.expander(
                f"{p_badge} — {p_data.get('company')} | {p_data.get('role')} "
                f"(Fit: {p_data.get('fit_score', 'N/A')})",
                expanded=(p_status == "ready"),
            ):
                if p_data.get("key_requirements"):
                    st.markdown(f"**Key JD Requirements:** {p_data.get('key_requirements')}")
                st.markdown("**Tailored Cover Note / 'Why Hire Me?' (click copy icon):**")
                st.code(p_data.get("cover_note", ""), language="text")
                st.markdown("**Quick-Copy Candidate Details:**")
                st.code(quick_profile, language="text")

                b1, b2, b3 = st.columns([2, 1.5, 1.5])
                with b1:
                    if p_data.get("portal_url"):
                        st.link_button(
                            "🔗 Open Application Portal ↗",
                            p_data["portal_url"],
                            use_container_width=True,
                        )
                if p_status == "ready":
                    with b2:
                        if st.button(
                            "✅ Mark as Applied",
                            key=f"apply_{p_path.stem}",
                            type="primary",
                            use_container_width=True,
                        ):
                            p_data["status"] = "applied"
                            p_path.write_text(
                                json.dumps(p_data, indent=2, ensure_ascii=False),
                                encoding="utf-8",
                            )
                            st.rerun()
                    with b3:
                        if st.button(
                            "⏭️ Skip",
                            key=f"skip_{p_path.stem}",
                            use_container_width=True,
                        ):
                            p_data["status"] = "skipped"
                            p_path.write_text(
                                json.dumps(p_data, indent=2, ensure_ascii=False),
                                encoding="utf-8",
                            )
                            st.rerun()


if __name__ == "__main__":
    main()
