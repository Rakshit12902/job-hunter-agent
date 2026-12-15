# Job Hunter Agent (CrewAI + Python)

A free, local-first multi-agent job-hunting assistant built with **CrewAI**. It:
1. **Searches** the web for fresher IT roles matching your profile.
2. **Reads each Job Description (JD)**, checks fresher eligibility/skill fit, and extracts any HR/recruiter email addresses.
3. **Drafts tailored HR emails** containing your **name, course, branch, graduation year, skills, and resume attachment**, then asks for **your approval in the terminal** before sending via **Gmail SMTP**.

## Project Structure

- `candidate_profile.json` — Your details (`name`, `course`, `branch`, `skills`, `resume_path`, etc.).
- `.env.example` — Template for your free LLM key (Gemini or local Ollama) and Gmail App Password.
- `src/config.py` — Loads `.env` and `candidate_profile.json`.
- `src/tools.py` — `search_jobs` (DuckDuckGo), `fetch_job_details` (BeautifulSoup JD + email extractor), and `send_hr_email` (drafts + terminal approval + Gmail SMTP).
- `src/crew.py` — 3-agent CrewAI pipeline (`Job Researcher` -> `JD Analyst` -> `Outreach Specialist`).
- `src/main.py` — CLI entry point.

## Setup

1. **Create your `.env` file** from `.env.example`:
   ```powershell
   copy .env.example .env
   ```
   - **LLM (Free)**:
     - **Option 1 (Recommended)**: Get a free `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) and keep `MODEL=gemini/gemini-3.5-flash-lite`.
     - **Option 2 (100% Local)**: Install [Ollama](https://ollama.com/), run `ollama pull llama3.2`, and set `MODEL=ollama/llama3.2` in `.env`.
   - **Gmail SMTP**:
     - Enable 2-Step Verification on your Google Account and create a 16-character **App Password**.
     - Set `GMAIL_SENDER_EMAIL` and `GMAIL_APP_PASSWORD` in `.env`.

2. **Update `candidate_profile.json`** with your real details and point `resume_path` to your PDF resume (e.g., `my_resume.pdf` placed in the project folder).

## Run

Dry-run first (saves drafts to `drafts/` without sending emails):
```powershell
.\.venv\Scripts\python.exe -m src.main --dry-run
```

Interactive mode (asks `[y/N]` before sending each HR email):
```powershell
.\.venv\Scripts\python.exe -m src.main --query "Python Developer Fresher Bengaluru hr@" --max-jobs 5
```
