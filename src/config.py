"""Configuration loader for environment variables and candidate profile."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from crewai import LLM
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def load_candidate_profile(profile_path: str | Path | None = None) -> dict[str, Any]:
    """Load the candidate's profile JSON and resolve the resume path."""
    path = Path(profile_path) if profile_path else PROJECT_ROOT / "candidate_profile.json"
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Candidate profile not found at {path}. "
            "Please create or update candidate_profile.json."
        )

    with path.open("r", encoding="utf-8") as f:
        profile: dict[str, Any] = json.load(f)

    resume_raw = profile.get("resume_path", "")
    if resume_raw:
        resume_path = Path(resume_raw)
        if not resume_path.is_absolute():
            resume_path = PROJECT_ROOT / resume_path
        profile["resolved_resume_path"] = str(resume_path)
    else:
        profile["resolved_resume_path"] = ""

    return profile


def get_llm() -> LLM:
    """Create the CrewAI LLM instance from environment variables."""
    model = os.getenv("MODEL", "gemini/gemini-3.5-flash-lite").strip()

    if model.startswith("gemini/") and not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError(
            "GEMINI_API_KEY is not set in .env. "
            "Get a free key from https://aistudio.google.com/apikey "
            "or switch MODEL=ollama/llama3.2 in .env for local execution."
        )

    kwargs: dict[str, Any] = {"model": model, "temperature": 0.2}
    if model.startswith("ollama/"):
        kwargs["base_url"] = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")

    return LLM(**kwargs)
