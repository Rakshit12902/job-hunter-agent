"""CLI entry point for the CrewAI Job Hunter Agent."""

from __future__ import annotations

import argparse
import os
import sys

from src.config import load_candidate_profile
from src.crew import build_job_hunter_crew


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CrewAI Job Hunter Agent: search fresher IT jobs, read JDs, and email HR."
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Custom job search query (defaults to target_roles + location from profile).",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=5,
        help="Maximum number of job postings to research (default: 5).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Path to candidate_profile.json (default: project root candidate_profile.json).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Draft emails and save to drafts/ without prompting to send via Gmail.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        os.environ["DRY_RUN"] = "true"

    profile = load_candidate_profile(args.profile)

    if args.query.strip():
        search_query = args.query.strip()
    else:
        roles = profile.get("target_roles") or ["Software Engineer Fresher"]
        location = profile.get("location", "")
        search_query = f"{roles[0]} {location} apply email".strip()

    print(f"Candidate : {profile.get('name')} ({profile.get('course')} - {profile.get('branch')})")
    print(f"Resume    : {profile.get('resolved_resume_path') or 'Not configured'}")
    print(f"Query     : {search_query}")
    print(f"Dry Run   : {os.getenv('DRY_RUN', 'false')}")
    print("-" * 70)

    crew = build_job_hunter_crew(
        profile=profile,
        search_query=search_query,
        max_jobs=args.max_jobs,
    )
    result = crew.kickoff()

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
