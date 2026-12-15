"""CrewAI agents, tasks, and crew assembly for the Job Hunter agent."""

from __future__ import annotations

import json
from typing import Any

from crewai import Agent, Crew, Process, Task

from src.config import get_llm
from src.tools import (
    fetch_job_details_tool,
    save_portal_application_tool,
    search_jobs_tool,
    send_hr_email_tool,
)


def build_job_hunter_crew(
    profile: dict[str, Any],
    search_query: str,
    max_jobs: int = 5,
) -> Crew:
    """Create a 3-agent CrewAI pipeline: search -> analyze JD -> draft/send HR email."""
    llm = get_llm()
    profile_json = json.dumps(profile, indent=2, ensure_ascii=False)

    job_researcher = Agent(
        role="Fresher IT Job Researcher",
        goal=(
            "Find genuine entry-level / fresher IT job postings matching the candidate's "
            "profile, prioritizing listings that include direct HR or recruiter emails."
        ),
        backstory=(
            "You are an expert technical recruiter and job-market researcher who knows "
            "how to craft effective search queries to uncover fresher software/IT roles "
            "and direct hiring posts."
        ),
        tools=[search_jobs_tool],
        llm=llm,
        verbose=True,
    )

    jd_analyst = Agent(
        role="Job Description & Fit Analyst",
        goal=(
            "Read each job posting's full description, evaluate how well it matches the "
            "candidate's course, branch, and skills, and extract any HR/recruiter email."
        ),
        backstory=(
            "You carefully read job descriptions (JDs) to verify fresher eligibility, "
            "required tech stack, and contact details so the candidate only applies "
            "to relevant roles."
        ),
        tools=[fetch_job_details_tool],
        llm=llm,
        verbose=True,
    )

    outreach_specialist = Agent(
        role="Senior Technical Career Coach & HR Outreach Specialist",
        goal=(
            "Craft compelling, interviewer-ready application emails and cover notes "
            "that immediately prove the candidate's fit for the specific JD, then "
            "deliver them via `send_hr_email` or save a Portal Application Kit."
        ),
        backstory=(
            "You are a former Big Tech technical recruiter and career coach who knows "
            "what makes hiring managers and interviewers reply in 10 seconds: a sharp, "
            "specific subject line, a personalized opening hook tied to the company's "
            "tech stack, scannable bullet highlights of real projects & academics, and "
            "a confident, polite call to action—zero fluff or generic templates."
        ),
        tools=[send_hr_email_tool, save_portal_application_tool],
        llm=llm,
        verbose=True,
    )

    search_task = Task(
        description=(
            f"Candidate Profile:\n{profile_json}\n\n"
            f"Search Query Hint: {search_query}\n\n"
            f"Use the `search_jobs` tool to find up to {max_jobs} promising fresher IT "
            "job postings. You may run 1-2 targeted searches (for example, including "
            "terms like 'fresher', 'entry level', or 'apply email' / 'hr@' / 'careers@'). "
            "Return a clean list of the top candidate URLs with their titles and snippets."
        ),
        expected_output=(
            "A structured list of up to "
            f"{max_jobs} relevant fresher IT job URLs with title and brief reason."
        ),
        agent=job_researcher,
    )

    analyze_task = Task(
        description=(
            f"Candidate Profile:\n{profile_json}\n\n"
            "For each job URL found by the Job Researcher, call `fetch_job_details` to "
            "read the job description (JD) and extract any HR/recruiter emails.\n"
            "For each posting, determine:\n"
            "1. Company Name & Role Title\n"
            "2. Fresher Eligibility & Skill Match against the candidate profile\n"
            "3. Extracted HR/Recruiter Email (or 'None found' if only a portal link exists)\n"
            "4. Key JD requirements to highlight in the application email."
        ),
        expected_output=(
            "Detailed JD analysis for each job listing, including fit score, key "
            "requirements, HR email (if found), and application URL."
        ),
        agent=jd_analyst,
        context=[search_task],
    )

    outreach_task = Task(
        description=(
            f"Candidate Profile:\n{profile_json}\n\n"
            "Review the analyzed jobs:\n"
            "- For every well-matched job where a valid HR/recruiter email was found, "
            "write an **engaging, interviewer-ready application email** (130–180 words, "
            "crisp and scannable) following this structure:\n"
            "  1. **Subject Line:** `Application: <Role> — <Name> | <Course> <Branch> (<Grad Year>) | <Top 2-3 JD Skills>`\n"
            "  2. **Opening Hook (2 lines):** Reference the exact role and company, and "
            "state why the candidate's hands-on background fits their team (avoid generic "
            "'I am writing to apply' openings).\n"
            "  3. **Why I'm a Strong Fit (3-4 bullet points):**\n"
            "     • Education: <Course> in <Branch> (<Graduation Year>), CGPA: <CGPA>\n"
            "     • Relevant Stack: highlight the exact skills from the JD\n"
            "     • Project Impact: summarize concrete engineering work from `projects_summary`\n"
            "  4. **Closing & CTA:** Polite request for an introductory call / technical "
            "interview, mention that the resume is attached, and include Phone, Email, "
            "GitHub, and LinkedIn.\n"
            "  Then call `send_hr_email` with `recipient_email`, `subject`, and `body`.\n"
            "- Do NOT fabricate or guess HR email addresses. If no HR email was found "
            "for a job (e.g., LinkedIn, Naukri, Lever, Indeed portal links), call "
            "`save_portal_application` with `company`, `role`, `portal_url`, "
            "`fit_score`, `cover_note` (a crisp, compelling 3-4 sentence 'Why should we "
            "hire you?' pitch tailored to that JD, highlighting degree, branch, projects, "
            "and stack), and `key_requirements`."
        ),
        expected_output=(
            "A final summary report listing: (1) emails drafted/sent/declined via "
            "`send_hr_email`, and (2) portal application kits saved via "
            "`save_portal_application` with their direct application URLs."
        ),
        agent=outreach_specialist,
        context=[analyze_task],
    )

    return Crew(
        agents=[job_researcher, jd_analyst, outreach_specialist],
        tasks=[search_task, analyze_task, outreach_task],
        process=Process.sequential,
        verbose=True,
    )
