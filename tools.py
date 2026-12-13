"""Career data and the tools the agent can call.

Every tool is a plain Python function. The type hints and the docstring
are what LangChain turns into the tool schema for the model.
"""
import os
import re

from langchain.tools import ToolRuntime

from memory import Context

# ---------------------------------------------------------------------------
# Career data
# ---------------------------------------------------------------------------
CAREERS = {
    "Software Engineer": {
        "skills": ["programming", "problem solving", "mathematics", "databases", "teamwork"],
        "interests": ["technology", "building things"],
        "degree": "BS Computer Science / Software Engineering",
        "courses": ["Data Structures", "Algorithms", "Software Engineering", "Operating Systems"],
    },
    "Data Scientist": {
        "skills": ["python", "statistics", "mathematics", "databases", "critical thinking"],
        "interests": ["data", "technology", "research"],
        "degree": "BS Computer Science / Data Science / Statistics",
        "courses": ["Probability and Statistics", "Machine Learning", "Data Mining", "Databases"],
    },
    "AI Engineer": {
        "skills": ["python", "programming", "mathematics", "problem solving", "research"],
        "interests": ["technology", "data", "research"],
        "degree": "BS Computer Science / Artificial Intelligence",
        "courses": ["Artificial Intelligence", "Machine Learning", "Linear Algebra", "Deep Learning"],
    },
    "Cybersecurity Analyst": {
        "skills": ["networking", "programming", "problem solving", "attention to detail", "critical thinking"],
        "interests": ["technology", "security"],
        "degree": "BS Computer Science / Cyber Security",
        "courses": ["Computer Networks", "Information Security", "Operating Systems", "Ethical Hacking"],
    },
    "Web Developer": {
        "skills": ["web development", "programming", "design", "problem solving", "creativity"],
        "interests": ["technology", "art", "building things"],
        "degree": "BS Computer Science / Software Engineering",
        "courses": ["Web Engineering", "Databases", "Human Computer Interaction"],
    },
    "Doctor": {
        "skills": ["biology", "chemistry", "empathy", "communication", "attention to detail"],
        "interests": ["healthcare", "helping people", "science"],
        "degree": "MBBS",
        "courses": ["Anatomy", "Physiology", "Biochemistry", "Pathology"],
    },
    "Civil Engineer": {
        "skills": ["mathematics", "physics", "drawing", "problem solving", "teamwork"],
        "interests": ["construction", "building things"],
        "degree": "BSc Civil Engineering",
        "courses": ["Structural Analysis", "Surveying", "Fluid Mechanics", "Construction Management"],
    },
    "Electrical Engineer": {
        "skills": ["mathematics", "physics", "problem solving", "programming", "attention to detail"],
        "interests": ["electronics", "technology", "building things"],
        "degree": "BSc Electrical Engineering",
        "courses": ["Circuit Analysis", "Digital Logic", "Power Systems", "Signals and Systems"],
    },
    "Accountant": {
        "skills": ["accounting", "mathematics", "attention to detail", "excel", "communication"],
        "interests": ["finance", "business"],
        "degree": "BCom / ACCA / CA",
        "courses": ["Financial Accounting", "Taxation", "Auditing", "Cost Accounting"],
    },
    "Business Analyst": {
        "skills": ["excel", "critical thinking", "communication", "statistics", "problem solving"],
        "interests": ["business", "data", "finance"],
        "degree": "BBA / BS Management / BS Information Systems",
        "courses": ["Business Analytics", "Management", "Databases", "Project Management"],
    },
    "Digital Marketer": {
        "skills": ["marketing", "writing", "creativity", "communication", "excel"],
        "interests": ["business", "media", "art"],
        "degree": "BBA (Marketing) / Mass Communication",
        "courses": ["Marketing Management", "Consumer Behavior", "Social Media Marketing", "Branding"],
    },
    "Teacher / Lecturer": {
        "skills": ["communication", "public speaking", "empathy", "leadership", "research"],
        "interests": ["teaching", "helping people"],
        "degree": "BEd / MS or MPhil in your subject",
        "courses": ["Teaching Methods", "Educational Psychology", "Curriculum Design"],
    },
    "Graphic Designer": {
        "skills": ["design", "creativity", "drawing", "attention to detail", "communication"],
        "interests": ["art", "media"],
        "degree": "BDes / BFA / Visual Communication",
        "courses": ["Visual Design", "Typography", "Digital Illustration", "Branding"],
    },
    "Lawyer": {
        "skills": ["writing", "public speaking", "critical thinking", "research", "negotiation"],
        "interests": ["law", "helping people"],
        "degree": "LLB",
        "courses": ["Constitutional Law", "Criminal Law", "Contract Law", "Legal Writing"],
    },
    "Journalist": {
        "skills": ["writing", "research", "communication", "critical thinking", "public speaking"],
        "interests": ["media", "writing", "helping people"],
        "degree": "BS Mass Communication / Journalism",
        "courses": ["News Writing", "Media Ethics", "Broadcast Journalism", "Reporting"],
    },
}

# Reports are saved here (created only when needed).
REPORTS_DIR = "reports"


def _clean(items: list[str]) -> list[str]:
    """Lowercase and strip a list of words so matching is not case-sensitive."""
    return [i.strip().lower() for i in items if i and i.strip()]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def list_known_options() -> str:
    """List every skill and interest the system knows about. Call this before
    matching, so the student's words can be mapped to names in this list."""
    skills, interests = set(), set()
    for c in CAREERS.values():
        skills.update(c["skills"])
        interests.update(c["interests"])
    return (
        "Known skills: " + ", ".join(sorted(skills)) + "\n"
        "Known interests: " + ", ".join(sorted(interests))
    )


def rank_careers(skills: list[str], interests: list[str]) -> str:
    """Plain scoring function (no model involved). Score is out of 100:
    70 for skills, 30 for interests."""
    skills, interests = _clean(skills), _clean(interests)
    results = []
    for name, c in CAREERS.items():
        matched_skills = [s for s in c["skills"] if s in skills]
        matched_interests = [i for i in c["interests"] if i in interests]
        skill_part = 70 * len(matched_skills) / len(c["skills"])
        interest_part = 30 * len(matched_interests) / len(c["interests"])
        score = round(skill_part + interest_part)
        if score > 0:
            results.append((score, name, matched_skills, matched_interests))

    if not results:
        return "No career matched. Ask the student for more skills or interests."

    results.sort(reverse=True)
    lines = []
    for rank, (score, name, ms, mi) in enumerate(results[:5], start=1):
        lines.append(
            f"{rank}. {name} - {score}/100 | matched skills: {', '.join(ms) or 'none'} "
            f"| matched interests: {', '.join(mi) or 'none'}"
        )
    return "\n".join(lines)


def _remember(runtime: ToolRuntime[Context], key: str, new_items: list[str]) -> None:
    """Add items to a saved list (skills or interests) without losing old ones."""
    namespace = ("memories", runtime.context.user_id)
    old = runtime.store.get(namespace, key)
    items = [i.strip() for i in old.value["fact"].split(",")] if old else []
    items += [i for i in _clean(new_items) if i not in items]
    if items:
        runtime.store.put(namespace, key, {"fact": ", ".join(items)})


def match_careers(skills: list[str], interests: list[str], runtime: ToolRuntime[Context]) -> str:
    """Score every career against the student's skills and interests and
    return the top 5. Use names from list_known_options. Score is out of 100
    (70 for skills, 30 for interests). Also saves the skills and interests
    to the student's memory."""
    # Saved by code, not by the model, so it never gets forgotten.
    _remember(runtime, "skills", skills)
    _remember(runtime, "interests", interests)
    return rank_careers(skills, interests)


def get_career_details(career: str) -> str:
    """Get the required skills, interests, degree and key courses for one career."""
    for name, c in CAREERS.items():
        if name.lower() == career.strip().lower():
            return (
                f"{name}\n"
                f"Degree: {c['degree']}\n"
                f"Required skills: {', '.join(c['skills'])}\n"
                f"Interests: {', '.join(c['interests'])}\n"
                f"Key courses: {', '.join(c['courses'])}"
            )
    return f"Career '{career}' not found. Available careers: {', '.join(CAREERS)}"


def get_skill_gap(career: str, skills: list[str]) -> str:
    """List which required skills of a career the student already has and
    which ones are still missing."""
    skills = _clean(skills)
    for name, c in CAREERS.items():
        if name.lower() == career.strip().lower():
            have = [s for s in c["skills"] if s in skills]
            missing = [s for s in c["skills"] if s not in skills]
            return (
                f"{name}\n"
                f"Already has: {', '.join(have) or 'none'}\n"
                f"Still needs: {', '.join(missing) or 'nothing, all skills covered'}"
            )
    return f"Career '{career}' not found. Available careers: {', '.join(CAREERS)}"


def save_report(filename: str, content: str) -> str:
    """Save a text report to a file. Only call this when the student
    explicitly asks to save a report."""
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", filename.rsplit(".", 1)[0]) or "report"
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, safe + ".txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Report saved to {path}"


tools = [list_known_options, match_careers, get_career_details, get_skill_gap, save_report]
