"""
Semantic Data Engine  (Fabric IQ equivalent)
=============================================
Models relationships between employees, roles, certifications, skill gaps,
readiness scores, and study plans.
No external service needed — pure Python logic over loaded JSON data.
"""
import json
from pathlib import Path
from dataclasses import dataclass, field

DATA_DIR = Path(__file__).parent.parent / "data"


# --------------------------------------------------------------------------- #
# Data loaders (cached in module-level dicts)
# --------------------------------------------------------------------------- #
_cache: dict = {}


def _load(filename: str) -> list | dict:
    if filename not in _cache:
        with open(DATA_DIR / filename, "r") as f:
            _cache[filename] = json.load(f)
    return _cache[filename]


def get_employees() -> list[dict]:
    return _load("employees.json")


def get_workloads() -> list[dict]:
    return _load("workload.json")


def get_certifications() -> dict:
    return _load("certifications.json")


def get_performance() -> list[dict]:
    return _load("performance.json")


# --------------------------------------------------------------------------- #
# Entity lookups
# --------------------------------------------------------------------------- #
def get_employee(employee_id: str) -> dict | None:
    return next((e for e in get_employees() if e["employee_id"] == employee_id), None)


def get_workload(employee_id: str) -> dict | None:
    return next((w for w in get_workloads() if w["employee_id"] == employee_id), None)


def get_certification(cert_id: str) -> dict | None:
    return next(
        (c for c in get_certifications()["certifications"] if c["id"] == cert_id), None
    )


def get_employee_performance(employee_id: str) -> list[dict]:
    return [p for p in get_performance() if p.get("employee_id") == employee_id]


# --------------------------------------------------------------------------- #
# Skill gap analysis
# --------------------------------------------------------------------------- #
def compute_skill_gap(employee_id: str) -> dict:
    """
    Compare the skills an employee has demonstrated vs. what their
    target certification requires.
    """
    emp = get_employee(employee_id)
    if not emp:
        return {}

    target_cert_id = emp.get("target_certification")
    target_cert = get_certification(target_cert_id) if target_cert_id else None

    # Skills from already-passed certifications
    owned_skills: set = set()
    perf_records = get_employee_performance(employee_id)
    for rec in perf_records:
        if rec.get("exam_outcome") == "Pass":
            c = get_certification(rec["certification"])
            if c:
                owned_skills.update(c.get("skills", []))

    required_skills = set(target_cert.get("skills", [])) if target_cert else set()
    gap = required_skills - owned_skills
    weak_topics: set = set()
    for rec in perf_records:
        weak_topics.update(rec.get("weak_topics", []))

    return {
        "employee_id": employee_id,
        "role": emp.get("role"),
        "target_certification": target_cert_id,
        "required_skills": sorted(required_skills),
        "owned_skills": sorted(owned_skills),
        "skill_gap": sorted(gap),
        "weak_topics": sorted(weak_topics),
        "gap_count": len(gap),
    }


# --------------------------------------------------------------------------- #
# Readiness score
# --------------------------------------------------------------------------- #
def compute_readiness_score(employee_id: str) -> dict:
    """
    Readiness Index = (practice_score × 0.6) + (hours_ratio × 40)
    Interpretation:  >70 → High, 55-70 → Moderate, <55 → Low
    """
    emp = get_employee(employee_id)
    if not emp:
        return {"score": 0, "level": "Unknown", "employee_id": employee_id}

    target = emp.get("target_certification")
    cert = get_certification(target) if target else None
    rec_hours = cert.get("recommended_hours", 20) if cert else 20

    perf_records = [
        p for p in get_employee_performance(employee_id)
        if p.get("certification") == target
    ]

    if perf_records:
        latest = perf_records[-1]
        practice_score = latest.get("practice_score_avg", 50)
        hours_studied = latest.get("hours_studied", 0)
    else:
        practice_score = 50
        hours_studied = 0

    hours_ratio = min(hours_studied / rec_hours, 1.0)
    score = (practice_score * 0.6) + (hours_ratio * 40)
    score = round(score, 1)

    if score >= 70:
        level = "High"
        recommendation = "Ready to schedule exam."
    elif score >= 55:
        level = "Moderate"
        recommendation = "Continue studying. Aim for 75% practice score."
    else:
        level = "Low"
        recommendation = "Significant preparation needed before exam."

    return {
        "employee_id": employee_id,
        "target_certification": target,
        "practice_score": practice_score,
        "hours_studied": hours_studied,
        "recommended_hours": rec_hours,
        "readiness_score": score,
        "readiness_level": level,
        "recommendation": recommendation,
    }


# --------------------------------------------------------------------------- #
# Workload risk assessment  (Work IQ equivalent)
# --------------------------------------------------------------------------- #
def compute_workload_risk(employee_id: str) -> dict:
    wl = get_workload(employee_id)
    if not wl:
        return {"risk": "Unknown", "available_hours": 0}

    meeting_hrs = wl.get("meeting_hours_per_week", 0)
    focus_hrs = wl.get("focus_hours_per_week", 0)
    on_call = wl.get("on_call", False)
    sprint = wl.get("sprint_active", False)
    days = wl.get("days_available_per_week", 5)

    # Available study hours per week formula from workload report
    admin_hrs = 5
    available = max(0, (40 - meeting_hrs - admin_hrs) * 0.15)
    available = round(available, 1)

    # Risk classification
    if meeting_hrs > 22 or (on_call and sprint) or focus_hrs < 8 or days < 3:
        risk = "High"
        advice = "Defer exam target or significantly reduce study expectations."
    elif meeting_hrs > 18 or sprint or focus_hrs < 15 or days <= 4:
        risk = "Moderate"
        advice = "Reduce daily study target by 30% during sprint/busy periods."
    else:
        risk = "Low"
        advice = "Good conditions for focused study."

    burnout_risk = "Yes" if (meeting_hrs > 22 and (on_call or sprint)) else "No"

    return {
        "employee_id": employee_id,
        "meeting_hours_per_week": meeting_hrs,
        "focus_hours_per_week": focus_hrs,
        "on_call": on_call,
        "sprint_active": sprint,
        "available_study_hours_per_week": available,
        "preferred_slot": wl.get("preferred_learning_slot", "Morning"),
        "workload_risk": risk,
        "burnout_risk": burnout_risk,
        "advice": advice,
    }


# --------------------------------------------------------------------------- #
# Team-level summary (Manager Insights)
# --------------------------------------------------------------------------- #
def compute_team_summary(team_id: str) -> dict:
    employees = [e for e in get_employees() if e.get("team") == team_id]
    if not employees:
        return {"team_id": team_id, "error": "Team not found"}

    readiness_list = [compute_readiness_score(e["employee_id"]) for e in employees]
    risk_list = [compute_workload_risk(e["employee_id"]) for e in employees]

    high_risk_employees = [
        r["employee_id"] for r in risk_list if r.get("workload_risk") == "High"
    ]
    avg_readiness = round(
        sum(r["readiness_score"] for r in readiness_list) / len(readiness_list), 1
    )

    cert_targets = list({e.get("target_certification") for e in employees if e.get("target_certification")})

    # Pass rates from performance data
    emp_ids = {e["employee_id"] for e in employees}
    perf_records = [p for p in get_performance() if p.get("employee_id") in emp_ids]
    if perf_records:
        passed = sum(1 for p in perf_records if p.get("exam_outcome") == "Pass")
        pass_rate = round(passed / len(perf_records) * 100, 1)
    else:
        pass_rate = 0.0

    return {
        "team_id": team_id,
        "employee_count": len(employees),
        "average_readiness_score": avg_readiness,
        "pass_rate_percent": pass_rate,
        "certification_targets": cert_targets,
        "high_workload_risk_employees": high_risk_employees,
        "risk_level": "High" if len(high_risk_employees) > len(employees) / 2 else "Low",
        "individual_readiness": readiness_list,
        "individual_workload": risk_list,
    }


# --------------------------------------------------------------------------- #
# Career path recommendation
# --------------------------------------------------------------------------- #
def get_career_path(role: str, current_cert: str | None = None) -> dict:
    paths = get_certifications().get("career_paths", {})
    path = paths.get(role, [])

    if not path:
        return {"role": role, "path": [], "next_step": None}

    if current_cert and current_cert in path:
        idx = path.index(current_cert)
        next_step = path[idx + 1] if idx + 1 < len(path) else None
        completed = path[: idx + 1]
        remaining = path[idx + 1 :]
    else:
        next_step = path[0] if path else None
        completed = []
        remaining = path

    cert_details = {c: get_certification(c) for c in path if get_certification(c)}

    return {
        "role": role,
        "full_path": path,
        "completed": completed,
        "remaining": remaining,
        "next_step": next_step,
        "cert_details": cert_details,
    }