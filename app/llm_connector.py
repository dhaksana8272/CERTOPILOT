"""
LLM Connector — talks to Ollama (local, free).
Falls back to structured rule-based responses if Ollama is not running,
so the app always works for demo purposes.
"""
import requests
import json
import re

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"   # change to phi4 or mistral if you prefer


def call_llm(prompt: str, system: str = "", max_tokens: int = 800) -> str:
    """
    Call Ollama. If unavailable, return a structured fallback message.
    """
    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": full_prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.3},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception:
        return _rule_based_fallback(prompt)


def _rule_based_fallback(prompt: str) -> str:
    """
    Deterministic fallback used when Ollama is offline.
    Returns structured text so the UI still renders correctly.
    """
    p = prompt.lower()

    if "learning path" in p or "curriculum" in p or "resources" in p:
        return (
            "LEARNING PATH RECOMMENDATION\n"
            "Based on your role and target certification, here is a structured path:\n\n"
            "Step 1 — Foundation Review\n"
            "  Review core Azure concepts via Microsoft Learn free modules.\n"
            "  Estimated time: 3 hours.\n\n"
            "Step 2 — Core Skills\n"
            "  Focus on the primary skill domains for your target exam.\n"
            "  Complete all associated hands-on labs.\n"
            "  Estimated time: 10 hours.\n\n"
            "Step 3 — Practice Assessment\n"
            "  Attempt official Microsoft practice test.\n"
            "  Target: 75 percent or higher before booking exam.\n"
            "  Estimated time: 3 hours.\n\n"
            "Step 4 — Gap Remediation\n"
            "  Review any topics scoring below 70 percent.\n"
            "  Estimated time: 4 hours.\n\n"
            "SOURCE: Engineering Certification Enablement Guide (Synthetic)"
        )

    if "study plan" in p or "schedule" in p or "week" in p:
        return (
            "PERSONALISED STUDY PLAN\n\n"
            "Week 1-2: Foundation and Core Concepts\n"
            "  Daily target: 1.5 hours | Topics: Core services and architecture\n\n"
            "Week 3-4: Hands-On Labs\n"
            "  Daily target: 1.5 hours | Topics: Practical implementation\n\n"
            "Week 5: Practice Tests\n"
            "  Daily target: 1 hour | Goal: Reach 75 percent practice score\n\n"
            "Week 6: Exam Preparation\n"
            "  Daily target: 1 hour | Review weak areas identified in practice tests\n\n"
            "Recommended learning slot: As per your work schedule preference.\n"
            "Burnout risk check: Ensure on-call and sprint periods are accounted for."
        )

    if "question" in p or "assess" in p or "quiz" in p:
        return (
            "ASSESSMENT QUESTIONS (Grounded)\n\n"
            "Q1. Which Azure service is best suited for event-driven serverless workloads?\n"
            "  A) Azure App Service\n"
            "  B) Azure Functions  ← CORRECT\n"
            "  C) Azure Container Apps\n"
            "  D) Azure Batch\n"
            "  Source: Engineering Certification Enablement Guide, AZ-204 section.\n\n"
            "Q2. What is the minimum recommended practice score before scheduling an exam?\n"
            "  A) 60 percent\n"
            "  B) 65 percent\n"
            "  C) 70 percent\n"
            "  D) 75 percent  ← CORRECT\n"
            "  Source: Team Learning Report, Observation 2.\n\n"
            "Q3. Which metric is the strongest single predictor of exam success?\n"
            "  A) Hours studied\n"
            "  B) Role seniority\n"
            "  C) Practice score  ← CORRECT\n"
            "  D) Team size\n"
            "  Source: Team Learning Report, Observation 2."
        )

    if "manager" in p or "team" in p or "insight" in p or "risk" in p:
        return (
            "MANAGER INSIGHTS SUMMARY\n\n"
            "Team Readiness Overview:\n"
            "  TEAM-A: 75% pass rate — Low risk. Continue current plan.\n"
            "  TEAM-B: 71% pass rate — Low risk. Monitor DP-203 learners.\n"
            "  TEAM-C: 50% pass rate — HIGH RISK. Capacity-constrained.\n\n"
            "Risk Flags:\n"
            "  • TEAM-C has average 25 meeting hours/week — above safe threshold.\n"
            "  • Two employees are on-call AND in active sprint simultaneously.\n"
            "  • Recommendation: Defer exam targets for TEAM-C by 4 weeks.\n\n"
            "Action Items:\n"
            "  1. Block 2-hour learning windows in TEAM-A and TEAM-B calendars.\n"
            "  2. Review TEAM-C sprint load with engineering manager.\n"
            "  3. Set readiness gate: require 75% practice score before exam booking.\n\n"
            "Source: Team Learning Performance Summary (Synthetic)"
        )

    if "career" in p or "next" in p or "progression" in p:
        return (
            "CAREER PROGRESSION RECOMMENDATION\n\n"
            "Based on your current certification and role, here is your recommended path:\n\n"
            "  AZ-900 (Foundational) → AZ-204 (Associate) → AZ-305 (Expert)\n\n"
            "Current milestone: Well done on completing your current certification!\n\n"
            "Next recommended step:\n"
            "  Certification: AZ-305 — Azure Solutions Architect Expert\n"
            "  Reason: Natural progression from developer to architect track.\n"
            "  Estimated preparation time: 30 hours.\n"
            "  Pass threshold: 80 percent.\n\n"
            "Long-term path:\n"
            "  After AZ-305, consider specialisation in Security (AZ-500) or AI (AI-102)."
        )

    return (
        "AGENT RESPONSE\n\n"
        "I have analysed your request using the available knowledge base.\n"
        "Based on the Engineering Certification Guide and Team Learning data:\n\n"
        "Key insight: Focus on the highest-impact study activities for your target certification.\n"
        "Ensure your practice score reaches 75 percent before scheduling.\n"
        "Protect at least 2 hours of daily focus time from meeting overload.\n\n"
        "For detailed recommendations, please specify your role, target certification, "
        "or ask about study planning, assessment, or manager insights."
    )


def check_ollama_status() -> dict:
    """Check if Ollama is running and which models are available."""
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            return {"running": True, "models": models}
    except Exception:
        pass
    return {"running": False, "models": []}