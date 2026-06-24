"""
FastAPI Routes
==============
REST API endpoints for CertPilot.
Acts as the Hosted Agent deployment endpoint (production deployment story).
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from ..agents.orchestrator import CertPilotOrchestrator
from ..rag.vector_store import build_knowledge_base, get_kb_status
from ..rag.semantic_engine import (
    get_employees, get_certifications, compute_readiness_score,
    compute_workload_risk, compute_team_summary
)
from ..llm_connector import check_ollama_status

router = APIRouter()
orchestrator = CertPilotOrchestrator()


# ------------------------------------------------------------------ #
# System
# ------------------------------------------------------------------ #

@router.get("/health")
def health():
    return {"status": "ok", "service": "CertPilot AI"}


@router.get("/system/status")
def system_status():
    ollama = check_ollama_status()
    kb = get_kb_status()
    return {
        "ollama": ollama,
        "knowledge_base": kb,
        "agents": [
            "Learning Path Curator",
            "Study Planner",
            "Engagement Agent",
            "Assessment Agent",
            "Manager Insights Agent",
            "Career Growth Agent",
        ],
    }


@router.post("/system/build-kb")
def build_kb(force: bool = False):
    count = build_knowledge_base(force_rebuild=force)
    return {"message": f"Knowledge base built with {count} chunks"}


# ------------------------------------------------------------------ #
# Data endpoints
# ------------------------------------------------------------------ #

@router.get("/employees")
def list_employees():
    return get_employees()


@router.get("/certifications")
def list_certs():
    return get_certifications()


@router.get("/employees/{employee_id}/readiness")
def employee_readiness(employee_id: str):
    return compute_readiness_score(employee_id)


@router.get("/employees/{employee_id}/workload")
def employee_workload(employee_id: str):
    return compute_workload_risk(employee_id)


@router.get("/teams/{team_id}/summary")
def team_summary(team_id: str):
    return compute_team_summary(team_id)


# ------------------------------------------------------------------ #
# Agent endpoints
# ------------------------------------------------------------------ #

class LearningPathRequest(BaseModel):
    employee_id: str
    target_cert: Optional[str] = None


@router.post("/agent/learning-path")
def learning_path(req: LearningPathRequest):
    result = orchestrator.get_learning_path(req.employee_id, req.target_cert)
    return {
        "agent": result.agent_name,
        "input": result.input_summary,
        "output": result.final_output,
        "metadata": result.metadata,
        "reasoning_trace": result.reasoning_trace(),
        "success": result.success,
    }


@router.post("/agent/study-plan")
def study_plan(req: LearningPathRequest):
    result = orchestrator.get_study_plan(req.employee_id, req.target_cert)
    return {
        "agent": result.agent_name,
        "input": result.input_summary,
        "output": result.final_output,
        "metadata": result.metadata,
        "reasoning_trace": result.reasoning_trace(),
        "success": result.success,
    }


@router.post("/agent/engagement")
def engagement(req: LearningPathRequest):
    result = orchestrator.get_engagement_plan(req.employee_id)
    return {
        "agent": result.agent_name,
        "output": result.final_output,
        "metadata": result.metadata,
        "success": result.success,
    }


class AssessmentRequest(BaseModel):
    employee_id: str
    num_questions: int = 5


@router.post("/agent/assessment")
def assessment(req: AssessmentRequest):
    result = orchestrator.get_assessment(req.employee_id, req.num_questions)
    return {
        "agent": result.agent_name,
        "output": result.final_output,
        "metadata": result.metadata,
        "success": result.success,
    }


@router.get("/agent/career/{employee_id}")
def career_path(employee_id: str):
    result = orchestrator.get_career_path(employee_id)
    return {
        "agent": result.agent_name,
        "output": result.final_output,
        "metadata": result.metadata,
        "success": result.success,
    }


@router.get("/agent/manager/{team_id}")
def manager_insights(team_id: str):
    result = orchestrator.get_manager_insights(team_id)
    return {
        "agent": result.agent_name,
        "output": result.final_output,
        "metadata": result.metadata,
        "success": result.success,
    }


# ------------------------------------------------------------------ #
# Full workflow
# ------------------------------------------------------------------ #

@router.post("/workflow/learner")
def learner_workflow(req: LearningPathRequest):
    results = orchestrator.full_learner_workflow(req.employee_id, req.target_cert)
    return {
        "employee_id": req.employee_id,
        "workflow_outcome": results["workflow_outcome"],
        "agents": {
            k: {
                "output": v.final_output if hasattr(v, "final_output") else str(v),
                "metadata": v.metadata if hasattr(v, "metadata") else {},
            }
            for k, v in results.items()
            if k != "workflow_outcome"
        },
    }


@router.get("/workflow/manager/{team_id}")
def manager_workflow(team_id: str):
    results = orchestrator.full_manager_workflow(team_id)
    return {
        "team_id": team_id,
        "output": results["insights"].final_output,
        "metadata": results["insights"].metadata,
    }