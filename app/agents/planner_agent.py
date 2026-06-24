"""
Study Planner Agent
====================
Converts learning content into a practical, capacity-aware study schedule.
Uses Fabric IQ semantic layer (semantic_engine) + Work IQ (workload data).
"""
import math
from .base_agent import BaseAgent, AgentStep, AgentResult
from ..rag.semantic_engine import (
    get_employee, get_certification, compute_skill_gap,
    compute_workload_risk, compute_readiness_score
)
from ..rag.vector_store import build_context
from ..llm_connector import call_llm


class StudyPlannerAgent(BaseAgent):
    name = "Study Planner"

    def run(self, employee_id: str, target_cert: str | None = None) -> AgentResult:
        emp = get_employee(employee_id)
        if not emp:
            return AgentResult(
                agent_name=self.name,
                input_summary=f"Employee {employee_id}",
                steps=[],
                final_output="Employee not found.",
                success=False,
                error="Invalid employee_id",
            )

        target = target_cert or emp.get("target_certification", "AZ-204")
        context = {
            "employee": emp,
            "target_cert": target,
            "cert": get_certification(target),
            "skill_gap": compute_skill_gap(employee_id),
            "workload": compute_workload_risk(employee_id),
            "readiness": compute_readiness_score(employee_id),
        }

        steps, final = self._reason(context)
        return AgentResult(
            agent_name=self.name,
            input_summary=f"{emp['name']} → {target} study plan",
            steps=steps,
            final_output=final,
            metadata={
                "workload_risk": context["workload"]["workload_risk"],
                "available_hours_per_week": context["workload"]["available_study_hours_per_week"],
                "readiness_score": context["readiness"]["readiness_score"],
            },
        )

    def _plan(self, ctx: dict) -> AgentStep:
        wl = ctx["workload"]
        cert = ctx["cert"] or {}
        thought = (
            f"Employee has {wl['available_study_hours_per_week']} available study hours/week. "
            f"Workload risk: {wl['workload_risk']}. "
            f"Target cert recommended hours: {cert.get('recommended_hours', 20)}. "
            f"Will compute realistic week count and daily targets."
        )
        available = wl["available_study_hours_per_week"]
        rec = cert.get("recommended_hours", 20)
        if available > 0:
            weeks_needed = math.ceil(rec / available)
        else:
            weeks_needed = 12  # high-risk fallback

        output = (
            f"Plan: {weeks_needed} weeks | "
            f"{available} h/week | "
            f"Slot: {wl['preferred_slot']} | "
            f"Risk: {wl['workload_risk']}"
        )
        ctx["weeks_needed"] = weeks_needed
        return AgentStep(role="Planner", thought=thought, output=output)

    def _execute(self, plan: AgentStep, ctx: dict) -> AgentStep:
        emp = ctx["employee"]
        target = ctx["target_cert"]
        cert = ctx["cert"] or {}
        wl = ctx["workload"]
        gap = ctx["skill_gap"]
        readiness = ctx["readiness"]
        weeks = ctx.get("weeks_needed", 6)

        query = f"{target} study schedule week plan milestones daily"
        kb_context = build_context(query, top_k=2)

        current_score = readiness["practice_score"]
        hrs_done = readiness["hours_studied"]
        hrs_remaining = max(0, cert.get("recommended_hours", 20) - hrs_done)

        prompt = f"""
You are a Study Plan Generator for enterprise certification programmes.
Create a PRACTICAL, CAPACITY-AWARE study schedule.

EMPLOYEE: {emp['name']} | Role: {emp['role']}
CERTIFICATION: {target} — {cert.get('name', '')}
RECOMMENDED HOURS: {cert.get('recommended_hours', 20)} | Hours Already Done: {hrs_done}
HOURS REMAINING: {hrs_remaining}
AVAILABLE STUDY HOURS/WEEK: {wl['available_study_hours_per_week']}
WORKLOAD RISK: {wl['workload_risk']}
PREFERRED SLOT: {wl['preferred_slot']}
ON-CALL: {wl['on_call']} | SPRINT ACTIVE: {wl['sprint_active']}
SKILL GAPS: {', '.join(gap.get('skill_gap', [])) or 'None'}
CURRENT PRACTICE SCORE: {current_score}%

{kb_context}

Generate a {weeks}-week study plan with:
- Week-by-week milestones
- Daily hour targets (adjusted for workload)
- Sprint/on-call week adjustments
- Practice test checkpoints
- Recommended study slot timing
- Estimated exam-ready date

Be realistic about capacity. Cite the workload insights where relevant.
"""
        response = call_llm(prompt, system="You are a capacity-aware study plan generator. Produce realistic schedules.")
        return AgentStep(role="Executor", thought=f"Generated {weeks}-week plan for {target}", output=response)

    def _critique(self, execution: AgentStep, ctx: dict) -> AgentStep:
        output = execution.output
        wl = ctx["workload"]

        issues = []
        if len(output) < 150:
            issues.append("Plan too brief")
        if wl["workload_risk"] == "High" and "burnout" not in output.lower() and "reduce" not in output.lower():
            issues.append("High workload risk not addressed in plan")

        if issues:
            return AgentStep(role="Critic", thought=f"Issues: {issues}", output=f"[RETRY] {output}")

        footer = (
            f"\n\n---\n"
            f"CAPACITY CHECK: {wl['available_study_hours_per_week']} h/week available | "
            f"Workload Risk: {wl['workload_risk']} | "
            f"Preferred Slot: {wl['preferred_slot']}\n"
            f"SOURCE: Workload Insights Report (Synthetic)"
        )
        return AgentStep(role="Critic", thought="Plan validated. Capacity footer appended.", output=output + footer)