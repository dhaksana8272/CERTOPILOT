"""
Engagement Agent
================
Keeps the learner on track by adapting reminders and nudges to their
work context and focus patterns.  Work IQ equivalent.
"""
from .base_agent import BaseAgent, AgentStep, AgentResult
from ..rag.semantic_engine import get_employee, compute_workload_risk, compute_readiness_score
from ..rag.vector_store import build_context
from ..llm_connector import call_llm


class EngagementAgent(BaseAgent):
    name = "Engagement Agent"

    def run(self, employee_id: str) -> AgentResult:
        emp = get_employee(employee_id)
        if not emp:
            return AgentResult(
                agent_name=self.name,
                input_summary=employee_id,
                steps=[],
                final_output="Employee not found.",
                success=False,
                error="Invalid employee_id",
            )

        context = {
            "employee": emp,
            "workload": compute_workload_risk(employee_id),
            "readiness": compute_readiness_score(employee_id),
        }
        steps, final = self._reason(context)
        return AgentResult(
            agent_name=self.name,
            input_summary=f"Engagement plan for {emp['name']}",
            steps=steps,
            final_output=final,
            metadata={"workload_risk": context["workload"]["workload_risk"]},
        )

    def _plan(self, ctx: dict) -> AgentStep:
        wl = ctx["workload"]
        readiness = ctx["readiness"]
        thought = (
            f"Planning engagement strategy. "
            f"Slot: {wl['preferred_slot']}. Risk: {wl['workload_risk']}. "
            f"Readiness: {readiness['readiness_level']} ({readiness['readiness_score']}). "
            f"On-call: {wl['on_call']}. Sprint: {wl['sprint_active']}."
        )
        output = f"Engagement mode: {'Light-touch' if wl['workload_risk'] == 'High' else 'Active'} | Slot: {wl['preferred_slot']}"
        return AgentStep(role="Planner", thought=thought, output=output)

    def _execute(self, plan: AgentStep, ctx: dict) -> AgentStep:
        emp = ctx["employee"]
        wl = ctx["workload"]
        readiness = ctx["readiness"]

        kb_context = build_context("learning reminders focus time study schedule engagement", top_k=2)

        mode = "light-touch" if wl["workload_risk"] == "High" else "active"
        prompt = f"""
You are an Engagement Agent for enterprise learning.
Your job is to keep {emp['name']} motivated and on track — without overwhelming them.

WORK CONTEXT:
Meeting hours per week: {wl['meeting_hours_per_week']}
Focus hours per week: {wl['focus_hours_per_week']}
Preferred learning slot: {wl['preferred_slot']}
On-call: {wl['on_call']} | Sprint active: {wl['sprint_active']}
Workload risk: {wl['workload_risk']}
Burnout risk: {wl['burnout_risk']}

LEARNING PROGRESS:
Target: {readiness['target_certification']}
Readiness: {readiness['readiness_level']} (score: {readiness['readiness_score']})
Hours studied: {readiness['hours_studied']} / {readiness['recommended_hours']} recommended
Practice score: {readiness['practice_score']}%

ENGAGEMENT MODE: {mode}

{kb_context}

Generate a personalised engagement plan with:
1. Recommended reminder schedule (timing adapted to work patterns)
2. Motivational nudge message (short, specific, not generic)
3. This week's micro-goal (realistic given current workload)
4. Burnout warning if applicable
5. What to skip this week if high risk

Adapt tone and intensity to workload. Be human, not robotic.
"""
        response = call_llm(prompt, system="You are a supportive, work-aware learning engagement coach.")
        return AgentStep(role="Executor", thought=f"Generated {mode} engagement plan", output=response)

    def _critique(self, execution: AgentStep, ctx: dict) -> AgentStep:
        output = execution.output
        wl = ctx["workload"]

        if len(output) < 100:
            return AgentStep(role="Critic", thought="Output too brief", output=f"[RETRY] {output}")

        if wl["burnout_risk"] == "Yes" and "burnout" not in output.lower():
            # Append burnout warning
            output += "\n\n⚠️ BURNOUT ALERT: This employee is on-call during an active sprint. Reduce study target to 30 min/day max this week."

        footer = f"\n\nWORK IQ CONTEXT: {wl['meeting_hours_per_week']} meeting h/week | {wl['focus_hours_per_week']} focus h/week | Slot: {wl['preferred_slot']}"
        return AgentStep(role="Critic", thought="Engagement plan validated. Burnout check passed.", output=output + footer)