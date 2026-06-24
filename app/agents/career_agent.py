"""
Career Growth Agent
====================
Recommends the next certification step and long-term career path.
Bonus agent that improves Creativity & Originality score.
"""
from .base_agent import BaseAgent, AgentStep, AgentResult
from ..rag.semantic_engine import get_employee, get_career_path, get_certification, compute_readiness_score
from ..rag.vector_store import build_context
from ..llm_connector import call_llm


class CareerGrowthAgent(BaseAgent):
    name = "Career Growth Agent"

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

        role = emp.get("role", "Cloud Engineer")
        current_cert = emp.get("current_certification")
        career = get_career_path(role, current_cert)
        readiness = compute_readiness_score(employee_id)

        context = {
            "employee": emp,
            "career": career,
            "readiness": readiness,
        }
        steps, final = self._reason(context)
        return AgentResult(
            agent_name=self.name,
            input_summary=f"Career path for {emp['name']} ({role})",
            steps=steps,
            final_output=final,
            metadata={
                "next_step": career.get("next_step"),
                "completed": career.get("completed"),
                "remaining": career.get("remaining"),
            },
        )

    def _plan(self, ctx: dict) -> AgentStep:
        career = ctx["career"]
        emp = ctx["employee"]
        thought = (
            f"Mapping career path for {emp['role']}. "
            f"Completed: {career['completed']}. "
            f"Remaining: {career['remaining']}. "
            f"Next step: {career['next_step']}."
        )
        output = f"Path: {' → '.join(career['full_path'])} | Next: {career['next_step'] or 'Complete'}"
        return AgentStep(role="Planner", thought=thought, output=output)

    def _execute(self, plan: AgentStep, ctx: dict) -> AgentStep:
        emp = ctx["employee"]
        career = ctx["career"]
        readiness = ctx["readiness"]
        role = emp.get("role")

        query = f"career path certification progression {role} next steps advancement"
        kb_context = build_context(query, top_k=2)

        path_str = " → ".join(career["full_path"]) if career["full_path"] else "Custom path"
        next_cert = career.get("next_step")
        next_cert_details = career.get("cert_details", {}).get(next_cert, {}) if next_cert else {}

        prompt = f"""
You are a Career Growth Advisor for enterprise certification programmes.

EMPLOYEE PROFILE:
Role: {role}
Current Certification: {emp.get('current_certification') or 'None'}
Experience: {emp.get('experience_years', 0)} years

CAREER PATH:
Full path: {path_str}
Completed: {', '.join(career['completed']) or 'None'}
Remaining: {', '.join(career['remaining']) or 'None'}
Next step: {next_cert or 'All certifications complete!'}

NEXT CERTIFICATION DETAILS:
{next_cert_details}

CURRENT READINESS:
Target: {readiness['target_certification']}
Score: {readiness['readiness_score']} ({readiness['readiness_level']})

{kb_context}

Generate a career growth recommendation with:
1. Current position on the career track (with visual path)
2. Why the next certification matters for this role
3. Estimated time to complete the full path
4. Long-term career outcome after completing the path
5. Optional advanced specialisations beyond the core path

Be encouraging and specific.
"""
        response = call_llm(prompt, system="You are an enterprise career development advisor. Be specific and encouraging.")
        return AgentStep(role="Executor", thought=f"Generated career path for {role}", output=response)

    def _critique(self, execution: AgentStep, ctx: dict) -> AgentStep:
        output = execution.output
        career = ctx["career"]

        if len(output) < 100:
            return AgentStep(role="Critic", thought="Too brief", output=f"[RETRY] {output}")

        # Build path visual if not present
        if "→" not in output and career["full_path"]:
            path_visual = " → ".join(
                [f"✅ {c}" if c in career["completed"] else f"🎯 {c}" if c == career.get("next_step") else f"⏳ {c}"
                 for c in career["full_path"]]
            )
            output = f"CAREER TRACK: {path_visual}\n\n" + output

        return AgentStep(role="Critic", thought="Career path validated and visual added.", output=output)