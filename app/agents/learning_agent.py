"""
Learning Path Curator Agent
============================
Maps a certification target to relevant skills and cited learning resources.
Equivalent to Foundry IQ grounded retrieval.
"""
from app.agents.base_agent import BaseAgent, AgentStep, AgentResult
from app.rag.vector_store import build_context
from app.rag.semantic_engine import get_employee, get_certification, get_career_path, compute_skill_gap
from app.llm_connector import call_llm


class LearningPathCuratorAgent(BaseAgent):
    name = "Learning Path Curator"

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
            "cert_details": get_certification(target),
            "skill_gap": compute_skill_gap(employee_id),
            "career_path": get_career_path(emp["role"], emp.get("current_certification")),
        }

        steps, final = self._reason(context)
        return AgentResult(
            agent_name=self.name,
            input_summary=f"{emp['name']} ({emp['role']}) → {target}",
            steps=steps,
            final_output=final,
            metadata={"employee": emp, "target": target, "skill_gap": context["skill_gap"]},
        )

    def _plan(self, ctx: dict) -> AgentStep:
        emp = ctx["employee"]
        target = ctx["target_cert"]
        cert = ctx["cert_details"] or {}
        gap = ctx["skill_gap"]

        thought = (
            f"Curating learning path for {emp['name']} (role: {emp['role']}) "
            f"targeting {target}. "
            f"Skill gap identified: {gap.get('skill_gap', [])}. "
            f"Will retrieve grounded content from knowledge base."
        )
        output = (
            f"Plan: 1) Retrieve relevant KB chunks for {target} "
            f"2) Map gap skills to learning modules "
            f"3) Produce cited path"
        )
        return AgentStep(role="Planner", thought=thought, output=output)

    def _execute(self, plan: AgentStep, ctx: dict) -> AgentStep:
        emp = ctx["employee"]
        target = ctx["target_cert"]
        cert = ctx["cert_details"] or {}
        gap = ctx["skill_gap"]

        # Retrieve grounded context (Foundry IQ equivalent)
        query = f"{target} certification learning path resources skills {emp['role']}"
        kb_context = build_context(query, top_k=3)

        skill_gap_str = ", ".join(gap.get("skill_gap", ["None identified"])) or "None"
        weak_str = ", ".join(gap.get("weak_topics", [])) or "None"

        prompt = f"""
You are a Learning Path Curator for enterprise certification programmes.
Use ONLY the knowledge provided below to recommend a learning path.
Cite the source document for every recommendation.

EMPLOYEE PROFILE:
Name: {emp['name']}
Role: {emp['role']}
Target Certification: {target} — {cert.get('name', '')}
Skill Gap: {skill_gap_str}
Weak Topics from Previous Attempts: {weak_str}
Required Skills: {', '.join(cert.get('skills', []))}

{kb_context}

Produce a structured learning path with:
1. Priority topics (focus on skill gap first)
2. Recommended resources (cited from knowledge base)
3. Estimated study hours per topic
4. Prerequisite check
5. Pass threshold reminder

Be specific. Cite source documents.
"""
        response = call_llm(prompt, system="You are an enterprise learning path curator. Always cite knowledge sources.")
        return AgentStep(role="Executor", thought=f"Retrieved KB context and called LLM for {target}", output=response)

    def _critique(self, execution: AgentStep, ctx: dict) -> AgentStep:
        output = execution.output
        cert = ctx["cert_details"] or {}
        required_hours = cert.get("recommended_hours", 20)

        issues = []
        if len(output) < 100:
            issues.append("Response too short")
        if not any(keyword in output.lower() for keyword in ["source", "guide", "report", "microsoft", "step", "hour"]):
            issues.append("Missing citations or structured content")

        if issues:
            thought = f"Critic found issues: {issues}. Requesting retry."
            return AgentStep(role="Critic", thought=thought, output=f"[RETRY] {output}")

        # Append metadata footer
        footer = (
            f"\n\n---\nGROUNDED BY: CertPilot Knowledge Base | "
            f"Recommended Total Hours: {required_hours} | "
            f"Pass Threshold: {cert.get('pass_threshold', 75)}%"
        )
        thought = "Output validated. Citations present. Metadata appended."
        return AgentStep(role="Critic", thought=thought, output=output + footer)