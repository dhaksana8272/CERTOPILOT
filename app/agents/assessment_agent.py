"""
Assessment Agent
================
Generates grounded, cited practice questions and evaluates learner readiness.
Foundry IQ + Fabric IQ equivalent.
"""
from .base_agent import BaseAgent, AgentStep, AgentResult
from ..rag.semantic_engine import (
    get_employee, get_certification, compute_readiness_score, compute_skill_gap
)
from ..rag.vector_store import build_context
from ..llm_connector import call_llm


class AssessmentAgent(BaseAgent):
    name = "Assessment Agent"

    def run(self, employee_id: str, num_questions: int = 5) -> AgentResult:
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

        target = emp.get("target_certification", "AZ-204")
        context = {
            "employee": emp,
            "target_cert": target,
            "cert": get_certification(target),
            "readiness": compute_readiness_score(employee_id),
            "skill_gap": compute_skill_gap(employee_id),
            "num_questions": num_questions,
        }
        steps, final = self._reason(context)
        return AgentResult(
            agent_name=self.name,
            input_summary=f"Assessment for {emp['name']} → {target}",
            steps=steps,
            final_output=final,
            metadata={
                "readiness_score": context["readiness"]["readiness_score"],
                "readiness_level": context["readiness"]["readiness_level"],
                "recommendation": context["readiness"]["recommendation"],
            },
        )

    def _plan(self, ctx: dict) -> AgentStep:
        gap = ctx["skill_gap"]
        readiness = ctx["readiness"]
        weak = gap.get("weak_topics", [])
        thought = (
            f"Generating {ctx['num_questions']} questions for {ctx['target_cert']}. "
            f"Weak topics: {weak}. Readiness: {readiness['readiness_level']}. "
            f"Will weight questions toward weak areas."
        )
        output = (
            f"Focus areas: {', '.join(weak) if weak else 'All topics (no history)'} | "
            f"Question count: {ctx['num_questions']}"
        )
        return AgentStep(role="Planner", thought=thought, output=output)

    def _execute(self, plan: AgentStep, ctx: dict) -> AgentStep:
        emp = ctx["employee"]
        target = ctx["target_cert"]
        cert = ctx["cert"] or {}
        gap = ctx["skill_gap"]
        readiness = ctx["readiness"]
        n = ctx["num_questions"]
        weak = gap.get("weak_topics", [])

        focus_str = ", ".join(weak) if weak else "all skills equally"
        query = f"{target} practice questions {' '.join(weak)} assessment exam prep"
        kb_context = build_context(query, top_k=3)

        prompt = f"""
You are an Assessment Agent for enterprise certification programmes.
Generate exactly {n} multiple-choice practice questions for {target}.
Focus especially on: {focus_str}

KNOWLEDGE BASE:
{kb_context}

REQUIREMENTS:
- Each question must have 4 options (A, B, C, D)
- Mark the correct answer clearly with ← CORRECT
- Cite the source document after each question
- Questions must be grounded in the knowledge base content above
- Include a brief explanation for the correct answer

Format each question as:
Q[number]. [Question text]
  A) [Option]
  B) [Option]
  C) [Option]  ← CORRECT (if applicable)
  D) [Option]
  Explanation: [Why this is correct]
  Source: [document name]

After all questions, provide a READINESS ASSESSMENT:
Current readiness score: {readiness['readiness_score']}
Readiness level: {readiness['readiness_level']}
Recommendation: {readiness['recommendation']}
"""
        response = call_llm(prompt, system="You are a certification exam assessment specialist. Always ground questions in provided knowledge.")
        return AgentStep(role="Executor", thought=f"Generated {n} questions for {target}", output=response)

    def _critique(self, execution: AgentStep, ctx: dict) -> AgentStep:
        output = execution.output
        n = ctx["num_questions"]

        q_count = output.lower().count("correct")
        if q_count < max(1, n - 1):
            return AgentStep(
                role="Critic",
                thought=f"Only {q_count} correctly marked answers found, expected {n}",
                output=f"[RETRY] {output}",
            )

        readiness = ctx["readiness"]
        footer = (
            f"\n\n---\nREADINESS GATE: "
            f"Score {readiness['readiness_score']}/100 | "
            f"Level: {readiness['readiness_level']} | "
            f"Exam booking: {'APPROVED' if readiness['readiness_level'] == 'High' else 'NOT YET RECOMMENDED'}"
        )
        return AgentStep(
            role="Critic",
            thought="Questions validated. Readiness gate appended.",
            output=output + footer,
        )