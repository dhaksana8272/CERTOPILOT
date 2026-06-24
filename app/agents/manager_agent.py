"""
Manager Insights Agent
=======================
Provides team-level visibility into certification readiness, workload risk,
and workforce development patterns.
Work IQ + Fabric IQ equivalent.
"""
from .base_agent import BaseAgent, AgentStep, AgentResult
from ..rag.semantic_engine import compute_team_summary, get_employees
from ..rag.vector_store import build_context
from ..llm_connector import call_llm


class ManagerInsightsAgent(BaseAgent):
    name = "Manager Insights Agent"

    def run(self, team_id: str) -> AgentResult:
        context = {
            "team_id": team_id,
            "summary": compute_team_summary(team_id),
        }
        if "error" in context["summary"]:
            return AgentResult(
                agent_name=self.name,
                input_summary=team_id,
                steps=[],
                final_output=f"Team {team_id} not found.",
                success=False,
                error="Invalid team_id",
            )

        steps, final = self._reason(context)
        return AgentResult(
            agent_name=self.name,
            input_summary=f"Manager insights for {team_id}",
            steps=steps,
            final_output=final,
            metadata={
                "team_risk": context["summary"]["risk_level"],
                "pass_rate": context["summary"]["pass_rate_percent"],
                "avg_readiness": context["summary"]["average_readiness_score"],
            },
        )

    def _plan(self, ctx: dict) -> AgentStep:
        summary = ctx["summary"]
        risk_emps = summary.get("high_workload_risk_employees", [])
        thought = (
            f"Analysing team {ctx['team_id']} with {summary['employee_count']} employees. "
            f"Pass rate: {summary['pass_rate_percent']}%. "
            f"Avg readiness: {summary['average_readiness_score']}. "
            f"High-risk employees: {risk_emps}."
        )
        output = (
            f"Team risk: {summary['risk_level']} | "
            f"High-risk count: {len(risk_emps)} | "
            f"Pass rate: {summary['pass_rate_percent']}%"
        )
        return AgentStep(role="Planner", thought=thought, output=output)

    def _execute(self, plan: AgentStep, ctx: dict) -> AgentStep:
        team_id = ctx["team_id"]
        summary = ctx["summary"]

        query = "team certification readiness risk completion pass rate manager insights"
        kb_context = build_context(query, top_k=2)

        # Build individual member summary (no PII — synthetic IDs only)
        individual_lines = []
        for r in summary.get("individual_readiness", []):
            individual_lines.append(
                f"  {r['employee_id']}: {r['target_certification']} | "
                f"Readiness: {r['readiness_level']} ({r['readiness_score']}) | "
                f"{r['recommendation']}"
            )
        individual_block = "\n".join(individual_lines) or "No individual data available."

        workload_lines = []
        for w in summary.get("individual_workload", []):
            workload_lines.append(
                f"  {w['employee_id']}: {w['workload_risk']} risk | "
                f"{w['meeting_hours_per_week']}h meetings/week | "
                f"Burnout risk: {w['burnout_risk']}"
            )
        workload_block = "\n".join(workload_lines) or "No workload data available."

        prompt = f"""
You are a Manager Insights Agent providing team learning intelligence.
Do NOT reveal individual names — use employee IDs only (privacy-conscious).

TEAM: {team_id}
EMPLOYEES: {summary['employee_count']}
AVERAGE READINESS SCORE: {summary['average_readiness_score']}
PASS RATE: {summary['pass_rate_percent']}%
TEAM RISK LEVEL: {summary['risk_level']}
CERTIFICATION TARGETS: {', '.join(summary['certification_targets'])}

INDIVIDUAL READINESS:
{individual_block}

WORKLOAD SIGNALS:
{workload_block}

HIGH WORKLOAD RISK: {', '.join(summary.get('high_workload_risk_employees', [])) or 'None'}

KNOWLEDGE BASE:
{kb_context}

Generate a manager summary report with:
1. Team readiness overview (aggregate, no individual names)
2. Risk flags and specific concerns
3. Recommended actions (3 concrete steps)
4. Certification completion forecast
5. Which employees need intervention (by ID, not name)

Keep it data-driven, actionable, and privacy-conscious.
"""
        response = call_llm(prompt, system="You are a manager insights analyst. Be data-driven and privacy-conscious.")
        return AgentStep(role="Executor", thought=f"Generated insights for {team_id}", output=response)

    def _critique(self, execution: AgentStep, ctx: dict) -> AgentStep:
        output = execution.output
        summary = ctx["summary"]

        if len(output) < 150:
            return AgentStep(role="Critic", thought="Report too brief", output=f"[RETRY] {output}")

        footer = (
            f"\n\n---\n"
            f"FABRIC IQ METRICS: Pass Rate {summary['pass_rate_percent']}% | "
            f"Avg Readiness {summary['average_readiness_score']} | "
            f"Team Risk: {summary['risk_level']}\n"
            f"SOURCE: Team Learning Performance Summary (Synthetic)"
        )
        return AgentStep(role="Critic", thought="Insights validated.", output=output + footer)