"""
Orchestrator
============
Central coordinator for all CertPilot agents.
Implements the full end-to-end workflow:
  Learner Request → Curator → Planner → Engagement → Assessment → Career → Manager
"""
from .learning_agent import LearningPathCuratorAgent
from .planner_agent import StudyPlannerAgent
from .engagement_agent import EngagementAgent
from .assessment_agent import AssessmentAgent
from .manager_agent import ManagerInsightsAgent
from .career_agent import CareerGrowthAgent
from .base_agent import AgentResult


class CertPilotOrchestrator:
    """
    Routes user requests to the correct agent(s) and manages
    multi-agent collaboration for complex workflows.
    """

    def __init__(self):
        self.curator = LearningPathCuratorAgent()
        self.planner = StudyPlannerAgent()
        self.engagement = EngagementAgent()
        self.assessment = AssessmentAgent()
        self.manager = ManagerInsightsAgent()
        self.career = CareerGrowthAgent()

    # ------------------------------------------------------------------ #
    # Single-agent calls
    # ------------------------------------------------------------------ #

    def get_learning_path(self, employee_id: str, target_cert: str | None = None) -> AgentResult:
        return self.curator.run(employee_id=employee_id, target_cert=target_cert)

    def get_study_plan(self, employee_id: str, target_cert: str | None = None) -> AgentResult:
        return self.planner.run(employee_id=employee_id, target_cert=target_cert)

    def get_engagement_plan(self, employee_id: str) -> AgentResult:
        return self.engagement.run(employee_id=employee_id)

    def get_assessment(self, employee_id: str, num_questions: int = 5) -> AgentResult:
        return self.assessment.run(employee_id=employee_id, num_questions=num_questions)

    def get_manager_insights(self, team_id: str) -> AgentResult:
        return self.manager.run(team_id=team_id)

    def get_career_path(self, employee_id: str) -> AgentResult:
        return self.career.run(employee_id=employee_id)

    # ------------------------------------------------------------------ #
    # Multi-agent full workflow (end-to-end)
    # ------------------------------------------------------------------ #

    def full_learner_workflow(self, employee_id: str, target_cert: str | None = None) -> dict:
        """
        Runs the complete end-to-end learner journey:
        Curator → Planner → Engagement → Assessment
        Returns all agent results with reasoning traces.
        """
        results = {}

        # Step 1: Learning Path Curation
        results["learning_path"] = self.curator.run(employee_id=employee_id, target_cert=target_cert)

        # Step 2: Study Planning (uses workload data)
        results["study_plan"] = self.planner.run(employee_id=employee_id, target_cert=target_cert)

        # Step 3: Engagement Strategy
        results["engagement"] = self.engagement.run(employee_id=employee_id)

        # Step 4: Assessment
        results["assessment"] = self.assessment.run(employee_id=employee_id, num_questions=3)

        # Step 5: Career Growth
        results["career"] = self.career.run(employee_id=employee_id)

        # Determine if learner is ready or needs to loop back
        readiness_level = results["assessment"].metadata.get("readiness_level", "Low")
        recommendation = results["assessment"].metadata.get("recommendation", "")

        results["workflow_outcome"] = {
            "readiness_level": readiness_level,
            "recommendation": recommendation,
            "next_action": (
                "✅ Ready for exam. Book via certification portal."
                if readiness_level == "High"
                else "🔄 Loop back to study preparation. Continue plan."
            ),
            "agents_run": list(results.keys()),
        }

        return results

    # ------------------------------------------------------------------ #
    # Full manager workflow
    # ------------------------------------------------------------------ #

    def full_manager_workflow(self, team_id: str) -> dict:
        """
        Runs manager-level multi-agent analysis.
        """
        results = {
            "insights": self.manager.run(team_id=team_id),
            "team_id": team_id,
        }
        return results