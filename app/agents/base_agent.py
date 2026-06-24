"""
Base Agent
==========
All CertPilot agents inherit from this.
Implements the Planner → Executor → Critic reasoning pattern required by the challenge.
"""
from dataclasses import dataclass, field
from typing import Any
import time


@dataclass
class AgentStep:
    """A single reasoning step."""
    role: str          # "Planner" | "Executor" | "Critic"
    thought: str
    output: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentResult:
    """The final structured result from an agent run."""
    agent_name: str
    input_summary: str
    steps: list[AgentStep]
    final_output: str
    metadata: dict = field(default_factory=dict)
    success: bool = True
    error: str = ""

    def reasoning_trace(self) -> str:
        """Returns a human-readable trace of the reasoning chain."""
        lines = [f"=== {self.agent_name} Reasoning Trace ==="]
        for i, step in enumerate(self.steps, 1):
            lines.append(f"\nStep {i} [{step.role}]")
            lines.append(f"  Thought : {step.thought}")
            lines.append(f"  Output  : {step.output[:200]}{'...' if len(step.output) > 200 else ''}")
        lines.append(f"\nFINAL OUTPUT:\n{self.final_output}")
        return "\n".join(lines)


class BaseAgent:
    """
    Base class for all CertPilot agents.

    Reasoning pattern (matches challenge requirement):
        1. PLANNER  — decompose the task, decide what information is needed
        2. EXECUTOR — gather knowledge, run semantic analysis, call LLM
        3. CRITIC   — validate output, check groundedness, flag gaps
    """

    name: str = "BaseAgent"

    def run(self, **kwargs) -> AgentResult:
        raise NotImplementedError("Subclasses must implement run()")

    def _plan(self, context: dict) -> AgentStep:
        raise NotImplementedError

    def _execute(self, plan: AgentStep, context: dict) -> AgentStep:
        raise NotImplementedError

    def _critique(self, execution: AgentStep, context: dict) -> AgentStep:
        raise NotImplementedError

    def _reason(self, context: dict) -> tuple[list[AgentStep], str]:
        """
        Run the full Planner → Executor → Critic chain.
        Returns (steps, final_output).
        """
        plan_step = self._plan(context)
        exec_step = self._execute(plan_step, context)
        critique_step = self._critique(exec_step, context)

        # If critic flagged a gap, allow one retry with extra context
        if "[RETRY]" in critique_step.output:
            context["retry"] = True
            exec_step = self._execute(plan_step, context)
            critique_step = self._critique(exec_step, context)

        steps = [plan_step, exec_step, critique_step]
        final = critique_step.output.replace("[RETRY]", "").strip()
        return steps, final