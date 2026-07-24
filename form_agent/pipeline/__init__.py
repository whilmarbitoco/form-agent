"""form-agent's form-filling pipeline: a single LLM-centered agentic loop
built on a couple of joy-agent primitives (Stage, ToolContext, @tool/
ToolRegistry, ToolExecutor, BudgetContextManager, MemoryModule).

FormFillingPipeline.run() drives a scan -> decide -> act loop: every step it
captures + OCRs the visible region, merges freshly-read questions into a
running FormState, and asks the agent (one vision LLM call — see
stages.py::FormAgentStage) to pick exactly one next action. The Executor
performs deterministic actions only and never calls an LLM — the agent is
the only decision-maker, for every question, every step.
"""

from .driver import FormFillingPipeline, FormServices
from .fields import FieldCandidate, FieldDecision, FieldOption, FieldType
from .memory import FieldStateMemory
from .state import FormState, Question

__all__ = [
    "FieldCandidate",
    "FieldDecision",
    "FieldOption",
    "FieldType",
    "FieldStateMemory",
    "FormFillingPipeline",
    "FormServices",
    "FormState",
    "Question",
]
