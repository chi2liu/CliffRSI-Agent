"""CliffRSI-Agent: Self-Improving Agents via Pass-Fail Cliff Bisection and Stepping."""

from .core import (
    Clause,
    CliffRecord,
    CliffSkill,
    CliffRSIEngine,
    ColdStartFactorizer,
    DomainAdapter,
    EvolutionResult,
    RunTrace,
    SkillBank,
    TaskSpec,
)
from .llm import LLMClient, LLMResponse

__version__ = "0.1.0"
__all__ = [
    "Clause",
    "CliffRecord",
    "CliffSkill",
    "CliffRSIEngine",
    "ColdStartFactorizer",
    "DomainAdapter",
    "EvolutionResult",
    "LLMClient",
    "LLMResponse",
    "RunTrace",
    "SkillBank",
    "TaskSpec",
]
