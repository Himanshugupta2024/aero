"""Aero 3.0 Phase 12 — Thin, evidence-driven Cognitive Core orchestrator.

Coordinates Aero's existing engines (planner, model_router, skill_registry,
autonomy_modes, policy_engine, context_state, memory, verification_engine,
learning) without duplicating them or exposing private chain-of-thought.
"""

from __future__ import annotations

from .capability_intel import (
    audit_capabilities,
    build_capability_record,
    register_core_cognitive_skills,
    validate_candidate_params,
)
from .context_bundle import ContextBundle, build_context_bundle
from .core import CognitiveCore, CognitiveMode, get_shared_core, resolve_cognitive_mode
from .decision_engine import DecisionEngine, DecisionRecord
from .intent_integrity import IntentIntegrityResult, detect_requested_outcome, validate_intent_integrity
from .reflection import ReflectionEngine, ReflectionResult
from .tool_selector import ToolCandidate, select_tools

__all__ = [
    "CognitiveCore",
    "CognitiveMode",
    "ContextBundle",
    "DecisionEngine",
    "DecisionRecord",
    "IntentIntegrityResult",
    "ReflectionEngine",
    "ReflectionResult",
    "ToolCandidate",
    "audit_capabilities",
    "build_capability_record",
    "build_context_bundle",
    "detect_requested_outcome",
    "get_shared_core",
    "register_core_cognitive_skills",
    "resolve_cognitive_mode",
    "select_tools",
    "validate_candidate_params",
    "validate_intent_integrity",
]
