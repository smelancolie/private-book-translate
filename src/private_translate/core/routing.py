"""Tiered model routing for assigning translation workflow tasks by capability and cost."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .providers import ProviderCapabilities
from .state import read_json, write_json


MODEL_TIERS = ("fast", "standard", "strong")
TASK_SLOTS = (
    "terminology",
    "translation",
    "chapter_review",
    "book_consistency",
    "repair",
    "spotcheck",
)
ROUTING_PRESETS = ("balanced", "economy")
ROUTING_SCHEMA_VERSION = 1


def _require_model_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty model name")
    return value.strip()


def _capabilities_to_dict(capabilities: ProviderCapabilities) -> dict:
    return {
        "provider_name": capabilities.provider_name,
        "model": capabilities.model,
        "max_context_tokens": capabilities.max_context_tokens,
        "max_output_tokens": capabilities.max_output_tokens,
        "supports_json_mode": capabilities.supports_json_mode,
        "supports_parallel_requests": capabilities.supports_parallel_requests,
    }


def _capabilities_from_dict(data: dict) -> ProviderCapabilities:
    if not isinstance(data, dict):
        raise ValueError("Invalid capabilities payload in model routing")
    return ProviderCapabilities(
        provider_name=str(data["provider_name"]),
        model=_require_model_name(data.get("model"), "capabilities.model"),
        max_context_tokens=int(data["max_context_tokens"]),
        max_output_tokens=int(data["max_output_tokens"]),
        supports_json_mode=bool(data["supports_json_mode"]),
        supports_parallel_requests=bool(data["supports_parallel_requests"]),
    )


@dataclass(frozen=True)
class ModelSlot:
    """Concrete model and token budget bound to a workflow tier."""

    tier: str
    capabilities: ProviderCapabilities

    def __post_init__(self) -> None:
        if self.tier not in MODEL_TIERS:
            raise ValueError(f"Model tier must be one of {MODEL_TIERS}: {self.tier!r}")
        if not isinstance(self.capabilities, ProviderCapabilities):
            raise ValueError("ModelSlot requires a ProviderCapabilities instance")
        _require_model_name(self.capabilities.model, f"{self.tier}.model")

    @property
    def model(self) -> str:
        return self.capabilities.model

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "model": self.model,
            "capabilities": _capabilities_to_dict(self.capabilities),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ModelSlot:
        if not isinstance(data, dict):
            raise ValueError("Invalid model slot payload")
        return cls(
            tier=str(data["tier"]),
            capabilities=_capabilities_from_dict(data["capabilities"]),
        )


def _coerce_slot(value: ModelSlot | ProviderCapabilities, default_tier: str) -> ModelSlot:
    if isinstance(value, ModelSlot):
        return value
    if isinstance(value, ProviderCapabilities):
        return ModelSlot(default_tier, value)
    raise ValueError("Slot override must be a ModelSlot or ProviderCapabilities")


def _apply_overrides(base: dict[str, ModelSlot], overrides: dict[str, ModelSlot | ProviderCapabilities]) -> dict[str, ModelSlot]:
    unknown = set(overrides) - set(TASK_SLOTS)
    if unknown:
        raise ValueError(f"Unknown model routing slot(s): {sorted(unknown)}")
    merged = dict(base)
    for slot_name, override in overrides.items():
        merged[slot_name] = _coerce_slot(override, merged[slot_name].tier)
    return merged


@dataclass(frozen=True)
class ModelRouting:
    """Per-task concrete model + tier + token-budget routing table."""

    terminology: ModelSlot
    translation: ModelSlot
    chapter_review: ModelSlot
    book_consistency: ModelSlot
    repair: ModelSlot
    spotcheck: ModelSlot
    preset: str = "custom"

    def slot_for(self, slot_name: str) -> ModelSlot:
        if slot_name not in TASK_SLOTS:
            raise ValueError(f"Unknown model routing slot: {slot_name!r}")
        return getattr(self, slot_name)

    def slot_for_task(self, task: dict) -> ModelSlot:
        task_type = task.get("task_type")
        if task_type == "terminology":
            return self.terminology
        if task_type == "book_consistency":
            return self.book_consistency
        if task_type == "chapter_review":
            return self.chapter_review
        if task_type == "spotcheck":
            return self.spotcheck
        if task_type == "translation":
            batch = (task.get("context_capsule") or {}).get("batch") or {}
            if batch.get("review_issues") or batch.get("consistency_issues"):
                return self.repair
            return self.translation
        raise ValueError(f"Unknown task_type for model routing: {task_type!r}")

    def all_slots(self) -> tuple[ModelSlot, ...]:
        return tuple(getattr(self, slot_name) for slot_name in TASK_SLOTS)

    @classmethod
    def balanced(
        cls,
        *,
        fast: ProviderCapabilities,
        strong: ProviderCapabilities,
        standard: ProviderCapabilities | None = None,
        **overrides: ModelSlot | ProviderCapabilities,
    ) -> ModelRouting:
        """Default balanced preset: fast for terminology & book consistency, standard/strong for translation, strong for QA/repair/spotcheck."""
        fast_slot = ModelSlot("fast", fast)
        strong_slot = ModelSlot("strong", strong)
        translation_slot = ModelSlot("standard", standard) if standard is not None else strong_slot
        base = {
            "terminology": fast_slot,
            "translation": translation_slot,
            "chapter_review": strong_slot,
            "book_consistency": fast_slot,
            "repair": strong_slot,
            "spotcheck": strong_slot,
        }
        slots = _apply_overrides(base, overrides)
        preset = "balanced" if not overrides else "balanced+custom"
        return cls(**slots, preset=preset)

    @classmethod
    def economy(
        cls,
        *,
        fast: ProviderCapabilities,
        strong: ProviderCapabilities,
        standard: ProviderCapabilities | None = None,
        **overrides: ModelSlot | ProviderCapabilities,
    ) -> ModelRouting:
        """Economy preset: fast for terminology, translation, and book consistency; standard/strong for chapter review; strong for repair & spotcheck."""
        fast_slot = ModelSlot("fast", fast)
        strong_slot = ModelSlot("strong", strong)
        review_slot = ModelSlot("standard", standard) if standard is not None else strong_slot
        base = {
            "terminology": fast_slot,
            "translation": fast_slot,
            "chapter_review": review_slot,
            "book_consistency": fast_slot,
            "repair": strong_slot,
            "spotcheck": strong_slot,
        }
        slots = _apply_overrides(base, overrides)
        preset = "economy" if not overrides else "economy+custom"
        return cls(**slots, preset=preset)

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        fast: ProviderCapabilities,
        strong: ProviderCapabilities,
        standard: ProviderCapabilities | None = None,
        **overrides: ModelSlot | ProviderCapabilities,
    ) -> ModelRouting:
        if preset == "balanced":
            return cls.balanced(fast=fast, strong=strong, standard=standard, **overrides)
        if preset == "economy":
            return cls.economy(fast=fast, strong=strong, standard=standard, **overrides)
        raise ValueError(f"Unknown routing preset {preset!r}; expected one of {ROUTING_PRESETS}")

    @classmethod
    def single(cls, capabilities: ProviderCapabilities, *, tier: str = "strong") -> ModelRouting:
        slot = ModelSlot(tier, capabilities)
        return cls(
            terminology=slot,
            translation=slot,
            chapter_review=slot,
            book_consistency=slot,
            repair=slot,
            spotcheck=slot,
            preset="single",
        )

    @classmethod
    def from_legacy(
        cls,
        *,
        capabilities: ProviderCapabilities,
        agent_model: str | None = None,
        review_model: str | None = None,
        spotcheck_model: str | None = None,
    ) -> ModelRouting:
        """Build routing from legacy single-capabilities + optional model overrides without hardcoded model fallbacks."""
        effective_agent = _require_model_name(
            agent_model if agent_model is not None else capabilities.model,
            "agent_model",
        )
        effective_review = _require_model_name(
            review_model if review_model is not None else capabilities.model,
            "review_model",
        )
        effective_spotcheck = _require_model_name(
            spotcheck_model if spotcheck_model is not None else effective_review,
            "spotcheck_model",
        )
        agent_caps = replace(capabilities, model=effective_agent)
        review_caps = replace(capabilities, model=effective_review)
        spotcheck_caps = replace(capabilities, model=effective_spotcheck)
        agent_tier = "strong" if effective_agent == effective_review else "standard"
        agent_slot = ModelSlot(agent_tier, agent_caps)
        review_slot = ModelSlot("strong", review_caps)
        spotcheck_slot = ModelSlot("strong", spotcheck_caps)
        return cls(
            terminology=agent_slot,
            translation=agent_slot,
            chapter_review=review_slot,
            book_consistency=review_slot,
            repair=agent_slot,
            spotcheck=spotcheck_slot,
            preset="legacy",
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": ROUTING_SCHEMA_VERSION,
            "preset": self.preset,
            "slots": {slot_name: self.slot_for(slot_name).to_dict() for slot_name in TASK_SLOTS},
        }

    @classmethod
    def from_dict(cls, data: dict) -> ModelRouting:
        if not isinstance(data, dict) or data.get("schema_version") != ROUTING_SCHEMA_VERSION:
            raise ValueError("Unsupported or invalid model routing schema")
        slots_data = data.get("slots")
        if not isinstance(slots_data, dict) or set(slots_data) != set(TASK_SLOTS):
            raise ValueError("Model routing payload is missing required slots")
        return cls(
            **{slot_name: ModelSlot.from_dict(slots_data[slot_name]) for slot_name in TASK_SLOTS},
            preset=str(data.get("preset") or "custom"),
        )


def _routing_path(project: Path) -> Path:
    return project / "state" / "model-routing.json"


def save_project_routing(project: Path, routing: ModelRouting) -> Path:
    path = _routing_path(project)
    write_json(path, routing.to_dict())
    return path


def load_project_routing(project: Path) -> ModelRouting | None:
    path = _routing_path(project)
    if not path.is_file():
        return None
    return ModelRouting.from_dict(read_json(path))
