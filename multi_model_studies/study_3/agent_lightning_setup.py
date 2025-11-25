from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional

from agentlightning.emitter.reward import emit_reward
from agentlightning.store.memory import InMemoryLightningStore
from agentlightning.types import NamedResources, PromptTemplate, Span
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExportResult,
    SpanExporter,
)


class _NullSpanExporter(SpanExporter):
    """No-op exporter to keep OpenTelemetry happy without spamming stdout."""

    def export(self, spans):  # type: ignore[override]
        return SpanExportResult.SUCCESS

    def shutdown(self):  # type: ignore[override]
        return None


_TRACER_LOCK = Lock()
_TRACER_READY = False


def _ensure_tracer_provider() -> None:
    """Initialize an SDK tracer provider exactly once so emit_reward works."""
    global _TRACER_READY
    with _TRACER_LOCK:
        if _TRACER_READY:
            return
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(_NullSpanExporter()))
        trace.set_tracer_provider(provider)
        _TRACER_READY = True


@dataclass
class LightningRunContext:
    """Holds metadata for a single participant/model attempt."""

    participant_id: str
    persona_key: str
    persona_text: str
    model: str
    temperature: float
    rollout_id: str
    attempt_id: str


class RiskLightningManager:
    """Lightweight Agent Lightning harness for persona prompt fragments."""

    def __init__(
        self,
        *,
        output_dir: str,
        model_name: str,
        refine_threshold: float = 0.85,
        max_persona_chars: int = 1800,
    ) -> None:
        _ensure_tracer_provider()
        self.loop = asyncio.new_event_loop()
        self.store = InMemoryLightningStore()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.model_name = model_name
        self.refine_threshold = refine_threshold
        self.max_persona_chars = max_persona_chars

        self._resources: NamedResources = {}
        self._current_resources_id: Optional[str] = None
        self._persona_meta: Dict[str, Dict[str, Any]] = {}
        self._run_log: list[Dict[str, Any]] = []

    def _run(self, coro):
        return self.loop.run_until_complete(coro)

    def _persona_key(self, participant_id: str) -> str:
        return f"{self.model_name}:{participant_id}"

    def _extract_id(self, participant_data: Dict[str, Any]) -> str:
        for candidate in [
            "_participant_id",
            "participant_id",
            "Participant_ID",
            "participant",
            "id",
        ]:
            value = participant_data.get(candidate)
            if value not in (None, ""):
                return str(value)
        return f"{self.model_name}_idx_{participant_data.get('_row_index', 'unknown')}"

    def prepare_run(
        self,
        participant_data: Dict[str, Any],
        *,
        model: str,
        temperature: float,
        rollout_id: Optional[str] = None,
    ) -> LightningRunContext:
        participant_id = self._extract_id(participant_data)
        persona_text = participant_data.get("bfi_expanded", "").strip()
        persona_key = self._persona_key(participant_id)
        persona_text = self._ensure_persona_resource(persona_key, persona_text or "No personality provided.")

        if rollout_id:
            # Создаем новый attempt в существующем rollout
            attempted_rollout = self._run(self.store.start_attempt(rollout_id))
            rollout_id_to_use = rollout_id
            attempt_id = attempted_rollout.attempt.attempt_id
        else:
            # Создаем новый rollout
            rollout = self._run(
                self.store.start_rollout(
                    input={
                        "participant_id": participant_id,
                        "model": model,
                        "temperature": temperature,
                        "persona_key": persona_key,
                    },
                    mode="train",
                    resources_id=self._current_resources_id,
                )
            )
            rollout_id_to_use = rollout.rollout_id
            attempt_id = rollout.attempt.attempt_id

        return LightningRunContext(
            participant_id=participant_id,
            persona_key=persona_key,
            persona_text=persona_text,
            model=model,
            temperature=temperature,
            rollout_id=rollout_id_to_use,
            attempt_id=attempt_id,
        )

    def complete_run(
        self,
        ctx: LightningRunContext,
        *,
        prompt: str,
        raw_response: Any,
        final_payload: Dict[str, Any],
        reward: float,
        validation_msg: Optional[str] = None,
    ) -> None:
        span_seq = self._run(self.store.get_next_span_sequence_id(ctx.rollout_id, ctx.attempt_id))
        persona_version = self._persona_meta.get(ctx.persona_key, {}).get("version")

        span = Span.from_attributes(
            attributes={
                "participant_id": ctx.participant_id,
                "model": ctx.model,
                "temperature": ctx.temperature,
                "persona_key": ctx.persona_key,
                "persona_version": persona_version,
                "reward": float(reward),
                "validation_msg": validation_msg or "",
                "has_error": "error" in final_payload,
                "response_preview": str(raw_response)[:1200],
                "prompt_length": len(prompt),
            },
            rollout_id=ctx.rollout_id,
            attempt_id=ctx.attempt_id,
            sequence_id=span_seq,
            name="risk_run",
        )
        self._run(self.store.add_span(span))

        reward_span = emit_reward(float(reward))
        self._run(self.store.add_otel_span(ctx.rollout_id, ctx.attempt_id, reward_span))

        status = "succeeded" if reward >= self.refine_threshold else "failed"
        self._run(self.store.update_attempt(ctx.rollout_id, ctx.attempt_id, status=status))
        self._run(self.store.update_rollout(ctx.rollout_id, status="succeeded" if status == "succeeded" else "failed"))

        persona_updated = False
        if reward < self.refine_threshold:
            persona_updated = self._refine_persona(ctx.persona_key, ctx.persona_text, validation_msg, final_payload)

        self._run_log.append(
            {
                "participant_id": ctx.participant_id,
                "model": ctx.model,
                "temperature": ctx.temperature,
                "reward": reward,
                "status": status,
                "validation_msg": validation_msg,
                "error": final_payload.get("error"),
                "persona_key": ctx.persona_key,
                "persona_updated": persona_updated,
            }
        )

    def _ensure_persona_resource(self, persona_key: str, persona_text: str) -> str:
        if persona_key not in self._persona_meta:
            self._update_resource(persona_key, persona_text, reason="baseline")
        return self._persona_meta[persona_key]["text"]

    def _update_resource(self, persona_key: str, persona_text: str, *, reason: str) -> None:
        cleaned_text = self._normalize_persona(persona_text)
        template = PromptTemplate(template=cleaned_text, engine="f-string")
        self._resources[persona_key] = template
        update = self._run(self.store.add_resources(dict(self._resources)))
        self._current_resources_id = update.resources_id
        meta = self._persona_meta.setdefault(persona_key, {"version": 0})
        meta.update(
            {
                "version": meta.get("version", 0) + 1,
                "text": cleaned_text,
                "reason": reason,
                "resources_id": update.resources_id,
                "updated_at": datetime.utcnow().isoformat(),
            }
        )

    def _normalize_persona(self, persona_text: str) -> str:
        cleaned = re.sub(r"\s+", " ", persona_text).strip()
        if len(cleaned) <= self.max_persona_chars:
            return cleaned
        return cleaned[: self.max_persona_chars] + " ..."

    def _refine_persona(
        self,
        persona_key: str,
        persona_text: str,
        validation_msg: Optional[str],
        payload: Dict[str, Any],
    ) -> bool:
        refined = self._compress_persona(persona_text, validation_msg, payload)
        if not refined or refined.strip() == persona_text.strip():
            return False
        self._update_resource(persona_key, refined, reason=f"auto_refine:{validation_msg or 'validation_failed'}")
        return True

    def _compress_persona(
        self,
        persona_text: str,
        validation_msg: Optional[str],
        payload: Dict[str, Any],
    ) -> Optional[str]:
        sentences = re.split(r"(?<=[.!?])\s+", persona_text)
        if len(sentences) <= 4 and len(persona_text) <= self.max_persona_chars:
            return None
        head = " ".join(sentences[:4]).strip()
        summary = payload.get("error") or validation_msg or "Model response invalid."
        refined = f"{head} Summary cue: {summary}. Focus on concise trait cues."
        return refined

    def export_artifacts(self, *, suffix: str) -> None:
        persona_dump = []
        for key, resource in self._resources.items():
            meta = self._persona_meta.get(key, {})
            persona_dump.append(
                {
                    "persona_key": key,
                    "template": resource.template,
                    "engine": resource.engine,
                    "meta": meta,
                }
            )
        personas_path = self.output_dir / f"lightning_personas_{suffix}.json"
        with personas_path.open("w", encoding="utf-8") as f:
            json.dump(persona_dump, f, ensure_ascii=False, indent=2)

        runs_path = self.output_dir / f"lightning_runs_{suffix}.json"
        with runs_path.open("w", encoding="utf-8") as f:
            json.dump(self._run_log, f, ensure_ascii=False, indent=2)

    def close(self) -> None:
        try:
            self.loop.close()
        except RuntimeError:
            pass

