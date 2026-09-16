"""Immutable retrieval snapshots for request-local contextual injection."""

from __future__ import annotations

import math
import json
from pathlib import Path
from types import MappingProxyType
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping, Protocol

from .catalog import HotwordCatalog
from .glclap import RetrievalBatch


@dataclass(frozen=True)
class PlattCalibrator:
    """Language-specific logistic calibration for frozen retrieval scores."""

    slope: float = 1.0
    intercept: float = 0.0
    language: str = ""
    version: str = "uncalibrated"

    def __call__(self, score: float) -> float:
        """Map one raw score to a numerically stable probability."""

        value = self.slope * float(score) + self.intercept
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)


def load_platt_calibrators(path: str | Path) -> tuple[dict[str, PlattCalibrator], str]:
    """Load calibrators and return them with the file SHA256 hash."""
    import hashlib
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("format_version") != "candidate-calibrator-v1":
        raise ValueError("unsupported candidate calibrator format")
    values = {
        str(language): PlattCalibrator(
            slope=float(item["slope"]), intercept=float(item["intercept"]),
            language=str(item.get("language", language)), version=str(item.get("version", "platt-v1")),
        )
        for language, item in payload.get("calibrators", {}).items()
    }
    return values, hashlib.sha256(source.read_bytes()).hexdigest()


@dataclass(frozen=True)
class InjectionCandidate:
    """One ranked candidate copied into an immutable decode snapshot."""

    id: str
    text: str
    variant: str
    rank: int
    raw_score: float
    calibrated_confidence: float
    peak_frame: int
    first_seen_ms: int
    last_seen_ms: int
    expires_at_ms: int
    source: str = "glclap"
    confirmed: bool = False
    learned_gate: float = 1.0
    catalog_weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.id or not self.text:
            raise ValueError("candidate id and text must be non-empty")
        if self.rank <= 0:
            raise ValueError("candidate rank must be one-based")
        if not 0.0 <= self.calibrated_confidence <= 1.0:
            raise ValueError("calibrated_confidence must be in [0, 1]")
        if not 0.0 <= self.learned_gate <= 1.0:
            raise ValueError("learned_gate must be in [0, 1]")


@dataclass(frozen=True)
class CandidateInjectionSnapshot:
    """Bounded request-local candidate state fixed for one decode call.

    ``mask`` exposes candidates available to cross-attention. ``bias_mask`` is
    the hysteretic subset allowed to affect token logits. Both are aligned with
    ``candidates`` and are tuples so a published snapshot cannot be modified in
    place by another refresh or session.
    """

    snapshot_version: int
    audio_cutoff_ms: int
    catalog_hash: str
    index_hash: str
    checkpoint_hash: str
    calibrator_hash: str
    candidates: tuple[InjectionCandidate, ...] = ()
    mask: tuple[bool, ...] = ()
    bias_mask: tuple[bool, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if self.snapshot_version < 0 or self.audio_cutoff_ms < 0:
            raise ValueError("snapshot version and cutoff must be non-negative")
        if len(self.candidates) > 50:
            raise ValueError("candidate snapshots are limited to 50 entries")
        if self.mask and len(self.mask) != len(self.candidates):
            raise ValueError("mask must align with candidates")
        if self.bias_mask and len(self.bias_mask) != len(self.candidates):
            raise ValueError("bias_mask must align with candidates")
        if len({item.id for item in self.candidates}) != len(self.candidates):
            raise ValueError("candidate IDs must be unique within a snapshot")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def attention_candidates(self) -> tuple[InjectionCandidate, ...]:
        """Return candidates visible to the sidecar attention module."""

        mask = self.mask or (True,) * len(self.candidates)
        return tuple(item for item, enabled in zip(self.candidates, mask) if enabled)

    def bias_candidates(self) -> tuple[InjectionCandidate, ...]:
        """Return the hysteretic candidates allowed to affect logits."""

        mask = self.bias_mask or self.mask or (True,) * len(self.candidates)
        return tuple(item for item, enabled in zip(self.candidates, mask) if enabled)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible trace representation."""

        return {
            "snapshot_version": self.snapshot_version,
            "audio_cutoff_ms": self.audio_cutoff_ms,
            "catalog_hash": self.catalog_hash,
            "index_hash": self.index_hash,
            "checkpoint_hash": self.checkpoint_hash,
            "calibrator_hash": self.calibrator_hash,
            "candidates": [asdict(item) for item in self.candidates],
            "mask": list(self.mask),
            "bias_mask": list(self.bias_mask),
            "metadata": dict(self.metadata),
        }

    def with_gates(self, gate_by_id: Mapping[str, float], checkpoint_hash: str | None = None) -> "CandidateInjectionSnapshot":
        """Return a new snapshot carrying clipped learned candidate gates."""
        candidates = tuple(
            replace(item, learned_gate=max(0.0, min(1.0, float(gate_by_id.get(item.id, item.learned_gate)))))
            for item in self.candidates
        )
        return replace(
            self,
            candidates=candidates,
            checkpoint_hash=self.checkpoint_hash if checkpoint_hash is None else checkpoint_hash,
        )


class StreamingCandidateProvider(Protocol):
    """Session-local adapter that publishes one frozen retrieval snapshot."""

    def observe(self, batch: RetrievalBatch) -> CandidateInjectionSnapshot:
        """Consume one retrieval refresh and return its immutable snapshot."""

    def reset(self) -> None:
        """Clear all session-local lifecycle state."""


@dataclass
class _LiveCandidate:
    candidate: InjectionCandidate
    bias_live: bool


class GLCLAPCandidateProvider:
    """Convert frozen GLCLAP Top-K batches into time-based snapshots.

    Candidates enter token bias at ``enter_threshold`` and remain live until
    falling below ``exit_threshold`` or missing two refresh periods. Raw Top-50
    retrieval results remain available to cross-attention regardless of that
    bias mask. All mutable lifecycle state belongs to this provider instance.
    """

    def __init__(
        self,
        catalog: HotwordCatalog,
        calibrator: PlattCalibrator | Mapping[str, PlattCalibrator] | None = None,
        *,
        enter_threshold: float = 0.55,
        exit_threshold: float = 0.35,
        refresh_ms: int = 2000,
        max_candidates: int = 50,
        catalog_hash: str = "",
        index_hash: str = "",
        checkpoint_hash: str = "",
        calibrator_hash: str = "",
        source: str = "glclap",
    ) -> None:
        if not 0 <= exit_threshold <= enter_threshold <= 1:
            raise ValueError("require 0 <= exit_threshold <= enter_threshold <= 1")
        if refresh_ms <= 0 or not 0 <= max_candidates <= 50:
            raise ValueError("refresh_ms must be positive and max_candidates in [0, 50]")
        self.catalog = catalog
        self.calibrator = calibrator or PlattCalibrator()
        self.enter_threshold = float(enter_threshold)
        self.exit_threshold = float(exit_threshold)
        self.refresh_ms = int(refresh_ms)
        self.max_candidates = int(max_candidates)
        self.catalog_hash = catalog_hash or catalog.version
        self.index_hash = index_hash
        self.checkpoint_hash = checkpoint_hash
        self.calibrator_hash = calibrator_hash
        self.source = source
        self._version = 0
        self._live: dict[str, _LiveCandidate] = {}

    def _calibrate(self, score: float, language: str) -> float:
        calibrator = self.calibrator
        if isinstance(calibrator, Mapping):
            selected = calibrator.get(language) or calibrator.get("") or PlattCalibrator()
        else:
            selected = calibrator
        return selected(score)

    def observe(self, batch: RetrievalBatch) -> CandidateInjectionSnapshot:
        """Publish a bounded snapshot at the batch audio cutoff."""

        cutoff_ms = max(0, round(float(batch.accumulated_audio_sec) * 1000))
        seen: set[str] = set()
        current: list[_LiveCandidate] = []
        for hit in batch.hits:
            if hit.hotword_id in seen or hit.hotword_id not in self.catalog.entries:
                continue
            seen.add(hit.hotword_id)
            entry = self.catalog.entries[hit.hotword_id]
            confidence = self._calibrate(hit.score, entry.language)
            previous = self._live.get(hit.hotword_id)
            first_seen = previous.candidate.first_seen_ms if previous else cutoff_ms
            was_live = previous.bias_live if previous else False
            threshold = self.exit_threshold if was_live else self.enter_threshold
            candidate = InjectionCandidate(
                id=entry.id,
                text=entry.text,
                variant=hit.variant,
                rank=int(hit.rank),
                raw_score=float(hit.score),
                calibrated_confidence=confidence,
                peak_frame=int(hit.peak_frame),
                first_seen_ms=first_seen,
                last_seen_ms=cutoff_ms,
                expires_at_ms=cutoff_ms + 2 * self.refresh_ms,
                source=self.source,
                confirmed=bool(previous and previous.candidate.confirmed),
                catalog_weight=float(entry.weight),
            )
            state = _LiveCandidate(candidate, confidence >= threshold)
            self._live[entry.id] = state
            current.append(state)

        # Sticky candidates survive two missed refreshes, but never beyond the
        # global Top-50 bound. Their old rank remains a deterministic tie-break.
        for hotword_id, state in list(self._live.items()):
            if hotword_id in seen:
                continue
            if cutoff_ms >= state.candidate.expires_at_ms:
                del self._live[hotword_id]
                continue
            current.append(state)

        ordered = sorted(
            current,
            key=lambda state: (
                not state.candidate.confirmed,
                -state.candidate.calibrated_confidence,
                state.candidate.rank,
                state.candidate.id,
            ),
        )[: self.max_candidates]
        kept_ids = {state.candidate.id for state in ordered}
        for hotword_id in tuple(self._live):
            if hotword_id not in kept_ids:
                del self._live[hotword_id]
        candidates = tuple(state.candidate for state in ordered)
        snapshot = CandidateInjectionSnapshot(
            snapshot_version=self._version,
            audio_cutoff_ms=cutoff_ms,
            catalog_hash=self.catalog_hash,
            index_hash=self.index_hash,
            checkpoint_hash=self.checkpoint_hash,
            calibrator_hash=self.calibrator_hash,
            candidates=candidates,
            mask=(True,) * len(candidates),
            bias_mask=tuple(state.bias_live for state in ordered),
            metadata={"retrieval_chunk_id": batch.chunk_id, "timings_ms": dict(batch.timings_ms)},
        )
        self._version += 1
        return snapshot

    def confirm(self, hotword_id: str) -> None:
        """Mark an existing candidate confirmed for priority ordering."""

        state = self._live.get(hotword_id)
        if state is None:
            return
        state.candidate = InjectionCandidate(**{**asdict(state.candidate), "confirmed": True})

    def reset(self) -> None:
        """Clear all state so this provider can serve a new session."""

        self._version = 0
        self._live.clear()
