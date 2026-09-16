"""Runtime bridge from frozen feature providers to a trained gate sidecar."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from .injection import CandidateInjectionSnapshot


class CandidateGateRuntime(Protocol):
    """Request-local gate inference contract used by streaming sessions."""

    checkpoint_hash: str
    last_metrics: dict[str, float]

    def predict(self, pcm16k: Sequence[float], snapshot: CandidateInjectionSnapshot) -> dict[str, float]:
        """Return one gate in ``[0,1]`` for every candidate ID."""

    def reset(self) -> None:
        """Clear any session-local feature cache."""


class TorchCandidateGateRuntime:
    """Evaluate ``ContextBiasCrossAttention`` over a bounded recent window.

    ``speech_encoder`` must turn 16 kHz PCM into ``[T,1024]`` frozen Qwen
    post-projector features. ``hotword_encoder`` receives the snapshot and must
    return ``[K,512]`` frozen GLCLAP text embeddings in identical order.
    """

    def __init__(self, model: Any, speech_encoder: Any, hotword_encoder: Any, *,
                 sample_rate: int = 16000, recent_audio_ms: int = 2000,
                 left_overlap_ms: int = 200, checkpoint_hash: str = "") -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise ImportError("TorchCandidateGateRuntime requires PyTorch") from exc
        self.torch = torch
        self.model = model.eval()
        self.speech_encoder = speech_encoder
        self.hotword_encoder = hotword_encoder
        self.sample_rate = int(sample_rate)
        self.window_samples = round(sample_rate * (recent_audio_ms + left_overlap_ms) / 1000)
        self.checkpoint_hash = checkpoint_hash
        self.last_metrics: dict[str, float] = {}

    def predict(self, pcm16k: Sequence[float], snapshot: CandidateInjectionSnapshot) -> dict[str, float]:
        """Run sidecar gating without enabling gradients or changing encoders."""
        candidates = snapshot.attention_candidates()
        if not candidates:
            self.last_metrics = {"attention_entropy": 0.0, "no_bias_mass": 1.0,
                                 "fusion_residual_norm": 0.0}
            return {}
        recent = pcm16k[-self.window_samples:]
        with self.torch.inference_mode():
            speech = self.speech_encoder(recent)
            if hasattr(speech, "post_projector"):
                speech = speech.post_projector
            hotwords = self.hotword_encoder(snapshot)
            parameter = next(self.model.parameters())
            speech = self.torch.as_tensor(speech, device=parameter.device, dtype=parameter.dtype).reshape(1, -1, 1024)
            hotwords = self.torch.as_tensor(hotwords, device=parameter.device, dtype=parameter.dtype).reshape(1, -1, 512)
            cutoff = snapshot.audio_cutoff_ms
            features = self.torch.tensor([
                [item.calibrated_confidence, 1.0 / item.rank,
                 max(0.0, cutoff - item.last_seen_ms) / 1000.0]
                for item in candidates
            ], device=parameter.device, dtype=parameter.dtype).unsqueeze(0)
            mask = self.torch.ones((1, len(candidates)), device=parameter.device, dtype=self.torch.bool)
            output = self.model(speech, hotwords, features, mask, fuse=False)
        self.last_metrics = {
            "attention_entropy": float(output.attention_entropy.mean().detach().cpu()),
            "no_bias_mass": float(output.no_bias_mass.mean().detach().cpu()),
            "fusion_residual_norm": float(output.residual_norm.mean().detach().cpu()),
        }
        values = output.candidate_gates[0].detach().float().cpu().tolist()
        return {item.id: float(gate) for item, gate in zip(candidates, values)}

    def reset(self) -> None:
        """No-op: this reference runtime keeps no cross-session cache."""
        self.last_metrics = {}
