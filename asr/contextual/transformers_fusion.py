"""Repository-local Transformers wrapper for post-projector AuT fusion."""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from .glclap_model import resolve_qwen_thinker


if nn is not None:

    class Qwen3ASRContextBiasForConditionalGeneration(nn.Module):
        """Wrap, freeze, and bias Qwen audio embeddings without source patches.

        A temporary forward hook replaces the official audio tower's
        post-projector ``[...,1024]`` output for exactly one model call. Only
        the newest ``recent_frame_count`` frames are fused; older accumulated
        audio embeddings are byte-for-byte preserved.
        """

        def __init__(self, qwen_model: Any, sidecar: nn.Module) -> None:
            super().__init__()
            self.qwen_model = qwen_model
            self.sidecar = sidecar
            self.thinker = resolve_qwen_thinker(qwen_model)
            self.last_context_output: Any | None = None
            for parameter in self.qwen_model.parameters():
                parameter.requires_grad_(False)
            self.qwen_model.eval()

        def train(self, mode: bool = True) -> "Qwen3ASRContextBiasForConditionalGeneration":
            super().train(mode)
            self.qwen_model.eval()
            self.sidecar.train(mode)
            return self

        def forward(self, *args: Any, context_embeddings: Any | None = None,
                    context_features: Any | None = None, context_mask: Any | None = None,
                    recent_frame_count: int | None = None, **kwargs: Any) -> Any:
            """Run frozen Qwen with optional request-local sidecar tensors.

            Context shapes are ``[B,K,512]``, ``[B,K,3]``, and ``[B,K]``.
            K=0 or omitted context is an exact baseline pass-through.
            """
            fuse_context = bool(kwargs.pop("fuse_context", True))
            self.last_context_output = None
            if context_embeddings is None or context_embeddings.shape[-2] == 0:
                return self.qwen_model(*args, **kwargs)
            if recent_frame_count is None or recent_frame_count < 0:
                raise ValueError("nonempty context requires explicit nonnegative recent_frame_count")

            def fuse_output(_module: Any, _inputs: Any, output: Any) -> Any:
                # Qwen3-ASR's audio tower returns BaseModelOutput rather than a
                # raw tensor.  The post-projector feature tensor lives in
                # ``last_hidden_state``; mutate only that field and preserve the
                # ModelOutput container expected by ``get_audio_features``.
                container = output
                speech = getattr(output, "last_hidden_state", output)
                if not isinstance(speech, torch.Tensor) or speech.shape[-1] != self.sidecar.speech_dim:
                    raise RuntimeError("Qwen audio feature dimension disagrees with sidecar")
                original_shape = speech.shape
                speech = speech if speech.ndim == 3 else speech.unsqueeze(0)
                count = speech.shape[1] if recent_frame_count is None else min(
                    speech.shape[1], max(0, int(recent_frame_count))
                )
                if count == 0:
                    return output
                recent = speech[:, -count:, :]
                sidecar_output = self.sidecar(recent, context_embeddings, context_features,
                                              context_mask, fuse=fuse_context)
                self.last_context_output = sidecar_output
                combined = torch.cat((speech[:, :-count, :], sidecar_output.biased_speech), dim=1)
                combined = combined.reshape(original_shape)
                if hasattr(container, "last_hidden_state"):
                    container.last_hidden_state = combined
                    return container
                return combined

            handle = self.thinker.audio_tower.register_forward_hook(fuse_output)
            try:
                return self.qwen_model(*args, **kwargs)
            finally:
                handle.remove()

else:

    class Qwen3ASRContextBiasForConditionalGeneration:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise ImportError("Transformers fusion requires PyTorch")
