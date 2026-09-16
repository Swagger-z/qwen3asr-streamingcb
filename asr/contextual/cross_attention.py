"""Trainable contextual sidecar for gate prediction and AuT fusion."""

from __future__ import annotations

from typing import Any, NamedTuple

try:  # Keep the dependency-free contextual package importable on CPU tools.
    import torch
    from torch import Tensor, nn
except ImportError:  # pragma: no cover - exercised by dependency-free installs.
    torch = None
    Tensor = Any
    nn = None


class ContextBiasOutput(NamedTuple):
    """Outputs shared by gated-trie and residual-fusion training."""

    candidate_gates: Tensor
    no_bias_mass: Tensor
    biased_speech: Tensor
    frame_gate: Tensor
    attention_entropy: Tensor
    residual_norm: Tensor


if nn is not None:

    class ContextBiasCrossAttention(nn.Module):
        """Attend from Qwen AuT features to GLCLAP phrase embeddings.

        Args:
            speech_dim: Last dimension of speech input ``[B, T, 1024]``.
            hotword_dim: Last dimension of phrase input ``[B, K, 512]``.
            feature_dim: Confidence, reciprocal-rank, and age feature count.
            inner_dim: Attention dimension, fixed to 256 in paper configs.
            num_heads: Number of attention heads, fixed to 4 in paper configs.

        The caller supplies only the recent 2 s plus 200 ms left overlap. The
        output projection is zero-initialized, making fusion exactly equal to
        the frozen baseline at initialization. Empty K bypasses every module.
        """

        def __init__(self, speech_dim: int = 1024, hotword_dim: int = 512,
                     feature_dim: int = 3, inner_dim: int = 256,
                     num_heads: int = 4, dropout: float = 0.1) -> None:
            super().__init__()
            if inner_dim % num_heads:
                raise ValueError("inner_dim must be divisible by num_heads")
            self.speech_dim = int(speech_dim)
            self.hotword_dim = int(hotword_dim)
            self.feature_dim = int(feature_dim)
            self.query = nn.Linear(speech_dim, inner_dim)
            self.key = nn.Linear(hotword_dim + feature_dim, inner_dim)
            self.value = nn.Linear(hotword_dim + feature_dim, inner_dim)
            # Dropout on values/output, not on probabilities used for BCE and diagnostics.
            # No projection biases: the no-bias slot remains exactly zero after V/out projections.
            self.attention = nn.MultiheadAttention(inner_dim, num_heads, dropout=0.0,
                                                   batch_first=True, bias=False)
            self.attention_dropout = nn.Dropout(dropout)
            self.gate_query = nn.Linear(inner_dim * 2, inner_dim)
            self.no_bias_key = nn.Parameter(torch.zeros(1, 1, inner_dim))
            self.gate_bias = nn.Parameter(torch.zeros(1))
            self.frame_gate_head = nn.Linear(inner_dim * 2, 1)
            self.output = nn.Linear(inner_dim, speech_dim, bias=False)
            nn.init.zeros_(self.output.weight)

        def forward(self, speech: Tensor, hotwords: Tensor, candidate_features: Tensor,
                    candidate_mask: Tensor | None = None, *, fuse: bool = False) -> ContextBiasOutput:
            """Return candidate gates and optional zero-init residual fusion.

            Shapes are ``speech[B,T,1024]``, ``hotwords[B,K,512]``,
            ``candidate_features[B,K,3]``, and ``candidate_mask[B,K]``.
            """
            if speech.ndim != 3 or speech.shape[-1] != self.speech_dim:
                raise ValueError(f"speech must have shape [B, T, {self.speech_dim}]")
            if hotwords.ndim != 3 or hotwords.shape[-1] != self.hotword_dim:
                raise ValueError(f"hotwords must have shape [B, K, {self.hotword_dim}]")
            batch, _, _ = speech.shape
            if speech.shape[1] == 0:
                raise ValueError("speech must contain at least one frame")
            if hotwords.shape[:2] != candidate_features.shape[:2] or candidate_features.shape[-1] != self.feature_dim:
                raise ValueError(f"candidate_features must have shape [B, K, {self.feature_dim}]")
            if hotwords.shape[0] != batch:
                raise ValueError("speech and hotword batch sizes differ")
            count = hotwords.shape[1]
            if count == 0:
                empty = speech.new_zeros((batch, 0))
                return ContextBiasOutput(empty, speech.new_ones((batch,)), speech,
                                         speech.new_zeros((*speech.shape[:2], 1)),
                                         speech.new_zeros((batch,)), speech.new_zeros((batch,)))
            if candidate_mask is None:
                candidate_mask = torch.ones((batch, count), dtype=torch.bool, device=speech.device)
            else:
                candidate_mask = candidate_mask.to(device=speech.device, dtype=torch.bool)
                if candidate_mask.shape != (batch, count):
                    raise ValueError("candidate_mask must have shape [B, K]")

            context = torch.cat((hotwords, candidate_features), dim=-1)
            queries = self.query(speech)
            keys = self.key(context)
            values = self.value(context)
            attention_keys = torch.cat((keys, self.no_bias_key.expand(batch, -1, -1)), dim=1)
            attention_values = torch.cat((values, values.new_zeros((batch, 1, values.shape[-1]))), dim=1)
            attention_mask = torch.cat(
                (candidate_mask, torch.ones((batch, 1), dtype=torch.bool, device=speech.device)), dim=1
            )
            attended, weights = self.attention(queries, attention_keys, attention_values,
                key_padding_mask=~attention_mask, need_weights=True, average_attn_weights=False)
            # weights[B, heads, T, K+1] are the actual pre-dropout probabilities.
            mass = weights.mean(dim=(1, 2))
            no_bias_mass = mass[:, -1]
            entropy = -(weights * weights.clamp_min(1e-9).log()).sum(dim=-1).mean(dim=(1, 2))
            attended = self.attention_dropout(attended)
            gate_query = self.gate_query(torch.cat((queries.mean(dim=1), attended.mean(dim=1)), dim=-1))
            gate_logits = torch.einsum("bd,bkd->bk", gate_query, keys) / keys.shape[-1] ** 0.5 + self.gate_bias
            candidate_gates = torch.sigmoid(gate_logits) * (1 - no_bias_mass[:, None]) * candidate_mask
            frame_gate = torch.sigmoid(self.frame_gate_head(torch.cat((queries, attended), dim=-1)))
            residual = self.output(attended) * frame_gate if fuse else torch.zeros_like(speech)
            biased_speech = speech + residual
            residual_norm = residual.float().square().sum(dim=-1).sqrt().mean(dim=1)
            return ContextBiasOutput(candidate_gates, no_bias_mass, biased_speech,
                                     frame_gate, entropy, residual_norm)

else:

    class ContextBiasCrossAttention:  # pragma: no cover
        """Import guard used when the optional PyTorch dependency is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise ImportError("ContextBiasCrossAttention requires PyTorch")
