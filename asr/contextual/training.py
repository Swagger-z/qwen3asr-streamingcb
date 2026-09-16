"""Loss and curriculum primitives shared by contextual sidecar trainers."""

from __future__ import annotations

import hashlib
from typing import Any


def apply_teacher_forced_trie_bias(logits: Any, gates: Any, edges: Any, weights: Any,
                                  *, base_bonus: float = 2.0, max_bonus: float = 4.0) -> Any:
    """Differentiable request-local trie bonuses on frozen logits[B,L,V].

    Cache entries edges[N,4] are (batch, logit-position, candidate, next-token).
    A logit at t predicts labels[t+1]. Edges must be built from transcript-only
    teacher-forced prefixes, never prompt tokens. weights[N] is calibrated
    confidence times catalog weight; multiple candidates for a token use max.
    Empty edges are exact no-op. Negative/invalid/nonfinite inputs fail closed.
    """
    import torch

    if logits.ndim != 3 or gates.ndim != 2 or gates.shape[0] != logits.shape[0]:
        raise ValueError("expected logits[B,L,V] and gates[B,K]")
    if edges.ndim != 2 or edges.shape[1] != 4 or weights.shape != (edges.shape[0],):
        raise ValueError("expected edges[N,4] and weights[N]")
    if edges.dtype != torch.long:
        raise ValueError("edges must use int64 indices")
    if not 0 <= base_bonus <= 4 or not 0 <= max_bonus <= 4:
        raise ValueError("bonus constants must be in [0,4]")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("weights must be finite and nonnegative")
    if not torch.isfinite(gates).all() or (gates < 0).any() or (gates > 1).any():
        raise ValueError("gates must be in [0,1]")
    if not edges.numel() or base_bonus == 0:
        return logits
    batch, length, vocab = logits.shape
    limits = edges.new_tensor([batch, length, gates.shape[1], vocab])
    if (edges < 0).any() or (edges >= limits).any():
        raise ValueError("trie edge outside tensor bounds")
    b, t, k, v = edges.unbind(dim=1)
    values = (base_bonus * gates[b, k] * weights).clamp(max=max_bonus)
    indices, inverse = torch.unique((b * length + t) * vocab + v, return_inverse=True)
    bonuses = values.new_zeros(indices.shape).scatter_reduce(0, inverse, values, reduce="amax", include_self=True)
    result = logits.clone().reshape(-1)
    result[indices] = result[indices] + bonuses.to(logits.dtype)
    return result.reshape_as(logits)


def curriculum_bucket(example_id: str, epoch: int, stage: str) -> str:
    """Choose a deterministic candidate source according to the paper curriculum."""
    value = int(hashlib.sha256(f"{example_id}:{epoch}:{stage}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if stage == "warmup":
        return "oracle_hard_negative" if value < 0.50 else ("all_negative" if value < 0.75 else "empty")
    if stage == "retrieval_aware":
        if value < 0.60:
            return "frozen_top50"
        if value < 0.80:
            return "frozen_top50_plus_missed_positive"
        return "all_negative" if value < 0.90 else "empty"
    if stage == "frozen_trace":
        return "frozen_top50"
    raise ValueError(f"unknown curriculum stage: {stage}")


def contextual_sidecar_loss(asr_ce: Any, candidate_gates: Any, candidate_labels: Any,
                            candidate_mask: Any, no_bias_mass: Any, current_logits: Any,
                            baseline_logits: Any, non_hotword_mask: Any, *,
                            auxiliary_weight: float = 0.1, kl_weight: float = 1.0) -> tuple[Any, dict[str, Any]]:
    """Combine visible ASR CE, candidate/no-bias BCE, and safety KL."""
    import torch
    from torch.nn import functional as F

    mask = candidate_mask.to(dtype=torch.bool)
    if mask.any():
        candidate_bce = F.binary_cross_entropy(candidate_gates[mask], candidate_labels.to(candidate_gates.dtype)[mask])
    else:
        candidate_bce = candidate_gates.sum() * 0
    no_positive = ~(candidate_labels.to(dtype=torch.bool) & mask).any(dim=1)
    no_bias_bce = F.binary_cross_entropy(no_bias_mass, no_positive.to(no_bias_mass.dtype))
    auxiliary = candidate_bce + no_bias_bce
    log_current = F.log_softmax(current_logits.float(), dim=-1)
    baseline = F.softmax(baseline_logits.detach().float(), dim=-1)
    token_kl = F.kl_div(log_current, baseline, reduction="none").sum(dim=-1)
    safety_mask = non_hotword_mask.to(dtype=torch.bool)
    safety_kl = token_kl[safety_mask].mean() if safety_mask.any() else token_kl.sum() * 0
    total = asr_ce + auxiliary_weight * auxiliary + kl_weight * safety_kl
    return total, {"asr_ce": asr_ce.detach(), "candidate_bce": candidate_bce.detach(),
                   "no_bias_bce": no_bias_bce.detach(), "safety_kl": safety_kl.detach()}
