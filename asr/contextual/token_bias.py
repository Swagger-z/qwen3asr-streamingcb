"""Request-local sparse Aho--Corasick token-trie logit biasing."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable, Mapping, Sequence

from .catalog import HotwordCatalog, TokenizerLike
from .injection import CandidateInjectionSnapshot
from .trie import TokenTrie


class SparseTokenBias:
    """Calculate sparse next-token bonuses from a bounded candidate trie."""

    def __init__(self, catalog: HotwordCatalog, tokenizer: TokenizerLike,
                 enabled_ids: Iterable[str] | None = None, base_bonus: float = 2.0,
                 max_bonus: float = 4.0, cache_size: int = 16) -> None:
        if cache_size <= 0:
            raise ValueError("cache_size must be positive")
        self.catalog = catalog
        self.tokenizer = tokenizer
        self.enabled_ids = set(enabled_ids) if enabled_ids is not None else set(catalog.entries)
        self.base_bonus = float(base_bonus)
        self.max_bonus = float(max_bonus)
        self.cache_size = int(cache_size)
        self._trie_cache: OrderedDict[tuple[str, tuple[str, ...]], tuple[TokenTrie, int]] = OrderedDict()
        self.trie, self.max_hotword_tokens = self._trie_for(self.enabled_ids)

    def update_catalog(self, catalog: HotwordCatalog, enabled_ids: Iterable[str]) -> None:
        """Replace catalog/filter state and invalidate cached small tries."""
        self.catalog = catalog
        self.enabled_ids = set(enabled_ids)
        self._trie_cache.clear()
        self.trie, self.max_hotword_tokens = self._trie_for(self.enabled_ids)

    def _trie_for(self, candidate_ids: Iterable[str]) -> tuple[TokenTrie, int]:
        selected = tuple(sorted(set(candidate_ids) & self.enabled_ids & set(self.catalog.entries)))
        key = (self.catalog.version, selected)
        cached = self._trie_cache.get(key)
        if cached is not None:
            self._trie_cache.move_to_end(key)
            return cached
        trie = self.catalog.token_trie(self.tokenizer, selected)
        max_tokens = max((len(path) for path, _ in trie.iter_paths()), default=0)
        value = (trie, max_tokens)
        self._trie_cache[key] = value
        while len(self._trie_cache) > self.cache_size:
            self._trie_cache.popitem(last=False)
        return value

    def biases(self, output_token_ids: Sequence[int], confidence_by_id: Mapping[str, float], *,
               gate_by_id: Mapping[str, float] | None = None,
               seed_token_ids: Sequence[int] = (), candidate_ids: Iterable[str] | None = None,
               trie: TokenTrie | None = None, max_hotword_tokens: int | None = None) -> dict[int, float]:
        """Return capped bonuses at the AC state seeded only by transcript tokens."""
        if self.base_bonus == 0 or not confidence_by_id:
            return {}
        selected_ids = tuple(candidate_ids) if candidate_ids is not None else tuple(confidence_by_id)
        if trie is None:
            trie, inferred_max = self._trie_for(selected_ids)
        else:
            inferred_max = max((len(path) for path, _ in trie.iter_paths()), default=0)
        path_limit = inferred_max if max_hotword_tokens is None else int(max_hotword_tokens)
        seed_limit = max(0, path_limit - 1)
        state_ids = list(seed_token_ids[-seed_limit:]) if seed_limit else []
        state_ids.extend(output_token_ids)
        node = 0
        for token_id in state_ids:
            node = trie.step(node, int(token_id))
        gates = gate_by_id or {}
        result: dict[int, float] = {}
        for child_token, child_node in trie.continuations(node).items():
            best = 0.0
            for hotword_id in trie.candidate_ids(child_node, limit=50):
                confidence = max(0.0, min(1.0, float(confidence_by_id.get(hotword_id, 0.0))))
                gate = max(0.0, min(1.0, float(gates.get(hotword_id, 1.0))))
                weighted = self.base_bonus * confidence * gate * self.catalog.weight(hotword_id)
                best = max(best, weighted)
            if best > 0:
                result[int(child_token)] = min(self.max_bonus, best)
        return result

    def processor(self, confidence_by_id: Mapping[str, float] | None = None, *,
                  candidate_snapshot: CandidateInjectionSnapshot | None = None,
                  gate_by_id: Mapping[str, float] | None = None,
                  seed_token_ids: Sequence[int] = ()) -> "VLLMTokenTrieLogitsProcessor":
        """Create an isolated processor snapshot for one decode refresh."""
        confidence = dict(confidence_by_id or {})
        gates = dict(gate_by_id or {})
        if candidate_snapshot is not None:
            selected = candidate_snapshot.bias_candidates()
            confidence = {item.id: item.calibrated_confidence for item in selected}
            snapshot_gates = {item.id: item.learned_gate for item in selected}
            snapshot_gates.update(gates)
            gates = snapshot_gates
        candidate_ids = tuple(sorted(confidence))
        trie, max_tokens = self._trie_for(candidate_ids)
        return VLLMTokenTrieLogitsProcessor(self, confidence, gates,
            tuple(int(item) for item in seed_token_ids), candidate_ids, trie, max_tokens)


class VLLMTokenTrieLogitsProcessor:
    """Callable request processor with no process-global candidate state."""

    def __init__(self, bias: SparseTokenBias, confidence_by_id: Mapping[str, float],
                 gate_by_id: Mapping[str, float], seed_token_ids: Sequence[int],
                 candidate_ids: Sequence[str], trie: TokenTrie, max_hotword_tokens: int) -> None:
        self.bias = bias
        self.confidence_by_id = dict(confidence_by_id)
        self.gate_by_id = dict(gate_by_id)
        self.seed_token_ids = tuple(seed_token_ids)
        self.candidate_ids = tuple(candidate_ids)
        self.trie = trie
        self.max_hotword_tokens = int(max_hotword_tokens)

    @property
    def enabled(self) -> bool:
        """Whether this request can change any token logit."""
        return bool(self.confidence_by_id) and self.bias.base_bonus != 0

    def bonuses(self, output_ids: Sequence[int]) -> dict[int, float]:
        """Expose sparse bonuses for traces and vLLM adapters."""
        return self.bias.biases(output_ids, self.confidence_by_id,
            gate_by_id=self.gate_by_id, seed_token_ids=self.seed_token_ids,
            candidate_ids=self.candidate_ids, trie=self.trie,
            max_hotword_tokens=self.max_hotword_tokens)

    def to_vllm_extra_args(self) -> dict[str, Any]:
        """Serialize this request without process-global candidate state."""
        bonus_by_id = {
            hotword_id: min(
                self.bias.max_bonus,
                self.bias.base_bonus
                * max(0.0, min(1.0, self.confidence_by_id.get(hotword_id, 0.0)))
                * max(0.0, min(1.0, self.gate_by_id.get(hotword_id, 1.0)))
                * self.bias.catalog.weight(hotword_id),
            )
            for hotword_id in self.candidate_ids
        }
        paths = [
            {"token_ids": [int(token) for token in path], "candidate_id": hotword_id}
            for path, hotword_id in self.trie.iter_paths()
            if bonus_by_id.get(hotword_id, 0.0) > 0
        ]
        return {
            "contextual_token_bias": {
                "paths": paths,
                "bonus_by_id": bonus_by_id,
                "seed_token_ids": list(self.seed_token_ids),
                "max_hotword_tokens": self.max_hotword_tokens,
            }
        }

    def selected_token_trace(self, generated_ids: Sequence[int]) -> tuple[dict[str, Any], ...]:
        """Reconstruct which emitted tokens had a non-zero configured bonus."""
        records: list[dict[str, Any]] = []
        prefix: list[int] = []
        for position, token_id in enumerate(generated_ids):
            bonus = self.bonuses(prefix).get(int(token_id), 0.0)
            if bonus > 0:
                records.append({"position": position, "token_id": int(token_id), "bonus": bonus})
            prefix.append(int(token_id))
        return tuple(records)

    def __call__(self, *args: Any) -> Any:
        """Apply sparse in-place bonuses and return the logits object."""
        if len(args) == 2:
            output_ids, logits = args
        elif len(args) == 3:
            _, output_ids, logits = args  # Prompt IDs are intentionally ignored.
        else:
            raise TypeError("expected (output_ids, logits) or (prompt_ids, output_ids, logits)")
        for token_id, bonus in self.bonuses(output_ids).items():
            logits[token_id] = logits[token_id] + bonus
        return logits

    def is_argmax_invariant(self) -> bool:
        """Return false because biasing may change greedy output."""
        return False


class TransformersTokenTrieLogitsProcessor:
    """Apply request-local trie bonuses through the Transformers API.

    ``input_ids`` has shape ``[B, prompt + generated]`` and ``scores`` has
    shape ``[B, vocab]``.  Prompt tokens are removed before consulting the
    trie, so chat instructions and audio placeholders can never activate a
    hotword path.  One immutable request processor is required per batch row;
    beam expansion is intentionally unsupported because the formal offline
    experiments use deterministic greedy decoding.
    """

    def __init__(self, processors: VLLMTokenTrieLogitsProcessor |
                 Sequence[VLLMTokenTrieLogitsProcessor],
                 prompt_lengths: int | Sequence[int]) -> None:
        if isinstance(processors, VLLMTokenTrieLogitsProcessor):
            processors = (processors,)
        if isinstance(prompt_lengths, int):
            prompt_lengths = (prompt_lengths,)
        self.processors = tuple(processors)
        self.prompt_lengths = tuple(int(value) for value in prompt_lengths)
        if not self.processors or len(self.processors) != len(self.prompt_lengths):
            raise ValueError("one processor and prompt length are required per batch row")
        if any(value < 0 for value in self.prompt_lengths):
            raise ValueError("prompt lengths must be non-negative")

    @property
    def enabled(self) -> bool:
        """Whether any row can change a token logit."""
        return any(processor.enabled for processor in self.processors)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        """Return scores with sparse bonuses applied in place."""
        if not self.enabled:
            return scores
        if getattr(input_ids, "ndim", None) != 2 or getattr(scores, "ndim", None) != 2:
            raise ValueError("expected input_ids[B,L] and scores[B,V]")
        batch = int(input_ids.shape[0])
        if int(scores.shape[0]) != batch or batch != len(self.processors):
            raise ValueError("batch size must match request-local processors")
        for row, (processor, prompt_length) in enumerate(
                zip(self.processors, self.prompt_lengths)):
            length = int(input_ids.shape[1])
            if prompt_length > length:
                raise ValueError("prompt length exceeds current input length")
            if not processor.enabled:
                continue
            generated = input_ids[row, prompt_length:].tolist()
            for token_id, bonus in processor.bonuses(generated).items():
                if token_id < 0 or token_id >= int(scores.shape[1]):
                    raise ValueError(f"biased token ID outside vocabulary: {token_id}")
                scores[row, token_id] = scores[row, token_id] + bonus
        return scores
