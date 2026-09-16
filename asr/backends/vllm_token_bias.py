"""vLLM 0.14 V1 adapter for request-local contextual token bias."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from asr.contextual.trie import TokenTrie

try:  # Imported only by a vLLM worker when explicitly registered.
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor
except ImportError:  # pragma: no cover
    AdapterLogitsProcessor = object  # type: ignore[assignment,misc]


class _RequestTokenBias:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.trie = TokenTrie()
        for item in payload.get("paths", ()):
            path = tuple(int(token) for token in item["token_ids"])
            if path:
                self.trie.add(path, str(item["candidate_id"]))
        self.trie.build_failure_links()
        self.bonus_by_id = {str(key): float(value) for key, value in payload.get("bonus_by_id", {}).items()}
        max_tokens = int(payload.get("max_hotword_tokens", 0))
        seed_limit = max(0, max_tokens - 1)
        seed = tuple(int(token) for token in payload.get("seed_token_ids", ()))
        self.seed_token_ids = seed[-seed_limit:] if seed_limit else ()

    def __call__(self, output_ids: Sequence[int], logits: Any) -> Any:
        node = 0
        for token_id in (*self.seed_token_ids, *output_ids):
            node = self.trie.step(node, int(token_id))
        for child_token, child_node in self.trie.nodes[node].children.items():
            bonus = max(
                (self.bonus_by_id.get(item, 0.0) for item in self.trie.candidate_ids(child_node, limit=50)),
                default=0.0,
            )
            if bonus > 0:
                logits[int(child_token)] = logits[int(child_token)] + bonus
        return logits


class ContextualTokenBiasLogitsProcessor(AdapterLogitsProcessor):  # type: ignore[misc]
    """Registered once per engine; instantiate state from each request payload."""

    EXTRA_ARGS_KEY = "contextual_token_bias"

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        payload = (sampling_params.extra_args or {}).get(cls.EXTRA_ARGS_KEY)
        if payload is not None and not isinstance(payload, Mapping):
            raise ValueError(f"{cls.EXTRA_ARGS_KEY} must be a mapping")

    def new_req_logits_processor(self, params: Any) -> _RequestTokenBias | None:
        payload = (params.extra_args or {}).get(self.EXTRA_ARGS_KEY)
        if not payload or not payload.get("paths"):
            return None
        return _RequestTokenBias(payload)

    def is_argmax_invariant(self) -> bool:
        return False
