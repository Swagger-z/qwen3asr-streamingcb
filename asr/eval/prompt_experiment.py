"""Dependency-free, causal scheduling and bounded commitment for Phase A."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence


POLICIES = ("session-static", "raw-dynamic", "sticky-dynamic")


def ranked_candidates(candidates: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Validate and copy one complete Top-50 refresh; never silently deduplicate."""
    result = []
    seen = set()
    for item in candidates:
        key, text = str(item["id"]), str(item["text"]).strip()
        rank = int(item["rank"])
        if not key or not text or key in seen or rank < 1:
            raise ValueError("candidates require unique IDs, nonempty text and positive ranks")
        seen.add(key)
        result.append({**item, "id": key, "text": text, "rank": rank})
    if len(result) > 50:
        raise ValueError("a refresh must contain at most 50 candidates")
    return tuple(sorted(result, key=lambda x: (x["rank"], x["id"])))


def render_prompt(candidates: Iterable[dict[str, Any]], k: int) -> str:
    """Render unique, rank-ordered phrases using the fixed Phase A template."""
    if not 0 <= k <= 50:
        raise ValueError("K must be between 0 and 50")
    selected = ranked_candidates(candidates)[:k]
    return "Hotwords: " + "; ".join(x["text"] for x in selected) if selected else ""


class StickyPromptState:
    """Observe retrieval refreshes once; expire using retrieval audio timestamps."""

    def __init__(self, ttl_ms: int = 4000) -> None:
        if ttl_ms <= 0:
            raise ValueError("TTL must be positive")
        self.ttl_ms = ttl_ms
        self.items: dict[str, tuple[dict[str, Any], int]] = {}
        self.last_refresh_ms = -1

    def at(self, cutoff_ms: float) -> tuple[dict[str, Any], ...]:
        """Read a bounded snapshot without extending any candidate's lifetime."""
        self.items = {key: value for key, value in self.items.items() if cutoff_ms < value[1]}
        return tuple(dict(x[0]) for x in sorted(self.items.values(), key=lambda x: (x[0]["rank"], x[0]["id"])))

    def update(self, candidates: Iterable[dict[str, Any]], cutoff_ms: int) -> tuple[dict[str, Any], ...]:
        """Accept exactly one new refresh (including empty refreshes)."""
        if cutoff_ms <= self.last_refresh_ms:
            raise ValueError("retrieval refresh timestamps must strictly increase")
        ranked = ranked_candidates(candidates)
        self.at(cutoff_ms)
        for item in ranked:
            self.items[item["id"]] = (item, cutoff_ms + self.ttl_ms)
        # Current retrieval entries take priority; retain old entries only in free slots.
        live = sorted(self.items, key=lambda key: (
            self.items[key][1] != cutoff_ms + self.ttl_ms,
            self.items[key][0]["rank"], key))[:50]
        self.items = {key: self.items[key] for key in live}
        self.last_refresh_ms = cutoff_ms
        return self.at(cutoff_ms)


class PromptSchedule:
    """Replay frozen refreshes causally, independently of ASR chunk size.

    Session-static freezes the *first available* refresh, even if empty. A
    candidate list known before audio must explicitly have cutoff zero.
    """

    def __init__(self, trace: Sequence[dict[str, Any]], policy: str) -> None:
        if policy not in POLICIES:
            raise ValueError("unknown prompt policy")
        self.trace = []
        previous = -1
        for record in trace:
            cutoff = record["audio_cutoff_ms"]
            if not isinstance(cutoff, int) or cutoff < 0 or cutoff <= previous:
                raise ValueError("trace cutoffs must be nonnegative, strictly increasing integer ms")
            self.trace.append((cutoff, ranked_candidates(record["candidates"])))
            previous = cutoff
        if not self.trace:
            raise ValueError("missing utterance trace; use explicit empty refreshes for K=0")
        self.policy = policy
        self.cursor = 0
        self.raw: tuple[dict[str, Any], ...] = ()
        self.static: tuple[dict[str, Any], ...] | None = None
        self.sticky = StickyPromptState()
        self.last_cutoff = -1.0

    def at(self, cutoff_ms: float) -> tuple[dict[str, Any], ...]:
        """Consume all unseen refreshes up to this decode, never future refreshes."""
        if not math.isfinite(cutoff_ms) or cutoff_ms < self.last_cutoff:
            raise ValueError("decode audio time must be finite and monotonic")
        while self.cursor < len(self.trace) and self.trace[self.cursor][0] <= cutoff_ms:
            stamp, self.raw = self.trace[self.cursor]
            self.sticky.update(self.raw, stamp)
            if self.static is None:
                self.static = self.raw
            self.cursor += 1
        self.last_cutoff = cutoff_ms
        selected = (self.static or ()) if self.policy == "session-static" else (
            self.sticky.at(cutoff_ms) if self.policy == "sticky-dynamic" else self.raw)
        return tuple(dict(item) for item in selected)


def encode_transcript(tokenizer: Any, text: str) -> list[int]:
    """Canonical transcript tokens, explicitly excluding added special tokens."""
    return list(map(int, tokenizer.encode(text, add_special_tokens=False)))


def common_prefix(left: Sequence[Any], right: Sequence[Any]) -> int:
    """Length of a common sequence prefix."""
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


class BoundedTranscriptState:
    """Append-only text commitment with token-bounded rollback, including warmup.

    Text is the invariant because BPE retokenization may merge across an append
    boundary. Revision tokens use canonical retokenization, not sampled IDs.
    This is an explicit controlled baseline, not official-streaming parity.
    """

    def __init__(self, tokenizer: Any, rollback_tokens: int = 5,
                 max_rollback_tokens: int = 32, unfixed_chunks: int = 2) -> None:
        if not 0 <= rollback_tokens <= max_rollback_tokens <= 32 or unfixed_chunks < 0:
            raise ValueError("require 0 <= rollback <= maximum <= 32 and nonnegative warmup")
        self.tokenizer = tokenizer
        self.rollback_tokens = rollback_tokens
        self.maximum = max_rollback_tokens
        self.unfixed_chunks = unfixed_chunks
        self.raw = ""
        self.ids: list[int] = []
        self.committed = ""
        self.calls = 0

    def prefix(self) -> tuple[str, int]:
        """Commit a Unicode-safe prefix or reject an impossible rollback bound."""
        n = len(self.ids)
        lower = max(0, n - self.maximum)
        desired = max(lower, 0 if self.calls < self.unfixed_chunks else n - self.rollback_tokens)
        # Search backwards first to avoid committing an incomplete UTF-8 token;
        # if a previous commitment constrains it, preserve more tokens instead.
        for cut in list(range(desired, lower - 1, -1)) + list(range(desired + 1, n + 1)):
            prefix = self.tokenizer.decode(self.ids[:cut], skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)
            if "\ufffd" not in prefix and self.raw.startswith(prefix) and prefix.startswith(self.committed):
                self.committed = prefix
                return prefix, n - cut
        raise RuntimeError("no Unicode-safe committed prefix within rollback bound")

    def accept(self, raw_text: str) -> dict[str, int]:
        """Verify the retained prefix before recording a new partial hypothesis."""
        if not raw_text.startswith(self.committed):
            raise RuntimeError("backend rewrote committed transcript prefix")
        ids = encode_transcript(self.tokenizer, raw_text)
        result = {"revision_tokens": len(self.ids) - common_prefix(self.ids, ids),
                  "revision_chars": len(self.raw) - common_prefix(self.raw, raw_text)}
        self.raw, self.ids = raw_text, ids
        self.calls += 1
        return result
