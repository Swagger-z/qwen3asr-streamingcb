"""Qwen3-ASR contextual-biasing research package.

Legacy CTC modules keep their original import paths. The primary public
streaming API is exported below.
"""

from .contextual import (
    CandidateManager,
    CandidateInjectionSnapshot,
    CommitController,
    ContextualSessionConfig,
    ContextualStreamingSession,
    ContextBiasCrossAttention,
    GLCLAPCandidateProvider,
    HotwordCatalog,
    HotwordEntry,
    SparseTokenBias,
    StreamingResult,
)

__all__ = [
    "CandidateManager",
    "CandidateInjectionSnapshot",
    "CommitController",
    "ContextualSessionConfig",
    "ContextualStreamingSession",
    "ContextBiasCrossAttention",
    "GLCLAPCandidateProvider",
    "HotwordCatalog",
    "HotwordEntry",
    "SparseTokenBias",
    "StreamingResult",
]
