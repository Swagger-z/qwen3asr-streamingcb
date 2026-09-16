"""Contextual biasing primitives for streaming LLM-ASR.

The package is intentionally independent from the Qwen and vLLM runtimes so
that retrieval, commitment, and tracing behavior can be tested on CPU.
"""

from .candidates import CandidateManager
from .catalog import HotwordCatalog
from .commit import CommitController
from .glclap import (
    AccumulatedAudioRetrievalSession,
    AudioEncoding,
    HotwordEmbeddingIndex,
    RetrievalBatch,
    RetrievalHit,
)
from .glclap_model import (
    GLCLAPAdapters,
    GLCLAPRetrieverModel,
    QwenGLCLAPEncoder,
)
from .injection import (
    CandidateInjectionSnapshot,
    GLCLAPCandidateProvider,
    InjectionCandidate,
    PlattCalibrator,
    StreamingCandidateProvider,
    load_platt_calibrators,
)
from .cross_attention import ContextBiasCrossAttention, ContextBiasOutput
from .cross_attention_runtime import CandidateGateRuntime, TorchCandidateGateRuntime
from .transformers_fusion import Qwen3ASRContextBiasForConditionalGeneration
from .sidecar_checkpoint import (
    SidecarCheckpointMetadata,
    load_sidecar_checkpoint,
    save_sidecar_checkpoint,
)
from .retriever import AhoCorasickRetriever, CTCPosteriorTrieRetriever
from .session import ContextualSessionConfig, ContextualStreamingSession
from .token_bias import SparseTokenBias
from .types import (
    CandidateEvidence,
    CandidateSnapshot,
    CandidateStatus,
    HotwordEntry,
    ProbeChunk,
    RetrievalUpdate,
    StreamingResult,
    RetrieverState,
)

__all__ = [
    "AhoCorasickRetriever",
    "AccumulatedAudioRetrievalSession",
    "AudioEncoding",
    "CTCPosteriorTrieRetriever",
    "CandidateEvidence",
    "CandidateInjectionSnapshot",
    "CandidateManager",
    "CandidateSnapshot",
    "CandidateStatus",
    "CommitController",
    "ContextBiasCrossAttention",
    "ContextBiasOutput",
    "CandidateGateRuntime",
    "ContextualSessionConfig",
    "ContextualStreamingSession",
    "HotwordCatalog",
    "HotwordEmbeddingIndex",
    "HotwordEntry",
    "GLCLAPAdapters",
    "GLCLAPRetrieverModel",
    "GLCLAPCandidateProvider",
    "InjectionCandidate",
    "PlattCalibrator",
    "ProbeChunk",
    "QwenGLCLAPEncoder",
    "Qwen3ASRContextBiasForConditionalGeneration",
    "RetrievalBatch",
    "RetrievalHit",
    "RetrievalUpdate",
    "StreamingResult",
    "RetrieverState",
    "SparseTokenBias",
    "SidecarCheckpointMetadata",
    "StreamingCandidateProvider",
    "TorchCandidateGateRuntime",
    "load_sidecar_checkpoint",
    "load_platt_calibrators",
    "save_sidecar_checkpoint",
]
