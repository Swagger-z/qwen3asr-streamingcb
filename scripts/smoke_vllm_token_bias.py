"""Start the pinned vLLM engine with the repository-local token-bias adapter."""

from __future__ import annotations

import argparse

from asr.backends.qwen3 import QwenVLLMBackend
from asr.contextual.catalog import HotwordCatalog
from asr.contextual.token_bias import SparseTokenBias
from asr.contextual.types import HotwordEntry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.2)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--decode-silence", action="store_true",
                        help="also verify K=0 parity and one non-empty request")
    args = parser.parse_args()
    backend = QwenVLLMBackend.from_pretrained(
        model=args.model, contextual_token_bias_adapter=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len, max_new_tokens=8,
    )
    print("ENGINE_ADAPTER_OK", backend.contextual_token_bias_adapter, backend.TOKEN_BIAS_ADAPTER)
    if args.decode_silence:
        audio = [0.0] * 8000
        catalog = HotwordCatalog([HotwordEntry("smoke", "测试")])
        bias = SparseTokenBias(catalog, backend.tokenizer)
        baseline = backend.decode_accumulated(audio, context="", prefix_text="")
        empty = backend.decode_accumulated(
            audio, context="", prefix_text="", logits_processor=bias.processor({})
        )
        if baseline != empty:
            raise RuntimeError(f"K=0 output parity failed: {baseline!r} != {empty!r}")
        backend.decode_accumulated(
            audio, context="", prefix_text="", logits_processor=bias.processor({"smoke": 1.0})
        )
        print("ENGINE_REQUEST_OK", "K0_PARITY", baseline.raw_text)


if __name__ == "__main__":
    main()
