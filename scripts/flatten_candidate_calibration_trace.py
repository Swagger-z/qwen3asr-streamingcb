"""Flatten Phase-A prompt traces into the Platt-calibrator input schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def _records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected object")
                yield value


def _normalise(text: Any) -> str:
    return "".join(str(text).split())


def _language(value: Any) -> str:
    name = str(value or "zh").lower()
    return "zh" if name in {"zh", "chinese"} else name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    """Emit per-refresh scores and gold IDs without mixing dev_cal/select."""
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    refreshes = 0
    positive_hits = 0
    with output.open("w", encoding="utf-8") as writer:
        for input_name in args.input:
            for record in _records(Path(input_name)):
                gold_texts = {_normalise(item) for item in record.get("hotwords", ())}
                utt_id = str(record["utt_id"])
                language = _language(record.get("language"))
                for event in record.get("events", ()):
                    candidates = list(event.get("candidates", ()))
                    positive_ids = [
                        str(candidate["id"])
                        for candidate in candidates
                        if _normalise(candidate.get("text", candidate.get("variant", "")))
                        in gold_texts
                    ]
                    hits = [
                        {"id": str(candidate["id"]),
                         "raw_score": float(candidate["raw_score"]),
                         "language": language}
                        for candidate in candidates
                    ]
                    writer.write(json.dumps({"utt_id": utt_id, "language": language,
                                             "positive_ids": positive_ids, "hits": hits},
                                            ensure_ascii=False) + "\n")
                    refreshes += 1
                    positive_hits += len(positive_ids)
    print(json.dumps({"refreshes": refreshes, "positive_hits": positive_hits},
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
