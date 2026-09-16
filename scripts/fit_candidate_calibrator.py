"""Fit language-specific Platt calibrators from frozen retrieval traces."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def split_name(utterance_id: str) -> str:
    """Assign utterances deterministically to dev_cal=30% or dev_select=70%."""
    bucket = int(hashlib.sha256(utterance_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "dev_cal" if bucket < 30 else "dev_select"


def fit_platt(scores: Iterable[float], labels: Iterable[int], *,
              l2: float = 1e-4, iterations: int = 100) -> tuple[float, float]:
    """Fit ``sigmoid(slope * score + intercept)`` with damped Newton steps."""
    x = np.asarray(tuple(scores), dtype=np.float64)
    y = np.asarray(tuple(labels), dtype=np.float64)
    if len(x) != len(y) or not len(x):
        raise ValueError("scores and labels must be non-empty and aligned")
    if set(y.tolist()) - {0.0, 1.0} or len(set(y.tolist())) < 2:
        raise ValueError("Platt fitting requires both positive and negative labels")
    design = np.column_stack((x, np.ones_like(x)))
    weights = np.zeros(2, dtype=np.float64)
    for _ in range(iterations):
        logits = np.clip(design @ weights, -40, 40)
        probability = 1.0 / (1.0 + np.exp(-logits))
        gradient = design.T @ (probability - y) + l2 * np.array([weights[0], 0.0])
        variance = np.maximum(probability * (1.0 - probability), 1e-8)
        hessian = design.T @ (design * variance[:, None]) + np.diag((l2, 1e-8))
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(weights[0]), float(weights[1])


def _records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected object")
                yield value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL with utt_id, hits, and positive_ids")
    parser.add_argument("--output", required=True)
    parser.add_argument("--l2", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    """Fit only on dev_cal and save the untouched dev_select IDs."""
    args = parse_args()
    source = Path(args.input)
    by_language: dict[str, tuple[list[float], list[int]]] = {}
    select_ids: set[str] = set()
    cal_ids: set[str] = set()
    for record in _records(source):
        utt_id = str(record.get("utt_id") or record.get("id"))
        if split_name(utt_id) == "dev_select":
            select_ids.add(utt_id)
            continue
        cal_ids.add(utt_id)
        positives = {str(item) for item in record.get("positive_ids", record.get("hotword_ids", ())) }
        for hit in record.get("hits", ()):
            language = str(hit.get("language", record.get("language", "")))
            scores, labels = by_language.setdefault(language, ([], []))
            scores.append(float(hit.get("raw_score", hit.get("score"))))
            labels.append(int(str(hit.get("id", hit.get("hotword_id"))) in positives))
    calibrators = {}
    for language, (scores, labels) in sorted(by_language.items()):
        slope, intercept = fit_platt(scores, labels, l2=args.l2)
        calibrators[language] = {
            "slope": slope, "intercept": intercept, "language": language,
            "version": "platt-v1", "example_count": len(scores),
        }
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = {
        "format_version": "candidate-calibrator-v1",
        "input_sha256": digest,
        "split": {"method": "sha256_mod_100", "dev_cal_percent": 30,
                  "dev_cal_ids": sorted(cal_ids), "dev_select_ids": sorted(select_ids)},
        "calibrators": calibrators,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
