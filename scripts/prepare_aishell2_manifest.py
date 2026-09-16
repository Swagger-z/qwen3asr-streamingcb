"""Fast AISHELL-2 preparation for large-scale datasets.

Strategy:
- Do NOT copy audio that is already 16 kHz / mono / PCM16.
- Only convert audio that actually needs normalization.
- Process audio in parallel.
- Skip corrupted/empty audio instead of aborting the whole job.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr.contextual.catalog_prep import sha256_file, write_jsonl


TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2


def _probe_wav(path: str):
    """Fast WAV header probe."""

    try:
        with wave.open(path, "rb") as reader:
            sample_rate = reader.getframerate()
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            frames = reader.getnframes()

        if frames <= 0:
            return None, "empty WAV"

        return (
            sample_rate,
            channels,
            sample_width,
            frames,
        ), None

    except (wave.Error, EOFError, OSError) as exc:
        return None, f"invalid WAV: {exc}"


def _process_one_audio(task):
    """Probe and normalize one audio file if necessary."""

    key, source_str, target_str = task

    info, error = _probe_wav(source_str)

    if error is not None:
        return {
            "key": key,
            "ok": False,
            "source": source_str,
            "reason": error,
        }

    sample_rate, channels, sample_width, _ = info

    # ============================================================
    # FAST PATH
    #
    # Already normalized:
    # directly use original audio.
    #
    # This avoids copying potentially hundreds of thousands of WAVs.
    # ============================================================

    if (
        sample_rate == TARGET_SAMPLE_RATE
        and channels == TARGET_CHANNELS
        and sample_width == TARGET_SAMPLE_WIDTH
    ):
        return {
            "key": key,
            "ok": True,
            "path": source_str,
            "converted": False,
        }

    # ============================================================
    # Slow path: conversion required
    # ============================================================

    target = Path(target_str)

    # Resume existing conversion.
    if target.exists():
        info, error = _probe_wav(str(target))

        if error is None:
            sr, ch, sw, frames = info

            if (
                sr == TARGET_SAMPLE_RATE
                and ch == TARGET_CHANNELS
                and sw == TARGET_SAMPLE_WIDTH
                and frames > 0
            ):
                return {
                    "key": key,
                    "ok": True,
                    "path": str(target),
                    "converted": True,
                    "reused": True,
                }

        try:
            target.unlink()
        except OSError:
            pass

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        source_str,
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(target),
    ]

    try:
        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    except Exception as exc:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass

        return {
            "key": key,
            "ok": False,
            "source": source_str,
            "reason": f"ffmpeg failure: {exc}",
        }

    # Don't perform another expensive full validation.
    # ffmpeg success + non-empty file is usually enough.
    try:
        if not target.exists() or target.stat().st_size <= 44:
            raise RuntimeError("empty converted WAV")
    except OSError as exc:
        return {
            "key": key,
            "ok": False,
            "source": source_str,
            "reason": str(exc),
        }

    return {
        "key": key,
        "ok": True,
        "path": str(target),
        "converted": True,
        "reused": False,
    }


def _build_source_index(
    roots: list[Path],
) -> dict[str, Path]:
    """Build WAV stem -> path index without opening audio files."""

    index = {}

    for root in roots:

        if not root.exists():
            raise ValueError(
                f"WAV root does not exist: {root}"
            )

        print(
            f"[INFO] scanning WAV root: {root}",
            file=sys.stderr,
        )

        for path in root.rglob("*.wav"):

            key = path.stem

            if key in index:
                raise ValueError(
                    f"duplicate WAV stem {key!r}: "
                    f"{index[key]} and {path}"
                )

            index[key] = path.resolve()

    if not index:
        raise ValueError("no WAV files found")

    print(
        f"[INFO] discovered {len(index):,} WAV files",
        file=sys.stderr,
    )

    return index


def _prepare_audio_parallel(
    source_index: dict[str, Path],
    resampled_root: Path,
    workers: int,
):
    """Probe/convert audio using multiple worker processes."""

    tasks = []

    for key, source in source_index.items():

        target = (
            resampled_root
            / f"{key}.wav"
        )

        tasks.append(
            (
                key,
                str(source),
                str(target),
            )
        )

    audio_index = {}
    rejected = []

    converted = 0
    reused = 0
    original_16k = 0

    total = len(tasks)

    # chunksize is very important for 1M tiny tasks.
    #
    # Sending one task at a time to multiprocessing creates huge
    # IPC overhead.
    chunksize = 256

    print(
        f"[INFO] processing {total:,} WAVs "
        f"with {workers} workers",
        file=sys.stderr,
    )

    with ProcessPoolExecutor(
        max_workers=workers
    ) as executor:

        results = executor.map(
            _process_one_audio,
            tasks,
            chunksize=chunksize,
        )

        for i, result in enumerate(
            results,
            start=1,
        ):

            if result["ok"]:

                audio_index[
                    result["key"]
                ] = Path(
                    result["path"]
                )

                if result["converted"]:
                    converted += 1

                    if result.get(
                        "reused",
                        False,
                    ):
                        reused += 1

                else:
                    original_16k += 1

            else:
                rejected.append(result)

            if i % 10000 == 0:
                print(
                    f"[INFO] processed "
                    f"{i:,}/{total:,} | "
                    f"valid={len(audio_index):,} | "
                    f"bad={len(rejected):,} | "
                    f"converted={converted:,}",
                    file=sys.stderr,
                )

    stats = {
        "total": total,
        "valid": len(audio_index),
        "original_16k": original_16k,
        "converted": converted,
        "reused_conversion": reused,
        "rejected": len(rejected),
    }

    return (
        audio_index,
        rejected,
        stats,
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--transcript",
        required=True,
    )

    parser.add_argument(
        "--wav-root",
        action="append",
        required=True,
    )

    parser.add_argument(
        "--resampled-root",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--report",
        required=True,
    )

    parser.add_argument(
        "--split",
        default="train",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(
            16,
            os.cpu_count() or 1,
        ),
        help="Number of parallel audio workers.",
    )

    args = parser.parse_args()

    transcript_path = Path(
        args.transcript
    ).resolve()

    roots = [
        Path(x).resolve()
        for x in args.wav_root
    ]

    resampled_root = Path(
        args.resampled_root
    ).resolve()

    output_path = Path(
        args.output
    ).resolve()

    report_path = Path(
        args.report
    ).resolve()

    # ============================================================
    # 1. Only build path index first.
    #
    # Very cheap compared with opening every WAV.
    # ============================================================

    source_index = _build_source_index(
        roots
    )

    # ============================================================
    # 2. Parallel probe + selective conversion
    # ============================================================

    (
        audio,
        rejected_audio,
        audio_stats,
    ) = _prepare_audio_parallel(
        source_index,
        resampled_root,
        workers=args.workers,
    )

    # ============================================================
    # 3. Build JSONL
    # ============================================================

    records = []
    skipped_transcripts = []

    seen = set()

    with transcript_path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            fields = line.split(
                maxsplit=1
            )

            if len(fields) != 2:
                raise ValueError(
                    f"{transcript_path}:"
                    f"{line_number}: "
                    "expected "
                    "'UTT_ID TRANSCRIPT'"
                )

            source_key, transcript = fields

            if source_key in seen:
                raise ValueError(
                    f"duplicate transcript ID: "
                    f"{source_key}"
                )

            seen.add(source_key)

            if source_key not in audio:

                skipped_transcripts.append(
                    {
                        "source_key": source_key,
                        "line": line_number,
                    }
                )

                continue

            records.append(
                {
                    "key": (
                        f"aishell2:"
                        f"{source_key}"
                    ),
                    "source_key": source_key,
                    "source": str(
                        audio[source_key]
                    ),
                    "target": (
                        transcript.strip()
                    ),
                    "language": "zh",
                    "corpus": "aishell2",
                    "split": args.split,
                }
            )

    if not records:
        raise ValueError(
            "no usable records"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_jsonl(
        output_path,
        records,
    )

    # ============================================================
    # Report
    # ============================================================

    report = {
        "format_version": 3,
        "source": "AISHELL-2",
        "split": args.split,

        "transcript": str(
            transcript_path
        ),

        "transcript_sha256": (
            sha256_file(
                transcript_path
            )
        ),

        "wav_roots": [
            str(x)
            for x in roots
        ],

        "resampled_root": str(
            resampled_root
        ),

        "workers": args.workers,

        "audio": audio_stats,

        "records": len(records),

        "skipped_transcripts": (
            len(
                skipped_transcripts
            )
        ),

        "rejected_audio": (
            rejected_audio
        ),

        "output": str(
            output_path
        ),

        "output_sha256": (
            sha256_file(
                output_path
            )
        ),
    }

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "audio": audio_stats,
                "records": len(records),
                "skipped_transcripts": len(
                    skipped_transcripts
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()