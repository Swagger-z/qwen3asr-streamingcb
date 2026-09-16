"""Language-aware, deterministic normalization for ASR error metrics."""

from __future__ import annotations

import unicodedata


NORMALIZATION_VERSION = "asr-punctuation-v1"
SUPPORTED_METRIC_LANGUAGES = frozenset({"zh", "en"})


def normalize_asr_text(text: str, language: str) -> str:
    """Normalize an ASR transcript before Chinese CER or English WER scoring.

    Both languages use NFKC and case folding. Chinese removes punctuation,
    symbols, and all whitespace. English maps punctuation and symbols to word
    boundaries, except an
    apostrophe inside a word is removed so contractions remain one token.
    Digits are deliberately preserved; this function does not guess how a
    numeric expression should be verbalized.
    """

    language = str(language).strip().casefold()
    if language not in SUPPORTED_METRIC_LANGUAGES:
        raise ValueError(
            f"metric language must be one of {sorted(SUPPORTED_METRIC_LANGUAGES)}, "
            f"got {language!r}"
        )
    source = unicodedata.normalize("NFKC", str(text)).casefold()
    normalized: list[str] = []
    for index, char in enumerate(source):
        if unicodedata.category(char)[0] in {"P", "S"}:
            inside_word_apostrophe = (
                language == "en"
                and char in {"'", "’"}
                and index > 0
                and index + 1 < len(source)
                and source[index - 1].isalnum()
                and source[index + 1].isalnum()
            )
            if language == "en" and not inside_word_apostrophe:
                normalized.append(" ")
            continue
        normalized.append(char)
    value = "".join(normalized)
    if language == "zh":
        return "".join(value.split())
    return " ".join(value.split())


def metric_units(text: str, language: str) -> list[str]:
    """Return characters for Chinese CER or whitespace words for English WER."""

    normalized = normalize_asr_text(text, language)
    return list(normalized) if language.casefold() == "zh" else normalized.split()
