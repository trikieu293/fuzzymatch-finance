"""Accounting-domain synonym lexicon for chart-of-account matching.

Regional accounting vocabularies describe the same concepts with different
words (UK "Debtors" vs US "Receivables"). Feeding this map through
:func:`fuzzymatch.normalize.steps.replace_words` inside a Normalizer aligns
the vocabulary BEFORE similarity scoring, lifting match quality without any
labels.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import pandas as pd
from fuzzymatch import (
    DEFAULT_LEGAL_SUFFIXES,
    Normalizer,
    casefold,
    replace_words,
    strip_legal_suffixes,
    strip_whitespace,
    unicode_normalize,
)

__all__ = [
    "DEFAULT_ACCOUNTING_SYNONYMS",
    "DEFAULT_LEGAL_SUFFIXES",
    "accounting_normalizer",
    "legal_entity_normalizer",
    "load_lexicon_overrides",
    "strip_legal_suffixes",
    "validate_lexicon_map",
]

DEFAULT_ACCOUNTING_SYNONYMS: Mapping[str, str] = MappingProxyType(
    {
        # receivables family
        "debtors": "receivables",
        "sundry debtors": "trade receivables",
        "debtor": "receivable",
        # payables family
        "creditors": "payables",
        "sundry creditors": "trade payables",
        "creditor": "payable",
        # inventory family
        "stock in hand": "inventory",
        "stock": "inventory",
        "stocks": "inventory",
        # revenue family
        "turnover": "revenue",
        "sales account": "revenue",
        # expenses / assets misc
        "p and l": "profit loss",
        "profit and loss": "profit loss",
        "capital account": "equity",
        "fixed assets": "property plant equipment",
        "prepaid expenses": "prepayments",
    }
)


def accounting_normalizer() -> Normalizer:
    """Normalizer tuned for chart-of-account text (English charts)."""
    return Normalizer(
        [
            unicode_normalize("NFC"),
            casefold(),
            strip_whitespace(),
            replace_words(DEFAULT_ACCOUNTING_SYNONYMS),
        ]
    )


def legal_entity_normalizer() -> Normalizer:
    """Normalizer tuned for corporate legal entity names across global jurisdictions."""
    return Normalizer(
        [
            unicode_normalize("NFC"),
            casefold(),
            strip_whitespace(),
            strip_legal_suffixes(),
            strip_whitespace(),
        ]
    )


def validate_lexicon_map(
    mapping: Mapping[str, str],
    defaults: Mapping[str, str] | None = None,
) -> None:
    """Reject lexicon maps that chain (including across defaults) or collide with defaults.

    Raises:
        ValueError: If any value is itself a key in the combined map (chaining),
            or if a key collides with a *default* mapping's key with a different value.
    """
    norm_mapping = {
        str(k).strip().casefold(): str(v).strip().casefold() for k, v in mapping.items()
    }
    norm_defaults = (
        {str(k).strip().casefold(): str(v).strip().casefold() for k, v in defaults.items()}
        if defaults
        else {}
    )
    if norm_defaults:
        for src, tgt in norm_mapping.items():
            if src in norm_defaults and norm_defaults[src] != tgt:
                raise ValueError(f"override {src!r} conflicts with a default mapping")
    effective = {**norm_defaults, **norm_mapping}
    keys = set(effective)
    for src, tgt in effective.items():
        if tgt in keys:
            raise ValueError(f"chain detected: {src!r} -> {tgt!r} is also a key")


def load_lexicon_overrides(
    path: Path | str,
    defaults: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Load approved synonym overrides from a curation CSV.

    CSV columns: ``source,target,status`` where status ∈
    {approved, pending, rejected}. Only approved rows are returned;
    pending/rejected never reach the runtime lexicon. The result map is
    validated against :func:`validate_lexicon_map` before returning.
    """
    frame = pd.read_csv(Path(path))
    required = {"source", "target", "status"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"curation CSV missing columns: {sorted(missing)}")
    approved = frame[frame["status"] == "approved"]
    mapping = {str(r.source): str(r.target) for r in approved.itertuples(index=False)}
    validate_lexicon_map(mapping, defaults=defaults)
    return mapping
