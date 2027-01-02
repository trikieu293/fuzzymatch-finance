"""Finance mapping result containers and exports."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from .policy import MappingPolicy

_FORMULA_PREFIXES = ("=", "@", "+", "-", "\t", "\r")
_CTRL_PREFIX_RE = re.compile(r"^[\x00-\x1f\s]+")


def _escape_csv_cell(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    norm = val.replace("\r\n", "\n")
    stripped = norm.lstrip("'")
    if stripped.startswith(_FORMULA_PREFIXES) or _CTRL_PREFIX_RE.sub("", stripped).startswith(
        ("=", "@", "+", "-")
    ):
        return f"'{norm}"
    return norm


def _unescape_csv_cell(val: Any) -> Any:
    if isinstance(val, str) and val.startswith("'"):
        rest = val[1:]
        stripped = rest.lstrip("'")
        if stripped.startswith(_FORMULA_PREFIXES) or _CTRL_PREFIX_RE.sub("", stripped).startswith(
            ("=", "@", "+", "-")
        ):
            return rest
    return val


def _atomic_write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_csv(df: pd.DataFrame, path: str | Path) -> None:
    safe = df.copy()
    safe.columns = pd.Index([_escape_csv_cell(str(c)) for c in safe.columns])
    for col in safe.columns:
        safe[col] = safe[col].map(_escape_csv_cell)
    _atomic_write_text(path, safe.to_csv(index=False))


@dataclass(frozen=True)
class MappingResult:
    """Result of a finance mapping job."""

    approved_mappings: pd.DataFrame
    review_queue: pd.DataFrame
    evidence: pd.DataFrame
    audit_log: str
    manifest: dict[str, Any] = field(default_factory=dict)

    def prioritized_review(self, policy: MappingPolicy) -> pd.DataFrame:
        """Review queue ordered by closeness to the policy boundaries.

        Rows whose ``fuzzy_score`` sits nearest a decision boundary
        (``auto_accept_threshold`` or ``review_threshold``) come first —
        resolving them yields the most training signal. Rows without a
        score keep their original relative order and go last.
        """
        queue = self.review_queue.copy()
        if queue.empty or "fuzzy_score" not in queue.columns:
            return queue
        boundaries = (policy.auto_accept_threshold, policy.review_threshold)

        def _distance(score: float) -> float:
            return min(abs(score - b) for b in boundaries)

        scored_mask = queue["fuzzy_score"].notna()
        scored = queue[scored_mask].copy()
        scored["_boundary_distance"] = scored["fuzzy_score"].map(_distance)
        scored = scored.sort_values("_boundary_distance", kind="stable")
        scored = scored.drop(columns=["_boundary_distance"])
        unscored = queue[~scored_mask]
        return pd.concat([scored, unscored], ignore_index=True)

    def export_review_queue(
        self,
        policy: MappingPolicy,
        path: str | Path,
        exploration_rate: float = 0.10,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Write the prioritized review queue with an exploration slice flagged.

        A deterministic random fraction (``exploration_rate``) of rows
        is flagged ``exploration=True`` so discovery is not bounded by current
        model beliefs. Returns the exported frame.
        """
        import numpy as np

        exported = self.prioritized_review(policy).copy()
        n = len(exported)
        flags = np.zeros(n, dtype=bool)
        if n and exploration_rate > 0:
            rng = np.random.default_rng(seed)
            n_explore = round(n * exploration_rate)
            if n_explore:
                flags[rng.choice(n, size=n_explore, replace=False)] = True
        exported["exploration"] = flags
        _atomic_write_csv(exported, path)
        return exported

    def approved_mappings_dataframe(self) -> pd.DataFrame:
        """Return a copy of the approved mappings."""
        return self.approved_mappings.copy()

    def review_queue_dataframe(self) -> pd.DataFrame:
        """Return a copy of the review queue."""
        return self.review_queue.copy()

    def evidence_dataframe(self) -> pd.DataFrame:
        """Return a copy of the evidence table."""
        return self.evidence.copy()

    def audit_log_jsonl(self) -> str:
        """Return the structured JSONL audit log."""
        return self.audit_log

    def to_approved_mappings_csv(self, path: str | Path) -> None:
        """Write approved mappings to CSV atomically with formula escaping."""
        _atomic_write_csv(self.approved_mappings, path)

    def to_review_queue_csv(self, path: str | Path) -> None:
        """Write review queue to CSV atomically with formula escaping."""
        _atomic_write_csv(self.review_queue, path)

    def to_evidence_csv(self, path: str | Path) -> None:
        """Write evidence table to CSV atomically with formula escaping."""
        _atomic_write_csv(self.evidence, path)

    def to_audit_jsonl(self, path: str | Path) -> None:
        """Write audit log to a JSONL file atomically."""
        _atomic_write_text(path, self.audit_log)
