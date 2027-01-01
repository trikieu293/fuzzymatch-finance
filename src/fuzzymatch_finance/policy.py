"""Finance mapping policy objects."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MappingPolicy:
    """Controls threshold-based auto-accept, review, and reject behaviour.

    The thin-evidence guardrail requires at least ``min_auto_accept_evidence``
    candidate pairs in the run (and a best score of at least half the
    auto-accept threshold) before an ``auto_mapped`` decision is allowed.
    Below that floor, decisions downgrade to review: small or noisy candidate
    pools must not produce confident automatic mappings.

    When ``second_best_score`` is supplied to :meth:`route`, exact ties and
    near-ties within ``min_margin`` also downgrade to review.
    """

    auto_accept_threshold: float
    review_threshold: float
    min_auto_accept_evidence: int = 20
    min_margin: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.auto_accept_threshold) or not (
            0.0 <= self.auto_accept_threshold <= 1.0
        ):
            raise ValueError("auto_accept_threshold must be finite and in [0.0, 1.0]")
        if not math.isfinite(self.review_threshold) or not (0.0 <= self.review_threshold <= 1.0):
            raise ValueError("review_threshold must be finite and in [0.0, 1.0]")
        if self.auto_accept_threshold < self.review_threshold:
            raise ValueError("auto_accept_threshold must be >= review_threshold")
        if self.min_auto_accept_evidence < 0:
            raise ValueError("min_auto_accept_evidence must be >= 0")
        if not math.isfinite(self.min_margin) or not (0.0 <= self.min_margin <= 1.0):
            raise ValueError("min_margin must be finite and in [0.0, 1.0]")

    def classify_score(self, score: float) -> str:
        """Map a confidence score to a status label (fail-closed on non-finite scores)."""
        if not math.isfinite(score):
            return "unmapped"
        if score >= self.auto_accept_threshold:
            return "auto_mapped"
        if score >= self.review_threshold:
            return "needs_review"
        return "unmapped"

    def route(
        self,
        score: float,
        band: str,
        n_candidates: int,
        max_score: float,
        *,
        second_best_score: float | None = None,
    ) -> tuple[str, list[str] | None]:
        """Route one decision, applying thin-evidence and tie/margin guardrails.

        Returns ``(status, reason_codes)``; reason codes are None unless a
        guardrail downgraded an auto-mapping.
        """
        if band != "auto_mapped":
            return band, None
        reasons: list[str] = []
        if not math.isfinite(score) or not math.isfinite(max_score):
            return "needs_review", ["non_finite_score"]
        evidence_ok = (
            n_candidates >= self.min_auto_accept_evidence
            and max_score >= self.auto_accept_threshold / 2
        )
        if not evidence_ok and self.min_auto_accept_evidence > 0:
            reasons.append("thin_evidence")
        if second_best_score is not None:
            if not math.isfinite(second_best_score):
                reasons.append("non_finite_competitor_score")
            elif math.isclose(score, second_best_score, rel_tol=0.0, abs_tol=1e-12):
                reasons.append("ambiguous_tie")
            elif (score - second_best_score) < self.min_margin:
                reasons.append("insufficient_margin")
        if reasons:
            return "needs_review", reasons
        return "auto_mapped", None
