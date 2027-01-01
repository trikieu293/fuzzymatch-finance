"""Finance mapping job orchestration."""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from collections.abc import Hashable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any, cast

import fuzzymatch
import pandas as pd
from fuzzymatch import MatchDecision, Matcher, drift_report, replace_words

from .lexicon import DEFAULT_ACCOUNTING_SYNONYMS, validate_lexicon_map
from .logging import AuditEvent, AuditLog
from .policy import MappingPolicy
from .results import MappingResult
from .rules import MappingRuleSet

_TRACKED_PACKAGES = (
    "fuzzymatch-finance",
    "fuzzymatch",
    "pandas",
    "numpy",
    "rapidfuzz",
    "scikit-learn",
    "datasketch",
    "networkx",
    "openpyxl",
    "defusedxml",
    "duckdb",
)


def _safe_pkg_version(name: str) -> str:
    try:
        return _pkg_version(name)
    except PackageNotFoundError:
        return "not-installed"


def _frame_digest(df: pd.DataFrame) -> str:
    schema_bytes = json.dumps(
        {
            "columns": [str(c) for c in df.columns],
            "dtypes": [str(t) for t in df.dtypes],
            "n_rows": len(df),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
    h = hashlib.sha256()
    h.update(len(schema_bytes).to_bytes(8, "big"))
    h.update(schema_bytes)
    h.update(len(row_hashes).to_bytes(8, "big"))
    h.update(row_hashes)
    return h.hexdigest()


@dataclass(frozen=True)
class FinanceMappingJob:
    """Run a rule-first finance mapping job with an optional fuzzy fallback.

    Workflow per source row:

    1. Deterministic rules (:class:`MappingRuleSet`) are evaluated first.
    2. Rows that no rule resolves fall back to fuzzy matching against the
       target table via the injected core :class:`~fuzzymatch.Matcher`
       (link mode). The best candidate per source row is scored, then routed
       by :meth:`MappingPolicy.classify_score` and :meth:`MappingPolicy.route`.
    3. Every decision is recorded in the hash-chained JSONL audit log; fuzzy
       decisions additionally populate the evidence table.
    """

    rule_set: MappingRuleSet
    policy: MappingPolicy
    fuzzy_matcher: Matcher | None = None
    fuzzy_scoring_field: str = "name"
    lexicon_overrides: dict[str, str] | None = None
    use_default_lexicon: bool = True

    def _effective_lexicon(self) -> dict[str, str]:
        effective: dict[str, str] = (
            dict(DEFAULT_ACCOUNTING_SYNONYMS) if self.use_default_lexicon else {}
        )
        if self.lexicon_overrides:
            validate_lexicon_map(
                self.lexicon_overrides,
                defaults=DEFAULT_ACCOUNTING_SYNONYMS if self.use_default_lexicon else None,
            )
            effective.update(
                {
                    str(k).strip().casefold(): str(v).strip().casefold()
                    for k, v in self.lexicon_overrides.items()
                }
            )
        return effective

    def run(
        self,
        source: pd.DataFrame,
        target: pd.DataFrame,
        reference_scores: list[float] | None = None,
    ) -> MappingResult:
        """Execute the rule-first mapping workflow.

        Args:
            source: Source finance records to map.
            target: Target finance records to match against (must have unique index).
            reference_scores: Optional score sample from a previous good run;
                when provided, a PSI drift check is appended to the audit log.

        Returns:
            MappingResult with approved mappings, review queue, evidence for
            every fuzzy decision (empty when no fuzzy fallback ran), and
            hash-chained JSONL audit log plus a full 256-bit reproducibility manifest.
        """
        if self.fuzzy_matcher is not None and self.fuzzy_matcher.link_type != "link":
            raise ValueError("fuzzy_matcher must be configured with link_type='link'")
        if not target.index.is_unique:
            raise ValueError("target DataFrame must have a unique index")

        run_id = uuid.uuid4().hex
        approved_rows: list[dict[str, object]] = []
        review_rows: list[dict[str, object]] = []
        evidence_rows: list[dict[str, object]] = []
        events: list[AuditEvent] = []

        unmatched: list[tuple[Hashable, str, object]] = []

        for label, row in source.iterrows():
            company_code = row.get("company_code") if "company_code" in row else None
            rule_result = self.rule_set.apply(row)
            if rule_result.matched and rule_result.target is not None:
                approved_row: dict[str, object] = {
                    "source_local_account": row.get("local_account"),
                    "target_account": rule_result.target["target_account"],
                    "decision_status": rule_result.decision_status,
                    "reason_codes": rule_result.reason_codes,
                    "rule_id": rule_result.rule_id,
                }
                payload: dict[str, Any] = {
                    "source_local_account": row.get("local_account"),
                    "target_account": rule_result.target["target_account"],
                    "rule_id": rule_result.rule_id,
                    "reason_codes": rule_result.reason_codes,
                }
                if company_code is not None:
                    approved_row["company_code"] = company_code
                    payload["company_code"] = company_code
                approved_rows.append(approved_row)
                events.append(AuditEvent(event_type="rule_mapping_applied", payload=payload))
                continue

            if rule_result.decision_status == "rule_conflict":
                review_row: dict[str, object] = {
                    "source_local_account": row.get("local_account"),
                    "decision_status": "needs_review",
                    "reason_codes": rule_result.reason_codes,
                }
                ev_payload: dict[str, Any] = {
                    "source_local_account": row.get("local_account"),
                    "decision_status": "needs_review",
                    "reason_codes": rule_result.reason_codes,
                }
                if company_code is not None:
                    review_row["company_code"] = company_code
                    ev_payload["company_code"] = company_code
                review_rows.append(review_row)
                events.append(
                    AuditEvent(event_type="review_queue_item_created", payload=ev_payload)
                )
                continue

            unmatched.append((label, str(row.get("local_account")), company_code))

        if self.fuzzy_matcher is not None and unmatched:
            fuzzy_approved, fuzzy_review, fuzzy_evidence, fuzzy_events = self._run_fuzzy_fallback(
                self.fuzzy_matcher, source, target, unmatched
            )
            approved_rows.extend(fuzzy_approved)
            review_rows.extend(fuzzy_review)
            evidence_rows.extend(fuzzy_evidence)
            events.extend(fuzzy_events)
        else:
            for _, source_account, company_code in unmatched:
                r_item: dict[str, object] = {
                    "source_local_account": source_account,
                    "decision_status": "needs_review",
                    "reason_codes": ["requires_fuzzy_fallback"],
                }
                p_item: dict[str, Any] = {
                    "source_local_account": source_account,
                    "decision_status": "needs_review",
                    "reason_codes": ["requires_fuzzy_fallback"],
                }
                if company_code is not None:
                    r_item["company_code"] = company_code
                    p_item["company_code"] = company_code
                review_rows.append(r_item)
                events.append(AuditEvent(event_type="review_queue_item_created", payload=p_item))

        if reference_scores:
            fuzzy_scores = [
                float(cast(float, e["fuzzy_score"])) for e in evidence_rows if "fuzzy_score" in e
            ]
            if fuzzy_scores:
                drift = drift_report(reference_scores, fuzzy_scores)
                events.append(
                    AuditEvent(
                        event_type="score_drift_check",
                        payload={
                            "psi": drift["psi"],
                            "warning": drift["warning"],
                            "n_current": len(fuzzy_scores),
                            "n_reference": len(reference_scores),
                        },
                    )
                )

        audit_log_obj = AuditLog(events)
        audit_log = audit_log_obj.to_jsonl(run_id=run_id)
        audit_root_hash = audit_log_obj.root_hash(run_id=run_id)
        manifest = self._manifest(source, target, run_id=run_id, audit_root_hash=audit_root_hash)
        return MappingResult(
            approved_mappings=pd.DataFrame(approved_rows),
            review_queue=pd.DataFrame(review_rows),
            evidence=pd.DataFrame(evidence_rows),
            audit_log=audit_log,
            manifest=manifest,
        )

    def _matcher_config_snapshot(self) -> dict[str, Any]:
        matcher = self.fuzzy_matcher
        if matcher is None:
            return {"type": None}
        snap: dict[str, Any] = {"type": type(matcher).__name__}
        pipeline_cfg_fn = getattr(matcher, "pipeline_config", None)
        if callable(pipeline_cfg_fn):
            snap["pipeline"] = pipeline_cfg_fn().to_dict()
        for attr in ("blocking_backend", "term_frequency", "scoring_method", "scoring_methods"):
            if hasattr(matcher, attr):
                snap[attr] = getattr(matcher, attr)
        if hasattr(matcher, "scoring_fields"):
            snap["scoring_fields"] = list(matcher.scoring_fields)
        blocker = getattr(matcher, "blocking", None)
        if blocker is not None:
            for attr in ("fields", "window", "threshold", "num_perm", "shingle_size", "budget_cap"):
                if hasattr(blocker, attr):
                    snap[f"blocker_{attr}"] = getattr(blocker, attr)
        clf = getattr(matcher, "classifier", None)
        if clf is not None:
            for attr in ("match_thresh", "possible_lower", "lambda_", "m_", "u_", "weights_"):
                if hasattr(clf, attr):
                    snap[f"classifier_{attr}"] = getattr(clf, attr)
        return snap

    def _manifest(
        self,
        source: pd.DataFrame,
        target: pd.DataFrame,
        *,
        run_id: str | None = None,
        audit_root_hash: str | None = None,
    ) -> dict[str, object]:
        """Full 256-bit reproducibility manifest covering all behavior-affecting inputs."""
        config_blob = json.dumps(
            {
                "rules": [
                    (r.rule_id, r.priority, r.condition, r.target) for r in self.rule_set.rules
                ],
                "policy": {
                    "auto_accept_threshold": self.policy.auto_accept_threshold,
                    "review_threshold": self.policy.review_threshold,
                    "min_auto_accept_evidence": self.policy.min_auto_accept_evidence,
                    "min_margin": self.policy.min_margin,
                },
                "fuzzy_scoring_field": self.fuzzy_scoring_field,
                "use_default_lexicon": self.use_default_lexicon,
                "matcher": self._matcher_config_snapshot(),
            },
            sort_keys=True,
            default=str,
        )
        effective_lexicon = self._effective_lexicon()
        lexicon_blob = json.dumps(effective_lexicon, sort_keys=True)
        data_hash = hashlib.sha256(
            f"source:{_frame_digest(source)}|target:{_frame_digest(target)}".encode()
        ).hexdigest()
        deps_blob = json.dumps(
            {
                "python": sys.version,
                **{pkg: _safe_pkg_version(pkg) for pkg in _TRACKED_PACKAGES},
            },
            sort_keys=True,
        )
        manifest: dict[str, object] = {
            "config_hash": hashlib.sha256(config_blob.encode()).hexdigest(),
            "lexicon_hash": hashlib.sha256(lexicon_blob.encode()).hexdigest(),
            "data_hash": data_hash,
            "code_version": (
                f"fuzzymatch-finance@{_safe_pkg_version('fuzzymatch-finance')}"
                + f"+fuzzymatch@{fuzzymatch.__version__}"
            ),
            "deps_fingerprint": hashlib.sha256(deps_blob.encode()).hexdigest(),
            "finance_version": _safe_pkg_version("fuzzymatch-finance"),
            "fuzzymatch_version": fuzzymatch.__version__,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "rows_source": len(source),
            "rows_target": len(target),
        }
        if run_id is not None:
            manifest["run_id"] = run_id
        if audit_root_hash is not None:
            manifest["audit_root_hash"] = audit_root_hash
        return manifest

    def _run_fuzzy_fallback(
        self,
        matcher: Matcher,
        source: pd.DataFrame,
        target: pd.DataFrame,
        unmatched: list[tuple[Hashable, str, object]],
    ) -> tuple[
        list[dict[str, object]],
        list[dict[str, object]],
        list[dict[str, object]],
        list[AuditEvent],
    ]:
        """Fuzzy-match unresolved rows against target and route by policy.

        Returns four lists: approved rows, review rows, evidence rows, and
        audit events produced by the fuzzy stage.
        """
        if not matcher.scoring_fields:
            matcher.scoring_fields = [self.fuzzy_scoring_field]

        candidates = source.loc[[label for label, _, _ in unmatched]].reset_index(drop=True)
        target_work = target.copy()

        effective_lexicon = self._effective_lexicon()
        if effective_lexicon:
            synonym_step = replace_words(effective_lexicon)
            candidates = candidates.copy()
            for field in matcher.scoring_fields:
                if field in candidates.columns:
                    candidates[field] = synonym_step(candidates[field].astype(str))
                if field in target_work.columns:
                    target_work[field] = synonym_step(target_work[field].astype(str))

        matcher.fit(candidates, target_work)
        decisions = matcher.decisions()
        n_corpus_candidates = len(decisions)

        target_accounts: dict[object, str] = {
            idx: str(val) for idx, val in target["target_account"].items()
        }
        by_left: dict[object, list[tuple[float, str, str, MatchDecision]]] = {}
        for decision in decisions:
            right_label = decision.right_id
            if right_label not in target_accounts:
                raise KeyError(
                    f"Matcher returned right_id {right_label!r} not present in target.index"
                )
            tgt_acc = target_accounts[right_label]
            by_left.setdefault(decision.left_id, []).append(
                (float(decision.score), tgt_acc, str(right_label), decision)
            )

        best_by_left: dict[object, MatchDecision] = {}
        second_best_by_left: dict[object, float | None] = {}
        for left_key, cand_list in by_left.items():
            # Deterministic order independent of row order: score desc, target_account asc, label asc
            cand_list.sort(key=lambda item: (-item[0], item[1], item[2]))
            best_by_left[left_key] = cand_list[0][3]
            second_best_by_left[left_key] = cand_list[1][0] if len(cand_list) > 1 else None

        approved: list[dict[str, object]] = []
        review: list[dict[str, object]] = []
        evidence: list[dict[str, object]] = []
        events: list[AuditEvent] = []

        for offset in range(len(candidates)):
            _, source_account, company_code = unmatched[offset]
            candidate_decision = best_by_left.get(offset)

            if candidate_decision is None:
                r_row: dict[str, object] = {
                    "source_local_account": source_account,
                    "decision_status": "needs_review",
                    "reason_codes": ["fuzzy_no_candidate"],
                }
                p_row: dict[str, Any] = {
                    "source_local_account": source_account,
                    "decision_status": "needs_review",
                    "reason_codes": ["fuzzy_no_candidate"],
                }
                if company_code is not None:
                    r_row["company_code"] = company_code
                    p_row["company_code"] = company_code
                review.append(r_row)
                events.append(AuditEvent(event_type="review_queue_item_created", payload=p_row))
                continue

            target_account = target_accounts[candidate_decision.right_id]
            score_f = float(candidate_decision.score)
            band = self.policy.classify_score(score_f)
            band, guard_reasons = self.policy.route(
                score=score_f,
                band=band,
                n_candidates=n_corpus_candidates,
                max_score=score_f,
                second_best_score=second_best_by_left.get(offset),
            )
            threshold_band = candidate_decision.explanation.threshold_band

            ev_row: dict[str, object] = {
                "source_local_account": source_account,
                "target_account": target_account,
                "fuzzy_score": score_f,
                "threshold_band": threshold_band,
                "policy_status": band,
                "scoring_method": matcher.scoring_method,
                "blocking_rules": "|".join(candidate_decision.explanation.blocking_rules),
            }
            if company_code is not None:
                ev_row["company_code"] = company_code
            evidence.append(ev_row)

            if band == "auto_mapped":
                app_row: dict[str, object] = {
                    "source_local_account": source_account,
                    "target_account": target_account,
                    "decision_status": "fuzzy_auto_mapped",
                    "reason_codes": ["fuzzy_fallback_auto_accept"],
                }
                app_payload: dict[str, Any] = {
                    "source_local_account": source_account,
                    "target_account": target_account,
                    "fuzzy_score": score_f,
                    "threshold_band": threshold_band,
                }
                if company_code is not None:
                    app_row["company_code"] = company_code
                    app_payload["company_code"] = company_code
                approved.append(app_row)
                events.append(AuditEvent(event_type="fuzzy_mapping_applied", payload=app_payload))
            else:
                reason_code = (
                    "fuzzy_fallback_needs_review"
                    if band == "needs_review"
                    else "fuzzy_fallback_low_confidence"
                )
                all_reasons = [reason_code, *(guard_reasons or [])]
                rev_row: dict[str, object] = {
                    "source_local_account": source_account,
                    "decision_status": "needs_review",
                    "reason_codes": all_reasons,
                    "fuzzy_score": score_f,
                    "suggested_target": target_account,
                }
                rev_payload: dict[str, Any] = {
                    "source_local_account": source_account,
                    "target_account": target_account,
                    "fuzzy_score": score_f,
                    "policy_status": band,
                    "reason_codes": all_reasons,
                }
                if company_code is not None:
                    rev_row["company_code"] = company_code
                    rev_payload["company_code"] = company_code
                review.append(rev_row)
                events.append(
                    AuditEvent(event_type="review_queue_item_created", payload=rev_payload)
                )

        return approved, review, evidence, events
