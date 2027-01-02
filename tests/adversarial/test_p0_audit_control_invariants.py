"""P0 audit-control, security, integrity, and metamorphic invariants for fuzzymatch-finance."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
from fuzzymatch import ExactBlock, FSClassifier, Matcher
from fuzzymatch.decisions import Explanation, FieldScore, MatchDecision
from fuzzymatch.normalize.steps import replace_words
from hypothesis import given, settings
from hypothesis import strategies as st

from fuzzymatch_finance import (
    DEFAULT_ACCOUNTING_SYNONYMS,
    AuditEvent,
    AuditLog,
    FinanceMappingJob,
    MappingPolicy,
    MappingRule,
    MappingRuleSet,
    auto_match_finance,
    capture_labels,
    export_review_xlsx,
    import_review_xlsx,
    synthesize_rules_from_reviews,
    validate_cusip,
    validate_iban,
    validate_lei,
    verify_audit_jsonl,
)
from fuzzymatch_finance.label_store import LabeledPairStore
from fuzzymatch_finance.lexicon import validate_lexicon_map
from fuzzymatch_finance.review_xlsx import _desanitize_value, _sanitize_value


class _StubMatcher:
    def __init__(
        self,
        decisions: list[MatchDecision],
        scoring_fields: list[str] | None = None,
    ) -> None:
        self.link_type = "link"
        self.scoring_fields = scoring_fields if scoring_fields is not None else ["name"]
        self.scoring_method = "ratio"
        self._decisions = decisions

    def fit(
        self,
        df_left: pd.DataFrame,
        df_right: pd.DataFrame | None = None,
        labels: pd.Series | None = None,
    ) -> _StubMatcher:
        return self

    def decisions(self) -> list[MatchDecision]:
        return self._decisions


def _make_decision(left_id: object, right_id: object, score: float) -> MatchDecision:
    return MatchDecision(
        left_id=left_id,
        right_id=right_id,
        status="match",
        score=score,
        explanation=Explanation(
            field_scores=(FieldScore("name", "a", "b", score),),
            threshold_band="match",
            blocking_rules=("ExactBlock",),
        ),
    )


class TestFinanceJobIndexAndTieInvariants:
    """Index relabeling, row permutation invariance, tie-to-review, and default lexicon."""

    @settings(max_examples=25, deadline=None)
    @given(
        idx_mode=st.sampled_from(["reordered_int", "sliced_int", "uuid_str"]),
        reverse_target=st.booleans(),
    )
    def test_target_index_relabeling_never_misattributes_gl_account(
        self, idx_mode: str, reverse_target: bool
    ) -> None:
        rows = [
            {"target_account": "WRONG_SUSPENSE", "name": "Payroll Expense"},
            {"target_account": "CORRECT_CASH", "name": "Cash Account"},
        ]
        if reverse_target:
            rows = list(reversed(rows))
        if idx_mode == "reordered_int":
            idx = pd.Index([1, 0])
        elif idx_mode == "sliced_int":
            idx = pd.Index([10, 25])
        else:
            idx = pd.Index([f"GL-{uuid.uuid5(uuid.NAMESPACE_DNS, str(i))}" for i in range(2)])

        src = pd.DataFrame(
            {"company_code": ["US01"], "local_account": ["S1"], "name": ["Cash Account"]}
        )
        tgt = pd.DataFrame(rows, index=idx)
        m = Matcher(
            link_type="link",
            blocking=ExactBlock(["name"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
        )
        job = FinanceMappingJob(
            MappingRuleSet([]),
            MappingPolicy(0.85, 0.50, min_auto_accept_evidence=0),
            fuzzy_matcher=m,
        )
        res = job.run(src, tgt)
        assert res.approved_mappings["target_account"].tolist() == ["CORRECT_CASH"]
        assert res.approved_mappings["company_code"].tolist() == ["US01"]

    def test_duplicate_target_index_fails_closed(self) -> None:
        src = pd.DataFrame({"local_account": ["S1"], "name": ["Cash"]})
        tgt = pd.DataFrame({"target_account": ["T1", "T2"], "name": ["Cash", "Cash"]}, index=[0, 0])
        job = FinanceMappingJob(MappingRuleSet([]), MappingPolicy(0.9, 0.5, 0))
        with pytest.raises(ValueError, match="unique index"):
            job.run(src, tgt)

    @pytest.mark.parametrize("reverse_target", [False, True])
    def test_exact_score_tie_routes_to_review_deterministically(self, reverse_target: bool) -> None:
        tgt_rows = [
            {"target_account": "T_NORTH", "name": "Travel"},
            {"target_account": "T_SOUTH", "name": "Travel"},
        ]
        if reverse_target:
            tgt_rows = list(reversed(tgt_rows))
        src = pd.DataFrame({"local_account": ["S1"], "name": ["Travel"]})
        tgt = pd.DataFrame(tgt_rows)
        decisions = [_make_decision(0, 0, 0.95), _make_decision(0, 1, 0.95)]
        job = FinanceMappingJob(
            MappingRuleSet([]),
            MappingPolicy(0.85, 0.50, min_auto_accept_evidence=0),
            fuzzy_matcher=_StubMatcher(decisions),  # type: ignore[arg-type]
        )
        res = job.run(src, tgt)
        assert res.approved_mappings.empty
        assert len(res.review_queue) == 1
        assert "ambiguous_tie" in res.review_queue["reason_codes"].iloc[0]
        # Deterministic suggestion independent of target row order
        assert res.review_queue["suggested_target"].iloc[0] == "T_NORTH"
        # guard_reasons must also appear in AuditEvent
        last_ev = json.loads(res.audit_log.strip().splitlines()[-1])
        assert "ambiguous_tie" in last_ev["reason_codes"]

    def test_near_tie_within_min_margin_routes_to_review(self) -> None:
        src = pd.DataFrame({"local_account": ["S1"], "name": ["Travel"]})
        tgt = pd.DataFrame({"target_account": ["T1", "T2"], "name": ["Travel A", "Travel B"]})
        decisions = [_make_decision(0, 0, 0.92), _make_decision(0, 1, 0.90)]
        job = FinanceMappingJob(
            MappingRuleSet([]),
            MappingPolicy(0.85, 0.50, min_auto_accept_evidence=0, min_margin=0.05),
            fuzzy_matcher=_StubMatcher(decisions),  # type: ignore[arg-type]
        )
        res = job.run(src, tgt)
        assert res.approved_mappings.empty
        assert "insufficient_margin" in res.review_queue["reason_codes"].iloc[0]

    def test_default_lexicon_applied_when_overrides_none(self) -> None:
        src = pd.DataFrame({"local_account": ["S1"], "grp": ["G"], "name": ["debtors"]})
        tgt = pd.DataFrame({"target_account": ["T1"], "grp": ["G"], "name": ["receivables"]})
        m1 = Matcher(
            link_type="link",
            blocking=ExactBlock(["grp"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
        )
        m2 = Matcher(
            link_type="link",
            blocking=ExactBlock(["grp"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
        )
        r_default = FinanceMappingJob(
            MappingRuleSet([]),
            MappingPolicy(0.8, 0.5, min_auto_accept_evidence=0),
            fuzzy_matcher=m1,
            lexicon_overrides=None,
            use_default_lexicon=True,
        ).run(src, tgt)
        r_disabled = FinanceMappingJob(
            MappingRuleSet([]),
            MappingPolicy(0.8, 0.5, min_auto_accept_evidence=0),
            fuzzy_matcher=m2,
            lexicon_overrides=None,
            use_default_lexicon=False,
        ).run(src, tgt)
        assert float(r_default.evidence["fuzzy_score"].iloc[0]) > 0.85
        assert float(r_disabled.evidence["fuzzy_score"].iloc[0]) < 0.25

    def test_policy_rejects_nan_and_out_of_range_thresholds(self) -> None:
        for bad in (float("nan"), float("inf"), -0.1, 1.1):
            with pytest.raises(ValueError, match="auto_accept_threshold"):
                MappingPolicy(bad, 0.5)
            with pytest.raises(ValueError, match="review_threshold"):
                MappingPolicy(0.9, bad)
            with pytest.raises(ValueError, match="min_margin"):
                MappingPolicy(0.9, 0.5, min_margin=bad)
        p = MappingPolicy(0.9, 0.5)
        assert p.classify_score(float("nan")) == "unmapped"
        assert p.classify_score(float("inf")) == "unmapped"


class TestExcelFormulaInjectionAndManifestIntegrity:
    """Bijective formula sanitization, zero <f> nodes, and _manifest tamper detection."""

    @settings(max_examples=120)
    @given(
        text=st.text(
            alphabet=st.sampled_from(
                ["=", "@", "+", "-", "'", " ", "\t", "\r", "\n", "a", "1", "S"]
            ),
            min_size=0,
            max_size=20,
        )
    )
    def test_sanitize_desanitize_bijection_hypothesis(self, text: str) -> None:
        expected = text.replace("\r\n", "\n").replace("\r", "\n")
        assert _desanitize_value(_sanitize_value(text)) == expected

    def test_zero_formula_nodes_in_both_exporters_and_csv(self, tmp_path: Path) -> None:
        payloads = [
            "=SUM(1,1)",
            "@SUM(A1:A2)",
            "+CMD|calc",
            "-1+1",
            "\t=1+1",
            " =1+1",
            "\r=1+1",
            "'-100",
        ]
        df_l = pd.DataFrame(
            {
                "id": [f"B{i}" for i in range(len(payloads))],
                "name": payloads,
                "amount": [100.0 + i for i in range(len(payloads))],
                "date": ["2026-01-10"] * len(payloads),
            }
        )
        df_r = pd.DataFrame(
            {
                "id": ["L1"],
                "name": ["Acme Corp"],
                "amount": [100.0],
                "date": ["2026-01-10"],
            }
        )
        res = auto_match_finance(df_l, df_r)
        cli_xlsx = tmp_path / "cli_review.xlsx"
        res.export_review_xlsx(cli_xlsx)

        wb = openpyxl.load_workbook(cli_xlsx, data_only=False)
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    assert cell.data_type != "f", (
                        f"Live formula found at {ws.title}!{cell.coordinate}"
                    )

        # Also check header formula injection via review_xlsx.export_review_xlsx
        hdr_xlsx = tmp_path / "hdr_review.xlsx"
        export_review_xlsx(
            pd.DataFrame(
                {
                    "=HEADER()": payloads,
                    "source_id": [f"S{i}" for i in range(len(payloads))],
                    "target_id": [f"T{i}" for i in range(len(payloads))],
                }
            ),
            hdr_xlsx,
        )
        wb_h = openpyxl.load_workbook(hdr_xlsx, data_only=False)
        for row in wb_h["review"].iter_rows():
            for cell in row:
                assert cell.data_type != "f"

    def test_import_detects_manifest_tampering_and_invalid_decisions(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "source_id": ["S1", "S2"],
                "target_id": ["T1", "T2"],
                "fuzzy_score": [0.91, 0.72],
                "decision": ["accept", "reject"],
            }
        )
        p = tmp_path / "signed.xlsx"
        export_review_xlsx(df, p)

        # Clean import succeeds
        dec = import_review_xlsx(p, require_manifest=True, strict_decisions=True)
        assert dec == {"S1": True, "S2": False}
        assert dec.pair_outcomes == {("S1", "T1"): True, ("S2", "T2"): False}

        # Tamper target_id cell -> must raise ValueError
        wb = openpyxl.load_workbook(p)
        ws = wb["review"]
        headers = [c.value for c in ws[1]]
        tgt_col = headers.index("target_id") + 1
        ws.cell(row=2, column=tgt_col, value="T_ATTACKER")
        wb.save(p)
        with pytest.raises(ValueError, match="integrity check failed"):
            import_review_xlsx(p, verify_manifest=True)

        # Invalid decision token in strict mode -> must raise ValueError
        p2 = tmp_path / "bad_dec.xlsx"
        export_review_xlsx(df, p2)
        wb2 = openpyxl.load_workbook(p2)
        ws2 = wb2["review"]
        dec_col = [c.value for c in ws2[1]].index("decision") + 1
        ws2.cell(row=2, column=dec_col, value="accpet")
        wb2.save(p2)
        with pytest.raises(ValueError, match="Invalid decision"):
            import_review_xlsx(p2, strict_decisions=True)

    def test_multi_candidate_reject_does_not_clobber_accept(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "source_id": ["S1", "S1"],
                "target_id": ["T_GOOD", "T_BAD"],
                "decision": ["accept", "reject"],
            }
        )
        p = tmp_path / "multi.xlsx"
        export_review_xlsx(df, p)
        dec = import_review_xlsx(p)
        assert dec["S1"] is True
        assert dec.pair_outcomes == {("S1", "T_GOOD"): True, ("S1", "T_BAD"): False}


class TestManifestHashChainSoDAndRuleSynthesis:
    """Hash-chain tamper detection, 256-bit manifests, append-only store, SoD, and round-trip."""

    def test_audit_log_hash_chain_detects_single_byte_tamper(self) -> None:
        log = AuditLog(
            [
                AuditEvent("rule_mapping_applied", {"source": "S1", "target": "T1"}),
                AuditEvent("fuzzy_mapping_applied", {"source": "S2", "target": "T2"}),
            ]
        )
        key = b"sox-audit-secret-key"
        jsonl = log.to_jsonl(hmac_key=key, run_id="run-123")
        root = log.root_hash(hmac_key=key, run_id="run-123")
        assert len(root) == 64
        assert verify_audit_jsonl(jsonl, expected_root_hash=root, hmac_key=key) is True
        # Tamper one character in payload
        tampered = jsonl.replace('"T1"', '"T9"', 1)
        assert verify_audit_jsonl(tampered, expected_root_hash=root, hmac_key=key) is False
        # Wrong HMAC key fails verification
        assert verify_audit_jsonl(jsonl, expected_root_hash=root, hmac_key=b"wrong") is False

    def test_manifest_256bit_hashes_cover_all_inputs(self) -> None:
        src1 = pd.DataFrame({"local_account": ["100"], "name": ["Cash"]})
        src2 = pd.DataFrame({"name": ["100"], "local_account": ["Cash"]})
        tgt = pd.DataFrame({"target_account": ["1000"], "name": ["Cash"]})

        m_a = Matcher(
            link_type="link",
            blocking=ExactBlock(["name"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
            scoring_method="ratio",
        )
        m_b = Matcher(
            link_type="link",
            blocking=ExactBlock(["name"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
            scoring_method="token_sort_ratio",
        )
        r1 = FinanceMappingJob(
            MappingRuleSet([]), MappingPolicy(0.9, 0.7, 20), fuzzy_matcher=m_a
        ).run(src1, tgt)
        r2 = FinanceMappingJob(
            MappingRuleSet([]), MappingPolicy(0.9, 0.7, 0), fuzzy_matcher=m_a
        ).run(src1, tgt)
        r3 = FinanceMappingJob(
            MappingRuleSet([]), MappingPolicy(0.9, 0.7, 20), fuzzy_matcher=m_b
        ).run(src1, tgt)
        r4 = FinanceMappingJob(
            MappingRuleSet([]), MappingPolicy(0.9, 0.7, 20), fuzzy_matcher=m_a
        ).run(src2, tgt)

        for key in (
            "config_hash",
            "lexicon_hash",
            "data_hash",
            "deps_fingerprint",
            "audit_root_hash",
        ):
            assert len(str(r1.manifest[key])) == 64

        assert r1.manifest["config_hash"] != r2.manifest["config_hash"]
        assert r1.manifest["config_hash"] != r3.manifest["config_hash"]
        assert r1.manifest["data_hash"] != r4.manifest["data_hash"]
        assert verify_audit_jsonl(
            r1.audit_log, expected_root_hash=str(r1.manifest["audit_root_hash"])
        )

    def test_label_store_append_only_history_and_leading_zeros(self, tmp_path: Path) -> None:
        store = LabeledPairStore(tmp_path / "labels.csv")
        store.record("00123", "00999", label=1, labeler="rules")
        store.record("00123", "00999", label=0, labeler="review:alice")
        assert len(store.all()) == 1
        assert store.all()[0].left_key == "00123"
        assert store.all()[0].right_key == "00999"
        assert store.all()[0].label == 0
        history = store.history()
        assert len(history) == 2
        assert history[0].label == 1 and history[0].labeler == "rules"
        assert history[1].label == 0 and history[1].labeler == "review:alice"

    def test_synthesize_rules_sod_and_job_roundtrip(self, tmp_path: Path) -> None:
        rev_df = pd.DataFrame(
            {
                "company_code": ["US01"],
                "source_local_account": ["1000"],
                "suggested_target": ["GL-1000"],
                "decision": ["accept"],
            }
        )
        # Same labeler & approver violates SoD
        with pytest.raises(ValueError, match="Segregation of duties"):
            synthesize_rules_from_reviews(
                rev_df,
                label_store=tmp_path / "sod.csv",
                labeler="alice",
                approver_id="alice",
                require_sod=True,
            )
        # Distinct approver succeeds and round-trips directly into FinanceMappingJob
        ruleset, _ = synthesize_rules_from_reviews(
            rev_df,
            label_store=tmp_path / "sod.csv",
            labeler="alice",
            approver_id="bob",
            require_sod=True,
        )
        src = pd.DataFrame(
            {
                "company_code": ["US01", "UK01"],
                "local_account": ["1000", "1000"],
                "name": ["Cash", "Cash"],
            }
        )
        tgt = pd.DataFrame({"target_account": ["GL-1000"], "name": ["Cash"]})
        res = FinanceMappingJob(ruleset, MappingPolicy(0.9, 0.7, 0)).run(src, tgt)
        # Only US01 matches synthesized rule; UK01 stays in review (no cross-subsidiary bleed)
        assert len(res.approved_mappings) == 1
        assert res.approved_mappings["company_code"].iloc[0] == "US01"
        assert res.approved_mappings["target_account"].iloc[0] == "GL-1000"
        assert len(res.review_queue) == 1
        assert res.review_queue["company_code"].iloc[0] == "UK01"

    def test_cross_lexicon_chain_rejected(self) -> None:
        with pytest.raises(ValueError, match="chain detected"):
            validate_lexicon_map({"equity": "stock"}, defaults=DEFAULT_ACCOUNTING_SYNONYMS)
        # Confirm helper sanity (no chain when override is isolated)
        validate_lexicon_map({"hp": "hire purchase"}, defaults=DEFAULT_ACCOUNTING_SYNONYMS)
        assert (
            replace_words({"hp": "hire purchase"})(pd.Series(["hp loan"])).iloc[0]
            == "hire purchase loan"
        )

    def test_mapping_rule_fail_closed_and_equal_priority_conflict(self) -> None:
        with pytest.raises(ValueError, match="cannot be empty"):
            MappingRule("EMPTY", "bad", 1, {}, {"target_account": "4000"})
        for bad_val in (None, np.nan, "", "nan", "N/A"):
            with pytest.raises(ValueError, match="null/placeholder"):
                MappingRule("NULL", "bad", 1, {"tax_id": bad_val}, {"target_account": "4000"})

        r_valid = MappingRule("R1", "ok", 1, {"tax_id": "12345"}, {"target_account": "4000"})
        assert r_valid.applies_to({"tax_id": np.nan}) is False
        assert r_valid.applies_to({"tax_id": None}) is False
        assert r_valid.applies_to({"tax_id": "   "}) is False

        # Equal-priority conflicting targets fail closed to review_queue
        ra = MappingRule("RA", "a", 1, {"company_code": "US01"}, {"target_account": "4000"})
        rb = MappingRule("RB", "b", 1, {"company_code": "US01"}, {"target_account": "5000"})
        rs = MappingRuleSet([ra, rb])
        src = pd.DataFrame({"company_code": ["US01"], "local_account": ["100"]})
        tgt = pd.DataFrame({"target_account": ["4000", "5000"]})
        res = FinanceMappingJob(rs, MappingPolicy(0.9, 0.7, 0)).run(src, tgt)
        assert res.approved_mappings.empty
        assert res.review_queue["reason_codes"].iloc[0] == ["conflicting_equal_priority_rules"]

    def test_identifier_ascii_and_country_length_hardening(self) -> None:
        # Unicode Arabic-Indic digits must be rejected
        assert validate_cusip("03783310\u0660") is False
        assert validate_iban("GB\u0668\u0662WEST12345698765432") is False
        # Wrong country length for DE (must be 22, not 8)
        assert validate_iban("DE861234") is False
        # Valid real-world identifiers pass
        assert validate_iban("DE89370400440532013000") is True
        assert validate_lei("5493006MHB84DD0ZWV18") is True
        assert validate_cusip("037833100") is True
        # Invalid ISO 7064 check digit range (00/01/99) rejected
        assert validate_lei("5493006MHB84DD0ZWV00") is False
        assert validate_lei("5493006MHB84DD0ZWV01") is False
        assert validate_lei("5493006MHB84DD0ZWV99") is False

    def test_capture_labels_batches_into_single_write(self, tmp_path: Path) -> None:
        store = LabeledPairStore(tmp_path / "batch.csv")
        src = pd.DataFrame({"local_account": ["A1", "A2"], "name": ["Cash", "Debt"]})
        tgt = pd.DataFrame({"target_account": ["T1", "T2"], "name": ["Cash", "Debt"]})
        rs = MappingRuleSet(
            [
                MappingRule("R1", "a1", 1, {"local_account": "A1"}, {"target_account": "T1"}),
                MappingRule("R2", "a2", 2, {"local_account": "A2"}, {"target_account": "T2"}),
            ]
        )
        res = FinanceMappingJob(rs, MappingPolicy(0.9, 0.7, 0)).run(src, tgt)
        assert capture_labels(store, res, dataset_tag="q1") == 2
        assert len(store.all()) == 2
        assert hashlib.sha256(b"").hexdigest() != res.manifest["audit_root_hash"]
