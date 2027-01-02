"""Hypothesis & adversarial SOX/IFRS regression tests for v1.1 audit fixes."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
from fuzzymatch import ExactBlock, FSClassifier, Matcher, RapidFuzzScorer
from hypothesis import given, settings
from hypothesis import strategies as st

from fuzzymatch_finance import (
    AuditEvent,
    AuditLog,
    FinanceMappingJob,
    FinancialCompositeScorer,
    LabeledPairStore,
    MappingPolicy,
    MappingRule,
    MappingRuleSet,
    capture_labels,
    export_review_xlsx,
    import_review_xlsx,
    synthesize_rules_from_reviews,
    validate_cusip,
    validate_iban,
    validate_lei,
    verify_audit_jsonl,
)
from fuzzymatch_finance.review_xlsx import _validate_xlsx_file
from fuzzymatch_finance.rules import synthesize_rules_from_reviews as synth_from_rules


class TestReviewWorkbookManifestV2:
    def test_default_requires_manifest_and_blocks_deleted_sheet(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "company_code": ["US01"],
                "source_local_account": ["1000"],
                "suggested_target": ["CASH-GOOD"],
                "fuzzy_score": [0.75],
            }
        )
        p = tmp_path / "rev.xlsx"
        export_review_xlsx(df, p)
        wb = openpyxl.load_workbook(p)
        del wb["_manifest"]
        wb.save(p)
        with pytest.raises(ValueError, match="missing _manifest"):
            import_review_xlsx(p)

    def test_blocks_column_shadowing_and_company_code_tampering(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "company_code": ["US01"],
                "source_local_account": ["1000"],
                "suggested_target": ["CASH-GOOD"],
                "fuzzy_score": [0.75],
            }
        )
        p = tmp_path / "shadow.xlsx"
        export_review_xlsx(df, p)
        wb = openpyxl.load_workbook(p)
        ws = wb["review"]
        new_col = ws.max_column + 1
        ws.cell(row=1, column=new_col, value="target_id")
        ws.cell(row=2, column=new_col, value="EVIL")
        wb.save(p)
        with pytest.raises(ValueError, match="column schema modified"):
            import_review_xlsx(p, require_manifest=True)

        p2 = tmp_path / "cc_tamper.xlsx"
        export_review_xlsx(df, p2)
        wb2 = openpyxl.load_workbook(p2)
        ws2 = wb2["review"]
        cc_idx = [c.value for c in ws2[1]].index("company_code") + 1
        ws2.cell(row=2, column=cc_idx, value="DE99")
        wb2.save(p2)
        with pytest.raises(ValueError, match="tampered or modified"):
            import_review_xlsx(p2, require_manifest=True)

    def test_hmac_and_run_id_binding_round_trip(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"source_id": ["S1"], "target_id": ["T1"], "fuzzy_score": [0.8]})
        key = b"sox-audit-signing-key-32-bytes!!"
        p = tmp_path / "signed.xlsx"
        export_review_xlsx(df, p, hmac_key=key, run_id="run-abc")
        wb = openpyxl.load_workbook(p)
        ws = wb["review"]
        dec_col = [c.value for c in ws[1]].index("decision") + 1
        ws.cell(row=2, column=dec_col, value="accept")
        wb.save(p)

        dec = import_review_xlsx(p, hmac_key=key, expected_run_id="run-abc")
        assert dec == {"S1": True}
        with pytest.raises(ValueError, match="requires hmac_key"):
            import_review_xlsx(p)
        with pytest.raises(ValueError, match="invalid HMAC"):
            import_review_xlsx(p, hmac_key=b"wrong-key")
        with pytest.raises(ValueError, match="run_id mismatch"):
            import_review_xlsx(p, hmac_key=key, expected_run_id="run-other")

    def test_sanitized_header_round_trips_cleanly(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"=src": ["S1"], "target_id": ["T1"], "decision": ["accept"]})
        p = tmp_path / "hdr.xlsx"
        export_review_xlsx(df, p, source_id_col="=src")
        dec = import_review_xlsx(p, source_id_col="=src")
        assert dec == {"S1": True}

    def test_rejects_renamed_vba_macro_and_xlsm_export(self, tmp_path: Path) -> None:
        p = tmp_path / "fake.xlsx"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("xl/vbaProject.bin", b"vba")
        with pytest.raises(ValueError, match="Macro/binary"):
            _validate_xlsx_file(p)
        with pytest.raises(ValueError, match="Unsupported Excel output"):
            export_review_xlsx(pd.DataFrame({"a": [1]}), tmp_path / "out.xlsm")


class TestSoDAndDenyRulesV11:
    @pytest.mark.parametrize(
        ("labeler", "approver"),
        [
            ("alice", "Alice"),
            ("review:alice", "alice"),
            ("alice\u00a0", "alice"),
            ("  ALICE  ", "curator:alice"),
            ("review", "bob"),
        ],
    )
    def test_sod_blocks_bypasses_and_placeholders(self, labeler: str, approver: str) -> None:
        df = pd.DataFrame({"source_id": ["S1"], "target_id": ["T1"], "decision": ["accept"]})
        with pytest.raises(ValueError, match="Segregation of duties"):
            synth_from_rules(df, labeler=labeler, approver_id=approver, require_sod=True)

    def test_sod_lineage_and_deny_rules_persist_and_block_auto_accept(self, tmp_path: Path) -> None:
        rev_df = pd.DataFrame(
            {
                "company_code": ["US01", "US01"],
                "source_local_account": ["1000", "2000"],
                "suggested_target": ["GL-CASH", "GL-WRONG"],
                "decision": ["accept", "reject"],
            }
        )
        ruleset, store = synthesize_rules_from_reviews(
            rev_df, labeler="alice", approver_id="bob", require_sod=True
        )
        assert store._path is None
        assert len(ruleset) == 1
        assert len(ruleset.deny_rules) == 1
        assert ruleset[0].created_by == "alice"
        assert ruleset[0].approved_by == "bob"
        assert ruleset[0].approved_at is not None

        # JSON and CSV round-trips preserve deny rules & approver lineage
        jp = tmp_path / "rules.json"
        ruleset.to_json(jp)
        rs_json = MappingRuleSet.from_json(jp)
        assert len(rs_json) == 1 and len(rs_json.deny_rules) == 1
        assert rs_json.deny_rules[0].approved_by == "bob"

        cp = tmp_path / "rules.csv"
        ruleset.to_csv(cp)
        rs_csv = MappingRuleSet.from_csv(cp)
        assert len(rs_csv) == 1 and len(rs_csv.deny_rules) == 1
        assert rs_csv.deny_rules[0].approved_by == "bob"

        # Rejected pair (2000 -> GL-WRONG) is blocked from fuzzy_auto_mapped even with score=1.0
        src = pd.DataFrame(
            {
                "company_code": ["US01"],
                "local_account": ["2000"],
                "name": ["Intercompany Sales"],
            }
        )
        tgt = pd.DataFrame(
            {
                "target_account": ["GL-WRONG"],
                "name": ["Intercompany Sales"],
            }
        )
        matcher = Matcher(
            link_type="link",
            blocking=ExactBlock(["name"]),
            classifier=FSClassifier(),
            scoring_fields=["name"],
        )
        job = FinanceMappingJob(
            rule_set=ruleset,
            policy=MappingPolicy(
                auto_accept_threshold=0.5, review_threshold=0.3, min_auto_accept_evidence=0
            ),
            fuzzy_matcher=matcher,
            fuzzy_scoring_field="name",
        )
        res = job.run(src, tgt)
        assert res.approved_mappings.empty
        assert len(res.review_queue) == 1
        assert "denied_by_mapping_rule" in res.review_queue.iloc[0]["reason_codes"]

    def test_synthesize_rules_handles_space_and_hyphen_headers(self) -> None:
        df = pd.DataFrame({"Vendor ID": ["V1"], "Account-Code": ["A1"], "decision": ["accept"]})
        rules, _ = synthesize_rules_from_reviews(
            df, source_id_col="Vendor ID", target_id_col="Account-Code"
        )
        assert len(rules) == 1


class TestAuditLogJobIntegrityAndValidatorsV11:
    def test_audit_log_rejects_forged_hmac_flag_reserved_keys_and_nan(self) -> None:
        al = AuditLog([AuditEvent("ev", {"x": 1})])
        rec = json.loads(al.to_jsonl())
        rec["hmac_signed"] = True
        assert verify_audit_jsonl(json.dumps(rec)) is False

        rec_bool = json.loads(al.to_jsonl())
        rec_bool["seq"] = False
        assert verify_audit_jsonl(json.dumps(rec_bool)) is False

        with pytest.raises(ValueError, match="reserved"):
            AuditEvent("ev", {"seq": 99})
        with pytest.raises(ValueError, match="empty"):
            AuditLog([]).to_jsonl(hmac_key=b"")
        with pytest.raises(ValueError, match="non-finite"):
            AuditLog([AuditEvent("ev", {"score": float("nan")})]).to_jsonl()

    def test_job_config_hash_data_invariant_hmac_and_index_checks(self) -> None:
        def make_matcher() -> Matcher:
            return Matcher(
                link_type="link",
                blocking=ExactBlock(["currency"]),
                classifier=FSClassifier(),
                scoring_fields=["account_name"],
            )

        t1 = pd.DataFrame(
            {
                "target_account": [f"T{i}" for i in range(6)],
                "account_name": ["Cash", "Bank", "AP", "AR", "Rev", "Exp"],
                "currency": ["USD"] * 6,
            }
        )
        s1 = pd.DataFrame(
            {
                "local_account": [f"A{i}" for i in range(6)],
                "account_name": ["Cash", "Bank", "AP", "AR", "Rev", "Exp"],
                "currency": ["USD"] * 6,
            }
        )
        s2 = pd.DataFrame(
            {
                "local_account": [f"B{i}" for i in range(6)],
                "account_name": ["Zebra", "Yacht", "Xylo", "Walrus", "Violin", "Umb"],
                "currency": ["USD"] * 6,
            }
        )
        key = b"job-hmac-key-1234"
        pol = MappingPolicy(auto_accept_threshold=0.85, review_threshold=0.6)
        r1 = FinanceMappingJob(MappingRuleSet([]), pol, fuzzy_matcher=make_matcher()).run(
            s1, t1, hmac_key=key
        )
        r2 = FinanceMappingJob(MappingRuleSet([]), pol, fuzzy_matcher=make_matcher()).run(
            s2, t1, hmac_key=key
        )
        assert r1.manifest["config_hash"] == r2.manifest["config_hash"]
        assert verify_audit_jsonl(
            r1.audit_log, expected_root_hash=str(r1.manifest["audit_root_hash"]), hmac_key=key
        )

        # Duplicate source index rejected
        s_dup = pd.concat([s1.iloc[[0]], s1.iloc[[0]]])
        with pytest.raises(ValueError, match="source DataFrame must have a unique index"):
            FinanceMappingJob(MappingRuleSet([]), pol).run(s_dup, t1)

        # Missing local_account routed to review (never stringified to "nan")
        s_null = pd.DataFrame(
            {"local_account": [np.nan], "account_name": ["Cash"], "currency": ["USD"]}
        )
        res_null = FinanceMappingJob(MappingRuleSet([]), pol).run(s_null, t1)
        assert res_null.review_queue.iloc[0]["reason_codes"] == ["missing_source_account"]

    def test_capture_labels_excludes_fuzzy_auto_mapped_from_rules_labeler(self) -> None:
        from fuzzymatch_finance import MappingResult

        res = MappingResult(
            approved_mappings=pd.DataFrame(
                {
                    "source_local_account": ["R1", "F1"],
                    "target_account": ["T1", "T2"],
                    "decision_status": ["rule_mapped", "fuzzy_auto_mapped"],
                }
            ),
            review_queue=pd.DataFrame(),
            evidence=pd.DataFrame(),
            audit_log="",
        )
        store = LabeledPairStore(None)
        capture_labels(store, res)
        assert [(p.left_key, p.labeler) for p in store.all()] == [("R1", "rules")]

    def test_scalar_multi_key_rule_isolation(self) -> None:
        r = MappingRule(
            "R1",
            "desc",
            1,
            {"company_code": "US01", "local_account": "1000"},
            {"target_account": "10000"},
        )
        assert r.applies_to("1000") is False
        assert r.applies_to("US01") is False

    def test_identifiers_reject_unicode_upper_expansions(self) -> None:
        assert validate_iban("GB82WE\u017fT12345698765432") is False
        assert validate_cusip("02079\u017f100") is False
        assert validate_lei("549300\u00dfJTIIGC8Y1R12") is False

    def test_composite_scorer_validations_and_injected_scorer(self) -> None:
        with pytest.raises(ValueError, match="Unknown weight"):
            FinancialCompositeScorer(weights={"name": 0.5, "amount": 0.5})
        with pytest.raises(ValueError, match="Unsupported text_scorer"):
            FinancialCompositeScorer(text_scorer="levenshtein")
        custom = RapidFuzzScorer()
        sc = FinancialCompositeScorer(text_scorer=custom)
        assert sc.rapid_fuzz is custom

    @settings(max_examples=20, deadline=None)
    @given(
        cc=st.sampled_from(["US01", "DE01"]),
        acct=st.text(alphabet="0123456789", min_size=4, max_size=6),
    )
    def test_hypothesis_company_code_isolation_on_rules(self, cc: str, acct: str) -> None:
        rule = MappingRule(
            "R_CC",
            "scoped",
            1,
            {"company_code": "US01", "local_account": acct},
            {"target_account": "GL-1"},
        )
        assert rule.applies_to({"company_code": cc, "local_account": acct}) is (cc == "US01")


class TestPhase0SOXHardeningInvariants:
    """Regression tests for B-3, B-4, M-1, M-2, M-3, M-4, M-5, and M-6."""

    def test_b3_hmac_manifest_blocks_local_account_and_extra_columns(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "left_id": ["SAFE-001"],
                "target_id": ["GL-100"],
                "fuzzy_score": [0.92],
            }
        )
        key = b"sox-signing-key-32-bytes-minimum"
        for injected_col in ("local_account", "status", "action", "extra_unmanifested"):
            p = tmp_path / f"inject_{injected_col}.xlsx"
            export_review_xlsx(
                df, p, source_id_col="left_id", target_id_col="target_id", hmac_key=key
            )
            wb = openpyxl.load_workbook(p)
            ws = wb["review"]
            new_col = ws.max_column + 1
            ws.cell(row=1, column=new_col, value=injected_col)
            ws.cell(row=2, column=new_col, value="9999-FRAUD")
            wb.save(p)
            with pytest.raises(ValueError, match="column schema modified"):
                import_review_xlsx(
                    p, source_id_col="left_id", target_id_col="target_id", hmac_key=key
                )

    def test_b4_sod_blocks_stacked_role_prefixes_and_zero_width_unicode(self) -> None:
        review_df = pd.DataFrame(
            {"source_id": ["1000"], "target_id": ["10100"], "decision": ["accept"]}
        )
        bypass_attempts = [
            ("alice", "review:review:alice"),
            ("review:alice", "reviewer:review:alice"),
            ("alice", "alice\u200b"),
            ("approver:alice", "alice\ufeff"),
            ("curator:review:alice", "approver:alice"),
        ]
        for labeler, approver in bypass_attempts:
            with pytest.raises(ValueError, match="Segregation of duties"):
                synthesize_rules_from_reviews(
                    review_df,
                    labeler=labeler,
                    approver_id=approver,
                    require_sod=True,
                )

    @settings(max_examples=30, deadline=None)
    @given(
        payload=st.sampled_from(
            [
                "=CMD|' /C calc'!A0",
                "'=SUM(A1)",
                "''+1+1",
                "-2+3",
                "@SUM(1+1)",
                "  =1+1",
                "\t=1+1",
                "normal_value",
                "2026-01-01T00:00:00Z",
            ]
        )
    )
    def test_m1_bijective_csv_formula_escaping_rules_and_label_store(
        self, tmp_path_factory: pytest.TempPathFactory, payload: str
    ) -> None:
        tmp = tmp_path_factory.mktemp("csv_bij")
        rule = MappingRule(
            rule_id="R1",
            description=payload,
            priority=1,
            condition={"local_account": "1000"},
            target={"target_account": "10100"},
            created_by=payload,
            approved_by=f"mgr-{payload}",
            approved_at=payload,
        )
        csv_path = tmp / "rules.csv"
        raw_csv = MappingRuleSet([rule]).to_csv(csv_path)
        loaded = MappingRuleSet.from_csv(csv_path).rules[0]
        assert loaded.description == payload
        assert loaded.created_by == payload
        assert loaded.approved_by == f"mgr-{payload}"
        assert loaded.approved_at == payload
        if payload.lstrip("'").startswith(("=", "+", "-", "@", "\t")) or payload.lstrip(
            " '"
        ).startswith("="):
            assert f"'{payload}" in raw_csv

        store_path = tmp / "labels.csv"
        store = LabeledPairStore(store_path)
        store.record(payload, "TGT", 1, labeler=payload, dataset_tag=payload)
        disk_text = store_path.read_text(encoding="utf-8")
        if payload.lstrip("'").startswith(("=", "+", "-", "@", "\t")):
            assert f"'{payload}" in disk_text
        reloaded = LabeledPairStore(store_path).history()
        assert len(reloaded) == 1
        assert reloaded[0].left_key == payload
        assert reloaded[0].labeler == payload
        assert reloaded[0].dataset_tag == payload

    def test_m2_concurrent_label_store_extend_no_lost_updates(self, tmp_path: Path) -> None:
        from concurrent.futures import ThreadPoolExecutor

        store_path = tmp_path / "concurrent_labels.csv"
        n_threads = 6
        per_thread = 10

        def worker(tid: int) -> None:
            s = LabeledPairStore(store_path)
            for j in range(per_thread):
                s.record(f"L_{tid}_{j}", f"R_{tid}_{j}", 1, labeler=f"user_{tid}")

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futures = [pool.submit(worker, t) for t in range(n_threads)]
            for fut in futures:
                fut.result()

        final = LabeledPairStore(store_path).history()
        assert len(final) == n_threads * per_thread

    def test_m3_manifest_hashes_bound_into_hmac_audit_chain(self) -> None:
        key = b"sox-audit-signing-key-32-bytes!!"
        src = pd.DataFrame(
            {"company_code": ["US01"], "local_account": ["1000"], "account_name": ["Cash"]}
        )
        tgt = pd.DataFrame({"target_account": ["10100"], "account_name": ["Cash"]})
        job = FinanceMappingJob(
            rule_set=MappingRuleSet([]),
            policy=MappingPolicy(auto_accept_threshold=0.9, review_threshold=0.7),
        )
        res = job.run(src, tgt, hmac_key=key)
        assert verify_audit_jsonl(
            res.audit_log,
            expected_root_hash=str(res.manifest["audit_root_hash"]),
            hmac_key=key,
        )
        events = [json.loads(line) for line in res.audit_log.splitlines() if line.strip()]
        manifest_events = [e for e in events if e["event_type"] == "run_manifest_recorded"]
        assert len(manifest_events) == 1
        ev = manifest_events[0]
        for field in ("config_hash", "lexicon_hash", "data_hash", "deps_fingerprint"):
            assert ev[field] == res.manifest[field]

    def test_m4_import_review_xlsx_fails_closed_without_defusedxml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        df = pd.DataFrame({"source_id": ["S1"], "target_id": ["T1"], "fuzzy_score": [0.9]})
        p = tmp_path / "rev.xlsx"
        export_review_xlsx(df, p)
        monkeypatch.setattr(openpyxl, "DEFUSEDXML", False)
        with pytest.raises(ValueError, match="defusedxml"):
            import_review_xlsx(p)

    def test_h3_fuzzy_fallback_validates_target_account_column(self) -> None:
        src = pd.DataFrame(
            {
                "company_code": ["US01"],
                "local_account": ["1000"],
                "currency": ["USD"],
                "account_name": ["Cash"],
            }
        )
        bad_tgt = pd.DataFrame(
            {"wrong_col": ["10100"], "currency": ["USD"], "account_name": ["Cash"]}
        )
        matcher = Matcher(
            link_type="link",
            blocking=ExactBlock(["currency"]),
            scorer=RapidFuzzScorer(),
            classifier=FSClassifier(),
            scoring_fields=["account_name"],
        )
        job = FinanceMappingJob(
            rule_set=MappingRuleSet([]),
            policy=MappingPolicy(auto_accept_threshold=0.9, review_threshold=0.7),
            fuzzy_matcher=matcher,
            fuzzy_scoring_field="account_name",
        )
        with pytest.raises(ValueError, match="target_account"):
            job.run(src, bad_tgt)

    def test_m6_cli_catches_unsupported_output_extension(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from fuzzymatch_finance.cli import main

        left = tmp_path / "left.csv"
        right = tmp_path / "right.csv"
        pd.DataFrame({"name": ["Acme"]}).to_csv(left, index=False)
        pd.DataFrame({"name": ["Acme"]}).to_csv(right, index=False)
        code = main(["match", str(left), str(right), "-o", str(tmp_path / "out.xls")])
        captured = capsys.readouterr()
        assert code == 1
        assert "Unsupported Excel output format" in captured.err
