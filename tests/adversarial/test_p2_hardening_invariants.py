"""Adversarial & invariant tests verifying P2 hardening and logging/results coverage."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from fuzzymatch_finance import (
    AuditEvent,
    AuditLog,
    MappingPolicy,
    MappingResult,
    verify_audit_jsonl,
)
from fuzzymatch_finance.results import _atomic_write_text, _escape_csv_cell


class TestAuditJsonlTamperMatrix:
    def _sample_log(self) -> AuditLog:
        return AuditLog(
            events=[
                AuditEvent(event_type="rule_mapping_applied", payload={"row": 1, "target": "T1"}),
                AuditEvent(event_type="fuzzy_mapping_applied", payload={"row": 2, "target": "T2"}),
            ]
        )

    def test_verify_rejects_every_structural_and_crypto_tamper(self) -> None:
        log = self._sample_log()
        valid_jsonl = log.to_jsonl(run_id="run-1")
        root = log.root_hash(run_id="run-1")
        assert verify_audit_jsonl(valid_jsonl, expected_root_hash=root) is True

        # 1. Invalid JSON
        assert verify_audit_jsonl("{not-json\n") is False

        # 2. Valid JSON, non-dict record
        assert verify_audit_jsonl("[1, 2, 3]\n") is False

        # 3. Non-contiguous seq
        lines = [json.loads(line) for line in valid_jsonl.splitlines() if line.strip()]
        bad_seq = json.loads(json.dumps(lines[0]))
        bad_seq["seq"] = 5
        assert verify_audit_jsonl(json.dumps(bad_seq) + "\n") is False

        # 4. Broken prev_hash link
        bad_prev = json.loads(json.dumps(lines[0]))
        bad_prev["prev_hash"] = "f" * 64
        assert verify_audit_jsonl(json.dumps(bad_prev) + "\n") is False

        # 5. Non-string event_hash
        bad_hash_type = json.loads(json.dumps(lines[0]))
        bad_hash_type["event_hash"] = 12345
        assert verify_audit_jsonl(json.dumps(bad_hash_type) + "\n") is False

        # 6. Modified payload failing digest check
        bad_payload = json.loads(json.dumps(lines[0]))
        bad_payload["target"] = "EVIL"
        assert verify_audit_jsonl(json.dumps(bad_payload) + "\n") is False

        # 7. Mismatched expected_root_hash
        assert verify_audit_jsonl(valid_jsonl, expected_root_hash="a" * 64) is False

    def test_hmac_signed_log_verification(self) -> None:
        key = b"sox-audit-signing-key"
        wrong_key = b"wrong-key"
        log = self._sample_log()
        signed = log.to_jsonl(hmac_key=key, run_id="run-hmac")
        root = log.root_hash(hmac_key=key, run_id="run-hmac")

        assert verify_audit_jsonl(signed, expected_root_hash=root, hmac_key=key) is True
        assert verify_audit_jsonl(signed, expected_root_hash=root, hmac_key=wrong_key) is False
        assert verify_audit_jsonl(signed, expected_root_hash=root, hmac_key=None) is False


class TestResultsEscapingAndAtomicCleanup:
    def test_escape_csv_cell_handles_whitespace_crlf_and_non_strings(self) -> None:
        assert _escape_csv_cell(123) == 123
        assert _escape_csv_cell(None) is None
        assert _escape_csv_cell("  =1+1") == "'  =1+1"
        assert _escape_csv_cell("=a\r\nb") == "'=a\nb"
        assert _escape_csv_cell("normal") == "normal"

    def test_atomic_write_text_cleans_temp_file_on_replace_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "audit.jsonl"

        def _boom(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            raise OSError("simulated disk failure")

        monkeypatch.setattr(os, "replace", _boom)
        with pytest.raises(OSError, match="simulated disk failure"):
            _atomic_write_text(target, "payload\n")

        assert not target.exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_prioritized_review_handles_empty_or_unscored_queue(self) -> None:
        policy = MappingPolicy(auto_accept_threshold=0.9, review_threshold=0.6)
        res = MappingResult(
            approved_mappings=pd.DataFrame(),
            review_queue=pd.DataFrame({"source_local_account": ["A"]}),
            evidence=pd.DataFrame(),
            audit_log="",
            manifest={},
        )
        assert res.prioritized_review(policy)["source_local_account"].tolist() == ["A"]
