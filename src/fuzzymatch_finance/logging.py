"""Tamper-evident hash-chained JSONL audit logging for finance mapping jobs."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Any

_GENESIS_HASH = "0" * 64


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _digest(prev_hash: str, record: dict[str, Any], hmac_key: bytes | None) -> str:
    material = f"{prev_hash}|{_canonical_json(record)}".encode()
    if hmac_key is not None:
        return hmac.new(hmac_key, material, hashlib.sha256).hexdigest()
    return hashlib.sha256(material).hexdigest()


@dataclass(frozen=True)
class AuditEvent:
    """One structured audit event."""

    event_type: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class AuditLog:
    """A sequence of audit events with hash-chained JSONL serialisation."""

    events: list[AuditEvent]

    def _chained_records(
        self,
        *,
        hmac_key: bytes | None = None,
        run_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        records: list[dict[str, Any]] = []
        prev_hash = _GENESIS_HASH
        for seq, event in enumerate(self.events):
            base: dict[str, Any] = {
                "seq": seq,
                "event_type": event.event_type,
                **event.payload,
            }
            if run_id is not None:
                base["run_id"] = run_id
            event_hash = _digest(prev_hash, base, hmac_key)
            record: dict[str, Any] = {
                **base,
                "prev_hash": prev_hash,
                "event_hash": event_hash,
            }
            if hmac_key is not None:
                record["hmac_signed"] = True
            records.append(record)
            prev_hash = event_hash
        return records, prev_hash

    def root_hash(
        self,
        *,
        hmac_key: bytes | None = None,
        run_id: str | None = None,
    ) -> str:
        """Return the terminal SHA-256 / HMAC-SHA256 root hash of the chain."""
        _, root = self._chained_records(hmac_key=hmac_key, run_id=run_id)
        return root

    def to_jsonl(
        self,
        *,
        hmac_key: bytes | None = None,
        run_id: str | None = None,
    ) -> str:
        """Return one hash-chained JSON line per event, trailing newline."""
        records, _ = self._chained_records(hmac_key=hmac_key, run_id=run_id)
        return "".join(json.dumps(rec, sort_keys=True, default=str) + "\n" for rec in records)


def verify_audit_jsonl(
    jsonl_text: str,
    *,
    expected_root_hash: str | None = None,
    hmac_key: bytes | None = None,
) -> bool:
    """Verify hash-chain integrity of a serialized JSONL audit log.

    Returns True iff every line parses as JSON, sequence numbers are contiguous
    starting at 0, every ``prev_hash`` links to the prior ``event_hash`` (from
    the 64-zero genesis hash), every recomputed digest matches, and (when
    provided) the terminal digest equals ``expected_root_hash``.
    """
    lines = [line for line in jsonl_text.splitlines() if line.strip()]
    prev_hash = _GENESIS_HASH
    for expected_seq, line in enumerate(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            return False
        if not isinstance(rec, dict):
            return False
        if rec.get("seq") != expected_seq:
            return False
        if rec.get("prev_hash") != prev_hash:
            return False
        recorded_hash = rec.get("event_hash")
        if not isinstance(recorded_hash, str):
            return False
        base = {k: v for k, v in rec.items() if k not in ("prev_hash", "event_hash", "hmac_signed")}
        computed = _digest(prev_hash, base, hmac_key)
        if not hmac.compare_digest(recorded_hash, computed):
            return False
        prev_hash = recorded_hash
    if expected_root_hash is not None and not hmac.compare_digest(prev_hash, expected_root_hash):
        return False
    return True
