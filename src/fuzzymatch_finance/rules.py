"""Deterministic finance mapping rules."""

from __future__ import annotations

import io
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from .results import _escape_csv_cell, _unescape_csv_cell

if TYPE_CHECKING:
    from .label_store import LabeledPairStore


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


_MISSING_RULE_MARKERS = frozenset({"", "nan", "none", "<na>", "null", "n/a", "nat"})


def _is_missing_or_placeholder(value: Any) -> bool:
    if value is None:
        return True
    try:
        if bool(pd.isna(value)):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in _MISSING_RULE_MARKERS


@dataclass(frozen=True)
class RuleResult:
    """The outcome of evaluating a mapping rule against one row."""

    matched: bool
    decision_status: str
    target: dict[str, Any] | None
    reason_codes: list[str]
    rule_id: str | None = None


_SOURCE_ID_ALIASES = (
    "source_id",
    "source_vendor_id",
    "source_customer_id",
    "source_local_account",
    "local_account",
    "left_id",
    "source_key",
)


@dataclass(frozen=True)
class MappingRule:
    """One deterministic company mapping rule."""

    rule_id: str
    description: str
    priority: int
    condition: dict[str, Any]
    target: dict[str, Any]
    action: Literal["allow", "deny"] = "allow"
    created_by: str | None = None
    approved_by: str | None = None
    approved_at: str | None = None

    def __post_init__(self) -> None:
        if self.action not in ("allow", "deny"):
            raise ValueError(
                f"MappingRule {self.rule_id!r} action must be 'allow' or 'deny', got {self.action!r}"
            )
        if not self.condition:
            raise ValueError(f"MappingRule {self.rule_id!r} condition cannot be empty")
        for cond_k, cond_v in self.condition.items():
            if _is_missing_or_placeholder(cond_v):
                raise ValueError(
                    f"MappingRule {self.rule_id!r} condition {cond_k!r} cannot be null/placeholder ({cond_v!r})"
                )

    def applies_to(self, row: pd.Series | dict[str, Any] | str | int) -> bool:
        """Check whether this rule matches the given row or scalar identifier."""
        # 1. Scalar query support: strictly single-key conditions only (prevents
        #    bypassing multi-key company_code/entity isolation).
        if isinstance(row, (str, int)):
            if len(self.condition) != 1:
                return False
            query = str(row)
            if _is_missing_or_placeholder(query):
                return False
            cond_k, cond_v = next(iter(self.condition.items()))
            if cond_k == "local_account_prefix":
                return query.startswith(str(cond_v))
            return str(cond_v) == query

        # 2. Tabular row / dict mapping evaluation
        # Legacy GL prefix & company code support
        if "company_code" in self.condition:
            raw_company = row.get("company_code")
            if _is_missing_or_placeholder(raw_company):
                return False
            if str(raw_company) != str(self.condition["company_code"]):
                return False

        if "local_account_prefix" in self.condition:
            raw_local = row.get("local_account")
            if _is_missing_or_placeholder(raw_local):
                return False
            if not str(raw_local).startswith(str(self.condition["local_account_prefix"])):
                return False

        # General entity dictionary condition matching
        for cond_k, cond_v in self.condition.items():
            if cond_k in ("company_code", "local_account_prefix"):
                continue
            if cond_k in row:
                row_val = row.get(cond_k)
            elif cond_k in _SOURCE_ID_ALIASES:
                row_val = None
                matched_alias = False
                for alias in _SOURCE_ID_ALIASES:
                    if alias in row:
                        row_val = row.get(alias)
                        matched_alias = True
                        break
                if not matched_alias:
                    return False
            else:
                return False

            if _is_missing_or_placeholder(row_val):
                return False
            if str(row_val) != str(cond_v):
                return False

        return True

    def _target_matches(self, target_account: str) -> bool:
        tgt_s = str(target_account)
        for key in ("target_account", "target_id", "target_erp_id", "suggested_target"):
            if key in self.target and self.target[key] is not None:
                if str(self.target[key]) == tgt_s:
                    return True
        return any(v is not None and str(v) == tgt_s for v in self.target.values())

    def evaluate(self, row: pd.Series | dict[str, Any] | str | int) -> RuleResult:
        """Evaluate this rule against a single row or scalar query."""
        if self.applies_to(row):
            if self.action == "deny":
                return RuleResult(
                    matched=False,
                    decision_status="rule_denied",
                    target=dict(self.target),
                    reason_codes=["denied_by_mapping_rule", self.rule_id],
                    rule_id=self.rule_id,
                )
            return RuleResult(
                matched=True,
                decision_status="rule_mapped",
                target=dict(self.target),
                reason_codes=["known_company_mapping_rule"],
                rule_id=self.rule_id,
            )
        return RuleResult(
            matched=False,
            decision_status="unresolved",
            target=None,
            reason_codes=[],
            rule_id=None,
        )


def _rule_to_dict(r: MappingRule) -> dict[str, Any]:
    out: dict[str, Any] = {
        "rule_id": r.rule_id,
        "description": r.description,
        "priority": r.priority,
        "condition": r.condition,
        "target": r.target,
        "action": r.action,
    }
    if r.created_by is not None:
        out["created_by"] = r.created_by
    if r.approved_by is not None:
        out["approved_by"] = r.approved_by
    if r.approved_at is not None:
        out["approved_at"] = r.approved_at
    return out


def _rule_from_dict(r: dict[str, Any]) -> MappingRule:
    raw_action = str(r.get("action", "allow"))
    action: Literal["allow", "deny"] = "deny" if raw_action == "deny" else "allow"
    if raw_action not in ("allow", "deny"):
        raise ValueError(f"Invalid rule action {raw_action!r}; expected 'allow' or 'deny'")
    return MappingRule(
        rule_id=str(r["rule_id"]),
        description=str(r.get("description", "")),
        priority=int(r.get("priority", 100)),
        condition=dict(r["condition"]),
        target=dict(r["target"]),
        action=action,
        created_by=str(r["created_by"]) if r.get("created_by") is not None else None,
        approved_by=str(r["approved_by"]) if r.get("approved_by") is not None else None,
        approved_at=str(r["approved_at"]) if r.get("approved_at") is not None else None,
    )


def _extract_target_id(target: dict[str, Any]) -> str | None:
    for candidate_key in ("target_id", "target_erp_id", "target_account", "target_vendor_id"):
        if candidate_key in target and target[candidate_key] is not None:
            return str(target[candidate_key])
    for val in target.values():
        if val is not None:
            return str(val)
    return None


@dataclass(frozen=True)
class MappingRuleSet:
    """An ordered collection of mapping rules evaluated by priority.

    ``rules`` holds positive ``allow`` rules (preserving v1.0 ``len()`` /
    iteration semantics); ``deny_rules`` holds negative exclusion rules that
    override equal-or-lower-priority allow rules and block fuzzy auto-accepts.
    """

    rules: list[MappingRule] = field(default_factory=list)
    deny_rules: list[MappingRule] = field(default_factory=list)

    def __post_init__(self) -> None:
        allows: list[MappingRule] = []
        denies: list[MappingRule] = list(self.deny_rules)
        for r in self.rules:
            if r.action == "deny":
                denies.append(r)
            else:
                allows.append(r)
        object.__setattr__(self, "rules", sorted(allows, key=lambda r: r.priority))
        object.__setattr__(self, "deny_rules", sorted(denies, key=lambda r: r.priority))

    def __len__(self) -> int:
        return len(self.rules)

    def __iter__(self) -> Iterator[MappingRule]:
        return iter(self.rules)

    def __getitem__(self, index: int) -> MappingRule:
        return self.rules[index]

    def is_denied(
        self,
        row: pd.Series | dict[str, Any] | str | int,
        target_account: str,
    ) -> MappingRule | None:
        """Return the highest-precedence deny rule blocking ``(row, target_account)``."""
        for rule in self.deny_rules:
            if rule.applies_to(row) and rule._target_matches(target_account):
                return rule
        return None

    def apply(self, row: pd.Series | dict[str, Any] | str | int) -> RuleResult:
        """Evaluate all rules by priority; enforce deny precedence and detect conflicts."""
        winning_priority: int | None = None
        matches: list[RuleResult] = []
        for rule in self.rules:
            if winning_priority is not None and rule.priority > winning_priority:
                break
            result = rule.evaluate(row)
            if result.matched:
                winning_priority = rule.priority
                matches.append(result)
        if not matches:
            return RuleResult(
                matched=False,
                decision_status="unresolved",
                target=None,
                reason_codes=[],
                rule_id=None,
            )
        if len(matches) > 1:
            unique_targets = {json.dumps(m.target, sort_keys=True, default=str) for m in matches}
            if len(unique_targets) > 1:
                return RuleResult(
                    matched=False,
                    decision_status="rule_conflict",
                    target=None,
                    reason_codes=["conflicting_equal_priority_rules"],
                    rule_id=None,
                )
        winner = sorted(matches, key=lambda m: str(m.rule_id))[0]
        if winner.target is not None and winning_priority is not None:
            tgt_id = _extract_target_id(winner.target)
            if tgt_id is not None:
                for deny_rule in self.deny_rules:
                    if deny_rule.priority > winning_priority:
                        break
                    if deny_rule.applies_to(row) and deny_rule._target_matches(tgt_id):
                        return RuleResult(
                            matched=False,
                            decision_status="rule_denied",
                            target=None,
                            reason_codes=["denied_by_mapping_rule", deny_rule.rule_id],
                            rule_id=deny_rule.rule_id,
                        )
        return winner

    def match(self, key_or_row: str | int | pd.Series | dict[str, Any]) -> str | None:
        """Convenience method returning the matched target identifier or None."""
        result = self.apply(key_or_row)
        if not result.matched or result.target is None:
            return None
        return _extract_target_id(result.target)

    def to_json(self, path: Path | str | None = None, indent: int = 2) -> str:
        """Serialize rule set (allow + deny rules) to JSON format."""
        payload: dict[str, Any] = {
            "version": "1.1",
            "rules": [_rule_to_dict(r) for r in self.rules],
            "deny_rules": [_rule_to_dict(r) for r in self.deny_rules],
        }
        text = json.dumps(payload, indent=indent, sort_keys=True)
        if path is not None:
            _atomic_write_text(Path(path), text)
        return text

    @classmethod
    def from_json(cls, source: Path | str) -> MappingRuleSet:
        """Load MappingRuleSet from a JSON file path or JSON string."""
        if isinstance(source, Path):
            text = source.read_text(encoding="utf-8")
        else:
            raw_str = str(source).strip()
            if raw_str.startswith(("{", "[")):
                text = str(source)
            elif str(source).endswith(".json"):
                p = Path(source)
                if not p.is_file():
                    raise FileNotFoundError(f"JSON file not found: {source}")
                text = p.read_text(encoding="utf-8")
            else:
                is_file = False
                if "\n" not in str(source) and "\r" not in str(source):
                    try:
                        p = Path(source)
                        if p.is_file():
                            is_file = True
                    except (OSError, ValueError):
                        is_file = False

                if is_file:
                    text = Path(source).read_text(encoding="utf-8")
                else:
                    text = str(source)

        data = json.loads(text)
        if isinstance(data, dict) and "rules" in data:
            raw_rules = data["rules"]
            raw_deny_rules = data.get("deny_rules", [])
        elif isinstance(data, list):
            raw_rules = data
            raw_deny_rules = []
        else:
            raise ValueError(
                "Invalid JSON format for MappingRuleSet: expected dict with 'rules' or list of rules"
            )

        rules = [_rule_from_dict(r) for r in raw_rules]
        deny_rules = [_rule_from_dict(r) for r in raw_deny_rules]
        return cls(rules, deny_rules=deny_rules)

    def to_csv(self, path: Path | str | None = None) -> str:
        """Serialize rule set (allow + deny rules) to formula-escaped CSV format."""
        all_rules = [*self.rules, *self.deny_rules]
        rows = [
            {
                "rule_id": _escape_csv_cell(r.rule_id),
                "description": _escape_csv_cell(r.description),
                "priority": r.priority,
                "action": r.action,
                "condition": json.dumps(r.condition, sort_keys=True),
                "target": json.dumps(r.target, sort_keys=True),
                "created_by": _escape_csv_cell(r.created_by) if r.created_by is not None else "",
                "approved_by": _escape_csv_cell(r.approved_by) if r.approved_by is not None else "",
                "approved_at": _escape_csv_cell(r.approved_at) if r.approved_at else "",
            }
            for r in all_rules
        ]
        df = pd.DataFrame(
            rows,
            columns=[
                "rule_id",
                "description",
                "priority",
                "action",
                "condition",
                "target",
                "created_by",
                "approved_by",
                "approved_at",
            ],
        )
        csv_text = df.to_csv(index=False)
        if path is not None:
            _atomic_write_text(Path(path), csv_text)
        return csv_text

    @classmethod
    def from_csv(cls, source: Path | str) -> MappingRuleSet:
        """Load MappingRuleSet from a CSV file path or CSV string."""
        if isinstance(source, Path):
            df = pd.read_csv(source, keep_default_na=False)
        else:
            raw_str = str(source).strip()
            if "\n" in raw_str or "\r" in raw_str:
                df = pd.read_csv(io.StringIO(str(source)), keep_default_na=False)
            elif str(source).endswith(".csv"):
                p = Path(source)
                if not p.is_file():
                    raise FileNotFoundError(f"CSV file not found: {source}")
                df = pd.read_csv(p, keep_default_na=False)
            else:
                is_file = False
                try:
                    p = Path(source)
                    if p.is_file():
                        is_file = True
                except (OSError, ValueError):
                    is_file = False

                if is_file:
                    df = pd.read_csv(Path(source), keep_default_na=False)
                else:
                    df = pd.read_csv(io.StringIO(str(source)), keep_default_na=False)

        required = {"rule_id", "condition", "target"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV missing required columns: {sorted(required - set(df.columns))}")

        rules: list[MappingRule] = []
        for _, row in df.iterrows():
            cond_val = row["condition"]
            tgt_val = row["target"]
            cond = json.loads(cond_val) if isinstance(cond_val, str) else dict(cond_val)
            tgt = json.loads(tgt_val) if isinstance(tgt_val, str) else dict(tgt_val)
            raw_action = str(row.get("action", "allow") or "allow").strip().lower()
            if raw_action not in ("allow", "deny"):
                raise ValueError(f"Invalid rule action {raw_action!r}; expected 'allow' or 'deny'")
            action: Literal["allow", "deny"] = "deny" if raw_action == "deny" else "allow"
            cb = str(_unescape_csv_cell(row.get("created_by", "")))
            ab = str(_unescape_csv_cell(row.get("approved_by", "")))
            aa = str(_unescape_csv_cell(row.get("approved_at", "")))
            rules.append(
                MappingRule(
                    rule_id=str(_unescape_csv_cell(row["rule_id"])),
                    description=str(_unescape_csv_cell(row.get("description", ""))),
                    priority=int(row.get("priority", 100)),
                    condition=cond,
                    target=tgt,
                    action=action,
                    created_by=cb if cb else None,
                    approved_by=ab if ab else None,
                    approved_at=aa if aa else None,
                )
            )
        return cls(rules)


# Re-export active learning synthesizer from label_store (exact signature parity)
def synthesize_rules_from_reviews(
    review_df: pd.DataFrame | Any,
    label_store: LabeledPairStore | Path | str | None = None,
    source_id_col: str = "source_id",
    target_id_col: str = "target_id",
    decision_col: str = "decision",
    dataset_tag: str = "default",
    labeler: str = "review",
    priority_start: int = 100,
    *,
    approver_id: str | None = None,
    require_sod: bool = False,
) -> tuple[MappingRuleSet, LabeledPairStore]:
    """Re-export of synthesize_rules_from_reviews from label_store."""
    from .label_store import synthesize_rules_from_reviews as _synth

    return _synth(
        review_df=review_df,
        label_store=label_store,
        source_id_col=source_id_col,
        target_id_col=target_id_col,
        decision_col=decision_col,
        dataset_tag=dataset_tag,
        labeler=labeler,
        priority_start=priority_start,
        approver_id=approver_id,
        require_sod=require_sod,
    )
