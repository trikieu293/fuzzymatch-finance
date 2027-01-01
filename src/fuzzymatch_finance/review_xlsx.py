"""Universal XLSX review export/import: curator-friendly round-trip.

Supports arbitrary entity datasets (vendors, customers, products, GL accounts)
with side-by-side field diff formatting, OpenPyXL data validation dropdowns,
OWASP-complete bijective formula injection defense, hidden manifest integrity
verification, and dual-contract decision re-import.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .policy import MappingPolicy
from .results import MappingResult

_DECISIONS = '"accept,reject,pending"'
_SHEET = "review"
_MANIFEST_SHEET = "_manifest"
_INJECTION_PREFIXES = ("=", "@", "+", "-", "\t", "\r")
_LEADING_WS_TRIGGERS = ("=", "@", "+", "-")
_DROPDOWN_RE = re.compile(r'^"[A-Za-z0-9_,\- ]+"$')
_MAX_XLSX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024


def _is_formula_trigger(text: str) -> bool:
    return text.startswith(_INJECTION_PREFIXES) or text.lstrip(" \t\r\n").startswith(
        _LEADING_WS_TRIGGERS
    )


def _validate_xlsx_file(path: Path, max_bytes: int = _MAX_XLSX_UNCOMPRESSED_BYTES) -> None:
    if path.suffix.lower() == ".xlsm":
        raise ValueError(f"Macro-enabled .xlsm files are not supported: {path}")
    try:
        with zipfile.ZipFile(path, "r") as zf:
            total = sum(info.file_size for info in zf.infolist())
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid .xlsx archive: {path}") from exc
    if total > max_bytes:
        raise ValueError(
            f"Excel archive uncompressed size ({total} bytes) exceeds limit ({max_bytes})"
        )


def _canonical_digest_value(val: object) -> str:
    if val is None or _safe_isna(val):
        return ""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, np.integer, float, np.floating)):
        f_val = float(val)
        return f"{f_val:.12g}" if np.isfinite(f_val) else str(val)
    return str(val)


def _row_integrity_digest(
    row_idx: int, source_id: object, target_id: object, fuzzy_score: object
) -> str:
    payload = json.dumps(
        {
            "row": row_idx,
            "source_id": _canonical_digest_value(source_id),
            "target_id": _canonical_digest_value(target_id),
            "fuzzy_score": _canonical_digest_value(fuzzy_score),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_isna(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


class ReviewDecisions(dict[str, bool]):
    """Structured container for imported curation decisions.

    Subclasses ``dict[str, bool]`` for backward compatibility with existing
    consumers expecting ``{source_id: is_accepted}``, while attaching the
    underlying resolved DataFrame via ``.dataframe`` and pair-keyed decisions
    via ``.pair_outcomes``.
    """

    def __init__(
        self,
        outcomes: dict[str, bool],
        resolved_df: pd.DataFrame,
        pair_outcomes: dict[tuple[str, str], bool] | None = None,
    ) -> None:
        super().__init__(outcomes)
        self.dataframe = resolved_df
        self.pair_outcomes: dict[tuple[str, str], bool] = (
            dict(pair_outcomes) if pair_outcomes is not None else {}
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Return a copy of the resolved decisions DataFrame."""
        return self.dataframe.copy()


def _sanitize_value(val: Any) -> Any:
    """Bijectively neutralize formula-injection prefixes in string values.

    Prepending ``'`` whenever ``val.lstrip("'")`` begins with a formula trigger
    guarantees ``_desanitize_value(_sanitize_value(s)) == s.replace("\\r\\n", "\\n")``
    for every string ``s``.
    """
    if val is None:
        return None
    if _safe_isna(val):
        return None
    if isinstance(val, (int, np.integer, float, np.floating, bool)):
        return val
    s_val = str(val).replace("\r\n", "\n")
    if _is_formula_trigger(s_val.lstrip("'")):
        return f"'{s_val}"
    return s_val


def _desanitize_value(val: Any) -> Any:
    """Inverse of :func:`_sanitize_value` for strings."""
    if isinstance(val, str) and val.startswith("'") and _is_formula_trigger(val[1:].lstrip("'")):
        return val[1:]
    return val


def _prioritized_with_exploration(
    result: MappingResult,
    policy: MappingPolicy,
    exploration_rate: float,
    seed: int,
) -> pd.DataFrame:
    """Boundary-prioritized queue with a seeded exploration flag column."""
    exported = result.prioritized_review(policy).copy()
    n = len(exported)
    flags = np.zeros(n, dtype=bool)
    if n and exploration_rate > 0:
        rng = np.random.default_rng(seed)
        n_explore = round(n * exploration_rate)
        if n_explore:
            flags[rng.choice(n, size=n_explore, replace=False)] = True
    exported["exploration"] = flags
    return exported


def _resolve_id_col(df: pd.DataFrame, requested: str, fallbacks: Sequence[str]) -> str | None:
    if requested in df.columns:
        return requested
    for cand in fallbacks:
        if cand in df.columns:
            return cand
    return None


def export_review_xlsx(
    results: MappingResult | pd.DataFrame | Any,
    output_path: str | Path | MappingPolicy | None = None,
    path: str | Path | None = None,
    policy: MappingPolicy | None = None,
    source_id_col: str = "source_id",
    target_id_col: str = "target_id",
    diff_cols: Sequence[tuple[str, str]] | None = None,
    exploration_rate: float = 0.10,
    seed: int = 42,
    dropdown_options: str = _DECISIONS,
) -> Path:
    """Write candidate pairs or review queue to an Excel (.xlsx) file for curation."""
    if not _DROPDOWN_RE.match(dropdown_options):
        raise ValueError(f"Invalid dropdown_options formula: {dropdown_options!r}")

    actual_policy: MappingPolicy | None = policy
    target_path: Path | str | None = None

    if isinstance(output_path, MappingPolicy):
        actual_policy = output_path
        target_path = path
    elif output_path is not None:
        target_path = output_path
    elif path is not None:
        target_path = path

    if target_path is None:
        raise ValueError("output_path or path must be specified")

    out_path = Path(target_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(results, MappingResult):
        if actual_policy is not None:
            df = _prioritized_with_exploration(results, actual_policy, exploration_rate, seed)
        else:
            df = results.review_queue_dataframe().copy()
    elif hasattr(results, "review_candidates"):
        df = pd.DataFrame(results.review_candidates).copy()
    elif hasattr(results, "matches"):
        df = pd.DataFrame(results.matches).copy()
    elif isinstance(results, pd.DataFrame):
        df = results.copy()
    else:
        try:
            df = pd.DataFrame(results)
        except Exception as exc:
            raise TypeError(f"Unsupported results type: {type(results)}") from exc

    if df.empty and len(df.columns) == 0:
        df = pd.DataFrame(columns=[source_id_col, target_id_col, "decision"])
    elif "decision" not in df.columns:
        df["decision"] = "pending"
    else:
        df["decision"] = df["decision"].fillna("pending")

    if diff_cols:
        ordered_cols: list[str] = []
        for col_name in [source_id_col, target_id_col, "decision"]:
            if col_name in df.columns and col_name not in ordered_cols:
                ordered_cols.append(col_name)
        for left_c, right_c in diff_cols:
            if left_c in df.columns and left_c not in ordered_cols:
                ordered_cols.append(left_c)
            if right_c in df.columns and right_c not in ordered_cols:
                ordered_cols.append(right_c)
        for c in df.columns:
            if c not in ordered_cols:
                ordered_cols.append(c)
        df = df[ordered_cols]

    wb = Workbook()
    ws = wb.active
    ws.title = _SHEET

    raw_headers = [str(c) for c in df.columns]
    headers = [str(_sanitize_value(h)) for h in raw_headers]

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    decision_header_fill = PatternFill(start_color="2E75B6", end_color="2E75B6", fill_type="solid")

    for col_idx, h_name in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h_name)
        cell.data_type = "s"
        cell.font = header_font
        cell.fill = decision_header_fill if raw_headers[col_idx - 1] == "decision" else header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    diff_pair_indices: list[tuple[int, int]] = []
    if diff_cols:
        for left_c, right_c in diff_cols:
            if left_c in raw_headers and right_c in raw_headers:
                diff_pair_indices.append(
                    (raw_headers.index(left_c) + 1, raw_headers.index(right_c) + 1)
                )

    diff_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")

    for r_idx, row_values in enumerate(df.itertuples(index=False), start=2):
        for col_idx, raw_val in enumerate(row_values, start=1):
            sanitized = _sanitize_value(raw_val)
            cell = ws.cell(row=r_idx, column=col_idx, value=sanitized)
            if isinstance(sanitized, str):
                cell.data_type = "s"

    n_rows = len(df)

    if diff_pair_indices and n_rows > 0:
        for r_idx in range(2, n_rows + 2):
            for l_col, r_col in diff_pair_indices:
                v_l = ws.cell(row=r_idx, column=l_col).value
                v_r = ws.cell(row=r_idx, column=r_col).value
                mismatch = False
                if v_l is None and v_r is None:
                    mismatch = False
                elif v_l is None or v_r is None:
                    mismatch = True
                else:
                    try:
                        fl_l = float(v_l)
                        fl_r = float(v_r)
                        mismatch = abs(fl_l - fl_r) > 1e-6
                    except (ValueError, TypeError):
                        mismatch = str(v_l).strip() != str(v_r).strip()
                if mismatch:
                    ws.cell(row=r_idx, column=l_col).fill = diff_fill
                    ws.cell(row=r_idx, column=r_col).fill = diff_fill

    ws.freeze_panes = "A2"

    if "decision" in raw_headers:
        dec_col_idx = raw_headers.index("decision") + 1
        col_letter = get_column_letter(dec_col_idx)
        dv = DataValidation(type="list", formula1=dropdown_options, allow_blank=False)
        dv.error = "Please select accept, reject, or pending"
        dv.errorTitle = "Invalid Review Decision"
        ws.add_data_validation(dv)
        dv.add(f"{col_letter}2:{col_letter}{max(n_rows + 1, 2)}")

    if "fuzzy_score" in raw_headers and n_rows > 0:
        score_col_idx = raw_headers.index("fuzzy_score") + 1
        col_letter = get_column_letter(score_col_idx)
        ws.conditional_formatting.add(
            f"{col_letter}2:{col_letter}{n_rows + 1}",
            ColorScaleRule(
                start_type="min",
                start_color="FFF5F5",
                end_type="max",
                end_color="B7E1CD",
            ),
        )

    for col in ws.columns:
        first_cell = col[0]
        col_letter = first_cell.column_letter
        max_len = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 45)

    # Hidden integrity manifest sheet for tamper detection on re-import
    src_col = _resolve_id_col(
        df,
        source_id_col,
        ("source_id", "source_local_account", "source_vendor_id", "source_customer_id", "left_id"),
    )
    tgt_col = _resolve_id_col(
        df,
        target_id_col,
        ("target_id", "target_erp_id", "target_account", "suggested_target", "right_id"),
    )
    has_score = "fuzzy_score" in df.columns
    ws_meta = wb.create_sheet(title=_MANIFEST_SHEET)
    ws_meta.sheet_state = "hidden"
    ws_meta.append(["row_idx", "row_sha256"])
    for idx in range(n_rows):
        s_val = df.iloc[idx][src_col] if src_col else None
        t_val = df.iloc[idx][tgt_col] if tgt_col else None
        sc_val = df.iloc[idx]["fuzzy_score"] if has_score else None
        ws_meta.append([idx, _row_integrity_digest(idx, s_val, t_val, sc_val)])

    meta_header = json.dumps(
        {
            "schema_version": 1,
            "n_rows": n_rows,
            "source_id_col": src_col or "",
            "target_id_col": tgt_col or "",
            "has_score": has_score,
        },
        sort_keys=True,
    )
    ws_meta.cell(row=1, column=3, value=meta_header).data_type = "s"

    wb.save(out_path)
    return out_path


def _verify_manifest_sheet(
    in_path: Path,
    frame: pd.DataFrame,
    *,
    require_manifest: bool,
) -> None:
    with pd.ExcelFile(in_path) as xf:
        has_manifest = _MANIFEST_SHEET in xf.sheet_names
        if not has_manifest:
            if require_manifest:
                raise ValueError("Review workbook integrity check failed: missing _manifest sheet")
            return
        meta_df = pd.read_excel(xf, sheet_name=_MANIFEST_SHEET, header=None)

    if meta_df.empty or meta_df.shape[1] < 3:
        raise ValueError("Review workbook integrity check failed: malformed _manifest sheet")
    meta = json.loads(str(meta_df.iloc[0, 2]))
    expected_n = int(meta["n_rows"])
    if len(frame) != expected_n:
        raise ValueError(
            f"Review workbook integrity check failed: expected {expected_n} rows, found {len(frame)}"
        )
    src_col = str(meta["source_id_col"]) or None
    tgt_col = str(meta["target_id_col"]) or None
    has_score = bool(meta["has_score"])

    for idx in range(expected_n):
        expected_hash = str(meta_df.iloc[idx + 1, 1])
        raw_s = frame.iloc[idx][src_col] if src_col and src_col in frame.columns else None
        raw_t = frame.iloc[idx][tgt_col] if tgt_col and tgt_col in frame.columns else None
        raw_sc = (
            frame.iloc[idx]["fuzzy_score"] if has_score and "fuzzy_score" in frame.columns else None
        )
        s_val = _desanitize_value(raw_s)
        t_val = _desanitize_value(raw_t)
        sc_val = _desanitize_value(raw_sc)
        actual_hash = _row_integrity_digest(idx, s_val, t_val, sc_val)
        if not hmac.compare_digest(expected_hash, actual_hash):
            raise ValueError(
                f"Review workbook integrity check failed: row {idx} tampered or modified"
            )


def import_review_xlsx(
    path: str | Path | None = None,
    source_id_col: str = "source_id",
    target_id_col: str = "target_id",
    input_path: str | Path | None = None,
    as_dataframe: bool = False,
    *,
    verify_manifest: bool = True,
    require_manifest: bool = False,
    strict_decisions: bool = False,
) -> ReviewDecisions | pd.DataFrame:
    """Read curated review decisions from an Excel (.xlsx) file with integrity verification."""
    resolved_path = path or input_path
    if resolved_path is None:
        raise ValueError("path or input_path must be provided")

    in_path = Path(resolved_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Review file not found: {in_path}")

    _validate_xlsx_file(in_path)

    with pd.ExcelFile(in_path) as excel_file:
        target_sheet = _SHEET if _SHEET in excel_file.sheet_names else excel_file.sheet_names[0]
        frame = pd.read_excel(excel_file, sheet_name=target_sheet)

    if verify_manifest or require_manifest:
        _verify_manifest_sheet(in_path, frame, require_manifest=require_manifest)

    # Desanitize header names that were sanitized during export
    frame.columns = pd.Index([str(_desanitize_value(str(c))) for c in frame.columns])

    if "decision" not in frame.columns:
        raise ValueError("review sheet missing columns: ['decision']")

    fallbacks = (
        "source_id",
        "source_local_account",
        "source_vendor_id",
        "source_customer_id",
        "left_id",
        "source_key",
    )
    actual_source_id_col = _resolve_id_col(frame, source_id_col, fallbacks)

    if actual_source_id_col is None:
        missing = sorted({source_id_col, "decision"} - set(frame.columns))
        raise ValueError(f"review sheet missing columns: {missing}")

    if frame.empty:
        empty_df = pd.DataFrame(columns=frame.columns)
        return empty_df if as_dataframe else ReviewDecisions({}, empty_df)

    norm_decisions = frame["decision"].astype(str).str.strip().str.lower()
    if strict_decisions:
        valid_tokens = {"accept", "reject", "pending", "", "nan", "none"}
        bad = sorted(set(norm_decisions.unique()) - valid_tokens)
        if bad:
            raise ValueError(f"Invalid decision value(s) in review sheet: {bad}")

    resolved_mask = norm_decisions.isin(["accept", "reject"])
    resolved = frame[resolved_mask].copy()

    for col in resolved.columns:
        resolved[col] = resolved[col].map(_desanitize_value)

    if as_dataframe:
        return resolved

    actual_target_id_col = _resolve_id_col(
        resolved,
        target_id_col,
        ("target_id", "target_erp_id", "target_account", "suggested_target", "right_id"),
    )
    outcomes: dict[str, bool] = {}
    pair_outcomes: dict[tuple[str, str], bool] = {}
    for _, row in resolved.iterrows():
        s_key = str(row[actual_source_id_col])
        accepted = str(row["decision"]).strip().lower() == "accept"
        if actual_target_id_col is not None:
            t_key = str(row[actual_target_id_col])
            pair_outcomes[(s_key, t_key)] = accepted
        # Do not let a subsequent reject overwrite an accepted candidate for the same source_id
        if s_key in outcomes and outcomes[s_key] is True and not accepted:
            continue
        outcomes[s_key] = accepted
    return ReviewDecisions(outcomes, resolved, pair_outcomes=pair_outcomes)
