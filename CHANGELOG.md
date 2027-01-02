# Changelog — fuzzymatch-finance

All notable changes to **fuzzymatch-finance** are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [SemVer](https://semver.org/).

## [1.1.1] - 2027-01-02

PyPI distribution packaging release (no behavioral or API changes).

### Changed
- Updated core runtime dependency from `fuzzymatch>=1.1.0,<2.0.0` to `fuzzymatch-core>=1.1.1,<2.0.0` to resolve the PyPI namespace collision on `fuzzymatch` (Python import package remains `fuzzymatch`).
- Updated `_TRACKED_PACKAGES` dependency fingerprinting to track `fuzzymatch-core`.
- Added required `authors` field to `CITATION.cff` `references[0]` for CFF 1.2.0 schema compliance.

### Added
- Added `.github/workflows/publish.yml` for automated PyPI OIDC Trusted Publishing on published GitHub Releases.

## [1.1.0] - 2027-01-01

Audit-remediation release strengthening SOX/IFRS controls, workbook manifest integrity, Segregation of Duties, DENY rule persistence, identifier validation, and packaging compatibility with `fuzzymatch>=1.1.0,<2.0.0`.

### Added
- `MappingRule.action` (`"allow"` | `"deny"`), `MappingRuleSet.deny_rules`, and `MappingRuleSet.is_denied()` to persist human rejections and block silent fuzzy auto-accepts on subsequent runs.
- Persisted rule-promotion lineage fields (`created_by`, `approved_by`, `approved_at`) serialized in both `to_json`/`from_json` and formula-escaped `to_csv`/`from_csv`.
- Review workbook `_manifest` v2 covering full ordered non-decision column schema and all non-decision cell values (including `company_code`), with optional `hmac_key` and `run_id` / `expected_run_id` binding.
- Optional `hmac_key` parameter on `FinanceMappingJob.run()` for HMAC-SHA256-signed JSONL audit chains; `status` and `js_divergence` recorded in `score_drift_check` events.
- Exported `cohen_kappa`, `gold_set_report`, `load_lexicon_overrides`, `validate_lexicon_map`, and `RuleResult` in `fuzzymatch_finance.__all__`.
- Hypothesis property-based & adversarial SOX v1.1 regression suite (`tests/adversarial/test_audit_v11_sox_invariants.py`).

### Changed
- Core dependency raised to `fuzzymatch>=1.1.0,<2.0.0` (matches `DEFAULT_LEGAL_SUFFIXES` top-level export and v1.1 core fixes).
- `import_review_xlsx` now defaults to `require_manifest=True` (fail closed), desanitizes headers before manifest verification, and binds ID reads exclusively to manifest-verified columns.
- `synthesize_rules_from_reviews` canonicalizes actor IDs (Unicode NFKC, casefold, whitespace collapse, role-prefix stripping), rejects placeholder `labeler` under `require_sod=True`, emits DENY rules for rejected pairs, avoids leaking temp CSVs when `label_store=None` (in-memory store), and handles non-identifier column headers safely.
- `rules.synthesize_rules_from_reviews` now forwards `approver_id` and `require_sod` with exact signature parity.
- `FinanceMappingJob.run()` snapshots static `PipelineConfig` before `matcher.fit()` (making `config_hash` strictly data-invariant), enforces `source.index.is_unique`, restores `matcher.scoring_fields` without mutating caller state, fails closed on `NaN` competitor scores before sorting, and routes missing `local_account` rows to `needs_review`.
- `FinancialCompositeScorer` validates weight keys (`{"text", "amount", "date"}`) and restricts `text_scorer` strings to the 8 normalized `[0, 1]` similarity methods (preserving injected `RapidFuzzScorer` instances).
- `MappingRule.applies_to()` restricts scalar queries strictly to single-key conditions (preserving multi-key `company_code` isolation).
- `pyproject.toml` `[build-system]` bumped to `setuptools>=77.0.3` for PEP 639 compatibility.
- CI installs `./fuzzymatch` non-editably (preventing PEP 660 finder hook `mypy` failures), adds `ruff format --check`, cleanroom wheel smoke tests, `cache-dependency-path`, and `pandas 2.x`/`3.x` coverage.

### Fixed
- Corrected `review_xlsx` decision label documentation (`accept, reject, pending`) and IBAN/LEI/CUSIP error-detection claims in `README.md`.
- `verify_audit_jsonl` enforces strict RFC 8259 JSON (`allow_nan=False`), `type(seq) is int`, reserved payload key rejection, non-empty `hmac_key`, and authenticates `hmac_signed` presence against `hmac_key`.
- `capture_labels` excludes `fuzzy_auto_mapped` from `labeler="rules"` and keys evidence lookups by `(company_code, source_local_account)` / `ReviewDecisions.pair_outcomes`.
- `validate_iban`, `validate_lei`, and `validate_cusip` check `.isascii()` before `.upper()` to reject `\u017f` and `\u00df` homoglyph/expansion bypasses.
- `review_xlsx` and `cli.py` reject renamed macro archives (`vbaProject.bin`, `.bin`, `macrosheet`), cap ZIP entry count/ratio with streaming byte count, reject `.xlsm`/`.xls` on export, strip ASCII control prefixes in formula sanitization, and write outputs atomically.
- `cohen_kappa` computes marginals in O(n) time via `collections.Counter`.

## [1.0.0] - 2026-11-05

Initial production release of `fuzzymatch-finance` — corporate finance, accounting reconciliation, and FP&A workflow extension built on `fuzzymatch`.

### Added
- **Rule-First Mapping Orchestration** (`fuzzymatch_finance.jobs.FinanceMappingJob`):
  Evaluates deterministic accounting and company rules with prioritized ordering before falling back to probabilistic fuzzy matching.
- **Universal Excel Round-Trip Review** (`fuzzymatch_finance.review_xlsx`):
  Boundary-prioritized Excel export/import round-trips with decision dropdown validation (`accept, reject, pending`), exploration slices for discovering new synonyms, and automated label extraction.
- **Active Rule Synthesis** (`fuzzymatch_finance.label_store.synthesize_rules_from_reviews`):
  Automated induction of deterministic `MappingRule` instances from verified review decisions, accelerating chart of accounts migration.
- **Financial Composite Scoring** (`fuzzymatch_finance.scoring.FinancialCompositeScorer`):
  Specialized composite scoring integrating fuzzy text similarity, continuous amount proximity (`amount_proximity_score`), and invoice date tolerance windows (`date_window_score`).
- **Accounting & Legal Normalizers** (`fuzzymatch_finance.lexicon`):
  - `accounting_normalizer`: Built-in accounting synonym dictionary (`DEFAULT_ACCOUNTING_SYNONYMS`) aligning US, UK, and international chart of accounts terminology.
  - `legal_entity_normalizer` and `strip_legal_suffixes`: Punctuation-tolerant canonical normalization of corporate suffixes.
- **High-Integrity Financial Identifier Validation** (`fuzzymatch_finance.identifiers`):
  - ISO 13616 / ISO 7064 Mod 97-10 IBAN validator (`validate_iban`).
  - ISO 17442 / ISO 7064 Mod 97-10 LEI validator (`validate_lei`).
  - ANSI X9.6 / Luhn Mod 10 CUSIP validator (`validate_cusip`, `validate_cusip_check_digit`).
- **Policy Routing & Guardrails** (`fuzzymatch_finance.policy.MappingPolicy`):
  Configurable auto-accept and review thresholds with thin-evidence candidate guards.
- **Audit Logging & Agreement Metrics**:
  - `AuditEvent` and `AuditLog`: Hash-chained JSONL audit trails (`verify_audit_jsonl`) with execution metadata.
  - `agreement.gold_set_report`: Cohen's kappa and consensus tracking against curated gold standards.
  - Full 256-bit SHA-256 reproducibility manifest (`config_hash`, `lexicon_hash`, `data_hash`, `code_version`, `deps_fingerprint`, `finance_version`, `fuzzymatch_version`, `timestamp`, `rows_source`, `rows_target`, `run_id`, `audit_root_hash`).
- **CLI & Automated Mapping**:
  - `fuzzymatch-finance` command-line interface and `auto_match_finance` workflow pipeline.