"""fuzzymatch-finance public API."""

from __future__ import annotations

__version__ = "1.1.1"

from .agreement import cohen_kappa, gold_set_report
from .cli import (
    FinanceMatchResults,
    FinanceSummaryMetrics,
    auto_match_finance,
)
from .escalation import LLMSuggestion
from .identifiers import (
    validate_cusip,
    validate_cusip_check_digit,
    validate_iban,
    validate_lei,
)
from .jobs import FinanceMappingJob
from .label_store import (
    LabeledPair,
    LabeledPairStore,
    LabelStore,
    capture_labels,
    synthesize_rules_from_reviews,
)
from .lexicon import (
    DEFAULT_ACCOUNTING_SYNONYMS,
    DEFAULT_LEGAL_SUFFIXES,
    accounting_normalizer,
    legal_entity_normalizer,
    load_lexicon_overrides,
    strip_legal_suffixes,
    validate_lexicon_map,
)
from .logging import AuditEvent, AuditLog, verify_audit_jsonl
from .policy import MappingPolicy
from .results import MappingResult
from .review_xlsx import (
    ReviewDecisions,
    export_review_xlsx,
    import_review_xlsx,
)
from .rules import MappingRule, MappingRuleSet, RuleResult
from .scoring import (
    FinancialCompositeScorer,
    amount_proximity_score,
    date_window_score,
)

__all__ = [
    "DEFAULT_ACCOUNTING_SYNONYMS",
    "DEFAULT_LEGAL_SUFFIXES",
    "AuditEvent",
    "AuditLog",
    "FinanceMappingJob",
    "FinanceMatchResults",
    "FinanceSummaryMetrics",
    "FinancialCompositeScorer",
    "LLMSuggestion",
    "LabelStore",
    "LabeledPair",
    "LabeledPairStore",
    "MappingPolicy",
    "MappingResult",
    "MappingRule",
    "MappingRuleSet",
    "ReviewDecisions",
    "RuleResult",
    "accounting_normalizer",
    "amount_proximity_score",
    "auto_match_finance",
    "capture_labels",
    "cohen_kappa",
    "date_window_score",
    "export_review_xlsx",
    "gold_set_report",
    "import_review_xlsx",
    "legal_entity_normalizer",
    "load_lexicon_overrides",
    "strip_legal_suffixes",
    "synthesize_rules_from_reviews",
    "validate_cusip",
    "validate_cusip_check_digit",
    "validate_iban",
    "validate_lei",
    "validate_lexicon_map",
    "verify_audit_jsonl",
]
