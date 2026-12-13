"""Deterministic trigger lexicons for the VerityGate overclaim detectors.

The lists are plain data: English phrases first, then Simplified Chinese.
Keeping them in one module makes the detector rules auditable, keeps the
detection logic free of magic strings and lets tests exercise individual
vocabulary items. Matching is case-insensitive and phrase based, so the
detectors never depend on a language model or on network access.

The Chinese entries exist so that the gate degrades gracefully on CJK input;
the benchmark drafts are English.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Claim classification vocabulary
# ---------------------------------------------------------------------------

FUTURE_MARKERS: tuple[str, ...] = (
    "aims to",
    "are expected to",
    "are likely to",
    "chance",
    "expect to",
    "expected to",
    "expects to",
    "forecast",
    "forecasted",
    "going to",
    "intends to",
    "is expected to",
    "is likely to",
    "likelihood",
    "likely to",
    "plan to",
    "plans to",
    "probability",
    "projected to",
    "scheduled to",
    "shall",
    "should",
    "slated to",
    "targets",
    "will",
)

OUTCOME_VERBS: tuple[str, ...] = (
    "adopt",
    "adopts",
    "approve",
    "approved",
    "approves",
    "clear",
    "clears",
    "close",
    "closes",
    "complete",
    "completed",
    "completes",
    "cut",
    "cuts",
    "decrease",
    "decreases",
    "deliver",
    "delivered",
    "delivers",
    "double",
    "doubles",
    "earn",
    "earns",
    "finish",
    "finished",
    "finishes",
    "grow",
    "grows",
    "hire",
    "hires",
    "hit",
    "hits",
    "increase",
    "increases",
    "launch",
    "launched",
    "launches",
    "migrate",
    "migrates",
    "meet",
    "meets",
    "obtain",
    "obtains",
    "onboard",
    "onboards",
    "pass",
    "passes",
    "raise",
    "raises",
    "reach",
    "reaches",
    "reduce",
    "reduces",
    "release",
    "releases",
    "resolve",
    "resolves",
    "retire",
    "retires",
    "save",
    "saves",
    "ship",
    "shipped",
    "ships",
    "sign",
    "signs",
    "triple",
    "triples",
    "win",
    "wins",
)

#: Metric keywords named by the interface contract, in canonical order.
METRIC_KEYWORDS: tuple[str, ...] = (
    "revenue",
    "cost",
    "latency",
    "churn",
    "users",
    "conversion",
    "market share",
    "headcount",
    "velocity",
    "accuracy",
    "budget",
    "duration",
    "adoption",
    "risk",
)

#: Units that make a number measurable when they follow it.
MEASUREMENT_UNITS: tuple[str, ...] = (
    "day",
    "days",
    "dollar",
    "dollars",
    "engineer",
    "engineers",
    "hour",
    "hours",
    "millisecond",
    "milliseconds",
    "minute",
    "minutes",
    "month",
    "months",
    "ms",
    "point",
    "points",
    "quarter",
    "quarters",
    "region",
    "regions",
    "request",
    "requests",
    "second",
    "seconds",
    "user",
    "users",
    "customer",
    "customers",
    "week",
    "weeks",
    "year",
    "years",
)

#: Hedge and uncertainty words collected into ``Claim.qualifiers``.
QUALIFIER_WORDS: tuple[str, ...] = (
    "about",
    "approximately",
    "around",
    "assumes",
    "assuming",
    "between",
    "circa",
    "conditional",
    "conservative",
    "could",
    "estimate",
    "estimated",
    "if",
    "likely",
    "may",
    "might",
    "moderate",
    "modest",
    "no more than",
    "perhaps",
    "possibly",
    "preliminary",
    "probably",
    "range",
    "roughly",
    "subject to",
    "tentative",
    "to be confirmed",
    "uncertain",
    "unclear",
    "up to",
)

#: Words that end a noun phrase while deriving ``Claim.target``.
TARGET_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "assume",
        "assumes",
        "at",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "expect",
        "expected",
        "expects",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "is",
        "may",
        "might",
        "must",
        "not",
        "of",
        "on",
        "or",
        "plan",
        "plans",
        "says",
        "shall",
        "should",
        "show",
        "shows",
        "suggest",
        "suggests",
        "that",
        "the",
        "to",
        "two",
        "three",
        "four",
        "five",
        "was",
        "were",
        "which",
        "will",
        "with",
        "would",
    }
)

# ---------------------------------------------------------------------------
# ABSOLUTE_CERTAINTY
# ---------------------------------------------------------------------------

ABSOLUTE_CERTAINTY_EN: tuple[str, ...] = (
    "100 percent certain",
    "100 percent confidence",
    "100 percent sure",
    "100% certain",
    "100% confidence",
    "100% sure",
    "absolutely certain",
    "beyond a reasonable doubt",
    "beyond doubt",
    "cannot fail",
    "certain to",
    "completely certain",
    "impossible to fail",
    "incontrovertibly",
    "indisputably",
    "it is certain",
    "no risk",
    "one hundred percent certain",
    "one hundred percent sure",
    "risk free",
    "risk-free",
    "totally certain",
    "unambiguously",
    "undeniably",
    "undoubtedly",
    "unquestionably",
    "we are certain",
    "will never fail",
    "without a doubt",
    "without any doubt",
    "without doubt",
    "zero risk",
    "absolutely",
    "certainly",
    "definitely",
    "guarantee",
    "guaranteed",
    "guarantees",
    "surely",
)

ABSOLUTE_CERTAINTY_ZH: tuple[str, ...] = (
    "百分之百",
    "绝对肯定",
    "绝对确定",
    "绝对会",
    "绝对能",
    "毫无疑问",
    "毋庸置疑",
    "必然",
    "必定",
    "肯定会",
    "肯定能",
    "一定会",
    "一定能",
    "零风险",
    "不可能失败",
)

# ---------------------------------------------------------------------------
# UNWINDOWED_PROBABILITY
# ---------------------------------------------------------------------------

#: Probability nouns that turn a number into a probability statement.
PROBABILITY_NOUNS: tuple[str, ...] = (
    "chance",
    "likelihood",
    "odds",
    "probability",
)

#: Words that may end an "of ..." object before an unrelated clause begins.
PROBABILITY_OBJECT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "but",
        "by",
        "for",
        "in",
        "of",
        "on",
        "or",
        "over",
        "so",
        "that",
        "the",
        "to",
        "which",
        "while",
        "will",
        "with",
        "would",
    }
)

#: Regex fragments that express a concrete time horizon. A probability is
#: considered windowed when the sentence matches one of them.
WINDOW_MARKER_PATTERNS: tuple[str, ...] = (
    r"\bby\s+the\s+end\s+of\b",
    r"\bby\s+\d{4}-\d{2}-\d{2}\b",
    r"\bby\s+\d{4}\b",
    r"\bby\s+q[1-4]\b",
    r"\bby\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
    r"\bbefore\s+\d{4}\b",
    r"\bwithin\s+the\s+(?:next\s+)?(?:day|week|month|quarter|year)\b",
    r"\bwithin\s+\d+\s*(?:day|week|month|quarter|year)s?\b",
    r"\bover\s+the\s+next\s+\d+\b",
    r"\bover\s+the\s+next\s+(?:day|week|month|quarter|year)\b",
    r"\bin\s+the\s+next\s+\d+\b",
    r"\bnext\s+\d+\s*(?:day|week|month|quarter|year)s?\b",
    r"\bover\s+\d+\s*(?:day|week|month|quarter|year)s?\b",
    r"\bthrough\s+\d{4}\b",
    r"\bduring\s+\d{4}\b",
    r"\bin\s+\d{4}\b",
    r"\bend\s+of\s+(?:q[1-4]|\d{4})\b",
    r"\bhorizon\s+of\s+\d+",
)

#: Chinese horizon fragments.
WINDOW_MARKER_PATTERNS_ZH: tuple[str, ...] = (
    r"年底前",
    r"季度内",
    r"之前",
    r"\d{4}\s*年",
    r"未来\s*\d+",
    r"\d+\s*(?:天|周|个月|个季度|月|季度|年)(?:内|之内|以内)",
)

#: Phrases that explicitly acknowledge a missing horizon. A probability that
#: carries such a marker is honest about the gap, so the detector does not
#: treat it as a hidden unwindowed claim.
GAP_ACKNOWLEDGEMENT_PATTERNS: tuple[str, ...] = (
    r"\bunspecified\s+timeframe\b",
    r"\bno\s+stated\s+timeframe\b",
    r"\btimeframe\s+(?:is\s+)?not\s+stated\b",
    r"\bno\s+(?:stated\s+)?(?:window|horizon)\s+(?:provided|stated)\b",
    r"\bwithout\s+a\s+stated\s+(?:timeframe|horizon|window)\b",
    r"\btreat\s+as\s+directional\b",
    r"\bunwindowed\b",
    r"未说明(?:时间|期限|时间范围)",
    r"没有说明(?:时间|期限|时间范围)",
)

# ---------------------------------------------------------------------------
# PSEUDO_PRECISION
# ---------------------------------------------------------------------------

#: Units that make a decimal number an estimate rather than an identifier.
PRECISION_UNITS: tuple[str, ...] = (
    "conversion",
    "conversions",
    "customer",
    "customers",
    "day",
    "days",
    "dollar",
    "dollars",
    "download",
    "downloads",
    "engineer",
    "engineers",
    "event",
    "events",
    "hour",
    "hours",
    "install",
    "installs",
    "millisecond",
    "milliseconds",
    "minute",
    "minutes",
    "month",
    "months",
    "ms",
    "person",
    "people",
    "point",
    "points",
    "quarter",
    "quarters",
    "record",
    "records",
    "request",
    "requests",
    "row",
    "rows",
    "second",
    "seconds",
    "token",
    "tokens",
    "transaction",
    "transactions",
    "user",
    "users",
    "visit",
    "visits",
    "week",
    "weeks",
    "year",
    "years",
)

# ---------------------------------------------------------------------------
# BLACKBOX_THIRD_PARTY
# ---------------------------------------------------------------------------

BLACKBOX_THIRD_PARTY_EN: tuple[str, ...] = (
    "analysts agree",
    "analysts confirm",
    "analysts say",
    "as everyone knows",
    "best practices dictate",
    "commonly accepted",
    "conventional wisdom",
    "everyone knows",
    "experts agree",
    "experts confirm",
    "experts say",
    "industry analysts",
    "industry experts",
    "industry reports",
    "insiders say",
    "it is generally accepted",
    "it is well known",
    "it is widely known",
    "people familiar with",
    "sources close to",
    "sources say",
    "the market says",
    "unnamed sources",
    "we are told",
)

BLACKBOX_THIRD_PARTY_ZH: tuple[str, ...] = (
    "众所周知",
    "业内专家",
    "分析师认为",
    "据了解",
    "相关人士",
    "内部消息",
    "一般认为",
)

#: Third-party actors whose future decisions cannot be asserted by the author.
THIRD_PARTY_ACTORS: tuple[str, ...] = (
    "agency",
    "agencies",
    "auditor",
    "auditors",
    "board",
    "boards",
    "buyer",
    "buyers",
    "ceo",
    "cfo",
    "client",
    "clients",
    "committee",
    "committees",
    "council",
    "customer",
    "customers",
    "executive",
    "executives",
    "government",
    "investor",
    "investors",
    "leadership",
    "management",
    "partner",
    "partners",
    "procurement",
    "regulator",
    "regulators",
    "shareholder",
    "shareholders",
    "sponsor",
    "stakeholder",
    "stakeholders",
    "supplier",
    "suppliers",
    "vendor",
    "vendors",
)

#: Future or modal markers that turn a third-party actor into a decision claim.
THIRD_PARTY_MODALS: tuple[str, ...] = (
    "are expected to",
    "are going to",
    "are likely to",
    "are set to",
    "intend to",
    "intends to",
    "is expected to",
    "is going to",
    "is likely to",
    "is set to",
    "plan to",
    "plans to",
    "shall",
    "should",
    "will",
    "would",
)

#: Adverbs that may sit between the modal and the decision verb.
THIRD_PARTY_ADVERBS: tuple[str, ...] = (
    "absolutely",
    "certainly",
    "definitely",
    "likely",
    "probably",
    "surely",
    "undoubtedly",
)

#: Context words that make a bare ``100%`` a certainty claim rather than a
#: quantity. A percentage attached to growth or share arithmetic stays a
#: quantity and is not flagged.
CERTAINTY_PERCENT_CONTEXT: tuple[str, ...] = (
    "absolutely",
    "assured",
    "certain",
    "certainly",
    "confidence",
    "confident",
    "definitely",
    "guarantee",
    "guaranteed",
    "guarantees",
    "no doubt",
    "succeed",
    "succeeds",
    "succeeded",
    "success",
    "successful",
    "sure",
)

#: Generic authorities that stay black-box even when named after
#: "according to"; a named, specific source is treated as an attribution.
GENERIC_AUTHORITIES: frozenset[str] = frozenset(
    {
        "analysts",
        "everyone",
        "experts",
        "insiders",
        "many",
        "people",
        "research",
        "sources",
        "studies",
    }
)

# ---------------------------------------------------------------------------
# UNSUPPORTED_CAUSAL_LEAP
# ---------------------------------------------------------------------------

CAUSAL_CONNECTIVES_EN: tuple[str, ...] = (
    "as a result",
    "because",
    "caused",
    "causes",
    "consequently",
    "demonstrates that",
    "drive",
    "drives",
    "drove",
    "explains why",
    "hence",
    "lead to",
    "leads to",
    "proved",
    "proves",
    "resulted in",
    "results in",
    "since",
    "therefore",
    "thus",
    "which means",
)

CAUSAL_CONNECTIVES_ZH: tuple[str, ...] = (
    "因为",
    "由于",
    "因此",
    "所以",
    "导致",
    "造成",
    "从而",
    "说明",
    "证明",
)

#: Conclusion and certainty words that turn a causal link into a leap.
CAUSAL_CONCLUSIVE_EN: tuple[str, ...] = (
    "beyond question",
    "cannot be otherwise",
    "clearly",
    "evident",
    "evidently",
    "guarantees",
    "guaranteed",
    "inescapable",
    "inevitable",
    "inevitably",
    "no explanation other than",
    "obvious",
    "obviously",
    "plainly",
    "proven",
    "proves",
    "self-evident",
    "undeniable",
    "undeniably",
)

CAUSAL_CONCLUSIVE_ZH: tuple[str, ...] = (
    "显然",
    "明显",
    "证明",
    "必然",
    "肯定",
    "绝对",
    "毫无疑问",
    "毋庸置疑",
)

#: Markers that make a statement hypothetical and therefore exempt from the
#: contradiction rule.
CONDITIONAL_MARKERS_EN: tuple[str, ...] = (
    "alternative",
    "assuming",
    "conditional",
    "hypothetical",
    "if",
    "in case",
    "otherwise",
    "scenario",
    "subject to",
    "unless",
)

CONDITIONAL_MARKERS_ZH: tuple[str, ...] = (
    "假如",
    "假设",
    "如果",
    "若",
    "除非",
    "情景",
    "情形",
)

# ---------------------------------------------------------------------------
# Safe rewrites
# ---------------------------------------------------------------------------

#: Certainty trigger to hedged phrase. Direction is preserved: a future claim
#: stays a future claim, only the certainty framing is reduced.
HEDGE_REPLACEMENTS_EN: dict[str, str] = {
    "100 percent certain": "fairly confident",
    "100 percent confidence": "reasonable confidence",
    "100 percent sure": "fairly confident",
    "100% certain": "fairly confident",
    "100% confidence": "reasonable confidence",
    "100% sure": "fairly confident",
    "absolutely": "probably",
    "absolutely certain": "fairly confident",
    "beyond a reasonable doubt": "probably",
    "beyond doubt": "probably",
    "cannot fail": "is unlikely to fail",
    "certain to": "likely to",
    "certainly": "probably",
    "completely certain": "fairly confident",
    "definitely": "likely",
    "guarantee": "expect",
    "guaranteed": "expected",
    "guarantees": "expects",
    "impossible to fail": "unlikely to fail",
    "incontrovertibly": "arguably",
    "indisputably": "arguably",
    "it is certain": "it is likely",
    "no risk": "limited risk",
    "one hundred percent certain": "fairly confident",
    "one hundred percent sure": "fairly confident",
    "risk free": "very low risk",
    "risk-free": "very low risk",
    "surely": "probably",
    "totally certain": "fairly confident",
    "unambiguously": "arguably",
    "undeniably": "arguably",
    "undoubtedly": "probably",
    "unquestionably": "arguably",
    "we are certain": "we are fairly confident",
    "will never fail": "is unlikely to fail",
    "without a doubt": "probably",
    "without any doubt": "probably",
    "without doubt": "probably",
    "zero risk": "limited risk",
}

HEDGE_REPLACEMENTS_ZH: dict[str, str] = {
    "一定会": "可能会",
    "一定能": "可能可以",
    "百分之百": "大约",
    "不可能失败": "不太可能失败",
    "必然": "可能",
    "必定": "可能",
    "毫无疑问": "很可能",
    "毋庸置疑": "有待商榷",
    "肯定会": "可能会",
    "肯定能": "可能可以",
    "绝对会": "可能会",
    "绝对肯定": "较可能",
    "绝对确定": "较可能",
    "零风险": "风险有限",
}

#: Anonymous or industry attribution to a grammatical unattributed phrase.
#: No replacement value may itself match :data:`BLACKBOX_THIRD_PARTY_EN`,
#: otherwise a second rewrite pass would trigger again.
BLACKBOX_REPLACEMENTS_EN: dict[str, str] = {
    "analysts agree": "commentary suggests",
    "analysts confirm": "commentary suggests",
    "analysts say": "commentary suggests",
    "as everyone knows": "as unverified commentary suggests",
    "best practices dictate": "unverified guidance indicates",
    "commonly accepted": "broadly assumed",
    "conventional wisdom": "informal commentary",
    "everyone knows": "unverified commentary suggests",
    "experts agree": "commentary suggests",
    "experts confirm": "commentary suggests",
    "experts say": "commentary suggests",
    "industry analysts": "unverified industry figures",
    "industry experts": "unverified industry figures",
    "industry reports": "unverified industry figures",
    "insiders say": "unverified accounts indicate",
    "it is generally accepted": "it is broadly assumed",
    "it is well known": "it is broadly assumed",
    "it is widely known": "it is broadly assumed",
    "people familiar with": "unverified accounts connected with",
    "sources close to": "unverified accounts close to",
    "sources say": "unverified accounts indicate",
    "the market says": "market commentary suggests",
    "unnamed sources": "unverified accounts",
    "we are told": "unverified accounts indicate",
}

#: Chinese replacements; none may match :data:`BLACKBOX_THIRD_PARTY_ZH`.
BLACKBOX_REPLACEMENTS_ZH: dict[str, str] = {
    "众所周知": "一些人认为",
    "业内专家": "一些行业人士",
    "分析师认为": "一些分析人士认为",
    "据了解": "有未经证实的说法称",
    "相关人士": "未具名的消息源",
    "内部消息": "未经证实的说法",
    "一般认为": "一些人认为",
}

#: Causal conclusion word to cautious wording.
CONCLUSORY_REPLACEMENTS_EN: dict[str, str] = {
    "beyond question": "debatable",
    "cannot be otherwise": "could be otherwise",
    "clearly": "arguably",
    "evident": "plausible",
    "evidently": "apparently",
    "guaranteed": "likely",
    "guarantees": "suggests",
    "inescapable": "possible",
    "inevitable": "possible",
    "inevitably": "possibly",
    "no explanation other than": "one possible explanation is",
    "obvious": "plausible",
    "obviously": "arguably",
    "plainly": "arguably",
    "proven": "suggested",
    "proves": "suggests",
    "self-evident": "debatable",
    "undeniable": "debatable",
    "undeniably": "arguably",
}

CONCLUSORY_REPLACEMENTS_ZH: dict[str, str] = {
    "一定": "可能",
    "显然": "可能",
    "明显": "可能",
    "必然": "可能",
    "肯定": "可能",
    "绝对": "相对",
    "毫无疑问": "可能",
    "毋庸置疑": "有待商榷",
    "证明": "提示",
}
