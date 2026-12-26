
"""Extract explicitly labelled financial facts from financial context."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FinancialFact:
    metric: str
    value: float
    source_text: str


# Canonical metric names and common textual variations.
METRIC_ALIASES = {
    "revenue": [
        "revenue",
        "total revenue",
        "net sales",
        "sales revenue",
    ],
    "operating_expenses": [
        "operating expenses",
        "operating expense",
        "operating costs",
    ],
    "operating_profit": [
        "operating profit",
        "operating income",
        "ebit",
    ],
    "net_income": [
        "net income",
        "net profit",
        "net earnings",
    ],
    "gross_profit": [
        "gross profit",
    ],
    "cost_of_goods_sold": [
        "cost of goods sold",
        "cost of sales",
        "cogs",
    ],
    "total_assets": [
        "total assets",
    ],
    "total_liabilities": [
        "total liabilities",
    ],
}

NUMBER = (
    r"\(?\s*[$₹£€]?\s*[-+]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?\s*\)?"
    r"%?"
)

CONNECTOR = r"(?:was|were|is|are|stood at|amounted to|:|=)"

# Match only explicit metric labels followed by an explicit value connector.
# Longer aliases are tried first to avoid partial matches.
ALIASES = sorted(
    [
        (alias, metric)
        for metric, aliases in METRIC_ALIASES.items()
        for alias in aliases
    ],
    key=lambda item: len(item[0]),
    reverse=True,
)



def _parse_value(raw_value: str) -> float:
    """Parse financial numbers, currencies, negatives and percentages."""

    text = raw_value.strip()
    text = re.sub(r"[$₹£€]", "", text)
    text = text.replace(",", "").strip()

    is_negative = (
        text.startswith("(")
        and text.endswith(")")
    )

    text = text.strip("()").strip()

    is_percentage = text.endswith("%")

    if is_percentage:
        text = text[:-1].strip()

    value = float(text)

    if is_negative:
        value = -abs(value)

    if is_percentage:
        value /= 100

    return value



def extract_financial_facts(
    context: str,
) -> list[FinancialFact]:
    """
    Extract explicitly labelled financial values from prose.

    This deliberately avoids guessing which unlabeled number belongs
    to which metric.
    """

    if not isinstance(context, str) or not context.strip():
        raise ValueError("Financial context cannot be empty.")

    facts = []
    occupied_spans = []

    for alias, metric in ALIASES:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_])"
            rf"(?P<label>{re.escape(alias)})"
            rf"(?![A-Za-z0-9_])"
            rf"\s+{CONNECTOR}\s*"
            rf"(?P<value>{NUMBER})",
            flags=re.IGNORECASE,
        )

        for match in pattern.finditer(context):
            # Prevent overlapping aliases from creating duplicate facts.
            if any(
                match.start() < end and match.end() > start
                for start, end in occupied_spans
            ):
                continue

            raw_value = match.group("value")

            try:
                value = _parse_value(raw_value)
            except ValueError:
                continue

            if not __import__("math").isfinite(value):
                continue

            facts.append(
                FinancialFact(
                    metric=metric,
                    value=value,
                    source_text=match.group(0),
                )
            )

            occupied_spans.append(match.span())

    return sorted(facts, key=lambda fact: context.find(fact.source_text))


def facts_to_dict(
    facts: list[FinancialFact],
) -> dict[str, list[float]]:
    """Group extracted values by canonical financial metric."""

    grouped = {}

    for fact in facts:
        grouped.setdefault(fact.metric, []).append(fact.value)

    return grouped
