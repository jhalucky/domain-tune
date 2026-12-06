
import math
import re
from decimal import Decimal, InvalidOperation


NUMBER_PATTERN = (
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


def normalize_answer(answer: str) -> str:
    """Normalize an answer for exact string comparison."""
    answer = str(answer).strip().lower()
    answer = answer.replace(",", "")
    answer = re.sub(r"\s+", " ", answer)
    return answer.rstrip(".")


def extract_number(answer: str) -> Decimal | None:
    """Extract the final numerical value from an answer.

    This is a heuristic for verbose model outputs. It assumes
    the final numerical value represents the proposed answer.
    """
    cleaned = str(answer).replace(",", "")
    matches = re.findall(NUMBER_PATTERN, cleaned)

    if not matches:
        return None

    try:
        return Decimal(matches[-1])
    except InvalidOperation:
        return None


def numerical_accuracy(
    prediction: str,
    reference: str,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-4,
) -> float:
    """Compare the final predicted number with the reference."""
    predicted_number = extract_number(prediction)
    reference_number = extract_number(reference)

    if predicted_number is None or reference_number is None:
        return 0.0

    return float(
        math.isclose(
            float(predicted_number),
            float(reference_number),
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
    )


def exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 for a normalized exact match."""
    return float(
        normalize_answer(prediction) == normalize_answer(reference)
    )


def token_f1(prediction: str, reference: str) -> float:
    """Calculate token-level F1 using whitespace tokenization."""
    predicted_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()

    if not predicted_tokens or not reference_tokens:
        return float(predicted_tokens == reference_tokens)

    common = sum(
        min(predicted_tokens.count(token), reference_tokens.count(token))
        for token in set(predicted_tokens)
    )

    if common == 0:
        return 0.0

    precision = common / len(predicted_tokens)
    recall = common / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)
