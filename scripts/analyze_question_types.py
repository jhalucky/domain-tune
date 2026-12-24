
import json
import re
from collections import Counter
from pathlib import Path

DATASET = Path("data/processed/test.jsonl")


def classify(question):
    q = question.lower()

    patterns = {
        "operating_profit": r"operating profit|operating income",
        "operating_profit_margin": r"operating profit margin|operating margin",
        "percentage_change": r"percentage change|percent change|growth rate|increase.*percent|decrease.*percent",
        "revenue_change": r"net change|change in revenue|change in net revenue",
        "profit_growth": r"profit growth|growth in profit",
        "other": r".*",
    }

    for label, pattern in patterns.items():
        if re.search(pattern, q):
            return label

    return "other"


def main():
    counts = Counter()

    with DATASET.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            user = next(
                m["content"] for m in record["messages"]
                if m["role"] == "user"
            )

            if "\n\nQuestion:\n" not in user:
                continue

            question = user.split("\n\nQuestion:\n", 1)[1].strip()
            counts[classify(question)] += 1

    print("Question category distribution:")
    for category, count in counts.most_common():
        print(f"{category:28} {count:5}")


if __name__ == "__main__":
    main()
