
import json
from collections import Counter, defaultdict
from pathlib import Path

DATASET = Path("data/raw/test.json")


def main():
    with DATASET.open(encoding="utf-8") as file:
        records = json.load(file)

    operation_counts = Counter()
    operation_examples = defaultdict(list)

    for record in records:
        qa = record.get("qa", {})
        steps = qa.get("steps", [])

        for step in steps:
            operation = step.get("op", "unknown")
            operation_counts[operation] += 1

            if len(operation_examples[operation]) < 3:
                operation_examples[operation].append({
                    "question": qa.get("question", ""),
                    "program": qa.get("program", ""),
                    "answer": qa.get("answer", ""),
                })

    print(f"Total raw records: {len(records)}")
    print(f"Unique operations: {len(operation_counts)}")

    print("\nOperation distribution:")
    for operation, count in operation_counts.most_common():
        print(f"{operation:25} {count:5}")

    print("\nRepresentative examples:")
    for operation, examples in operation_examples.items():
        print(f"\n--- {operation} ---")
        for example in examples:
            print("Question:", example["question"])
            print("Program:", example["program"])
            print("Answer:", example["answer"])


if __name__ == "__main__":
    main()
