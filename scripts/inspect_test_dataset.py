
import json
from pathlib import Path
from collections import Counter

DATASET = Path("data/processed/test.jsonl")


def main():
    total = 0
    answer_counts = Counter()
    question_lengths = []
    context_lengths = []

    with DATASET.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            messages = record["messages"]

            user_message = next(
                m["content"] for m in messages
                if m["role"] == "user"
            )
            answer = next(
                m["content"] for m in messages
                if m["role"] == "assistant"
            )

            if "\n\nQuestion:\n" not in user_message:
                continue

            context, question = user_message.split(
                "\n\nQuestion:\n", maxsplit=1
            )

            total += 1
            answer_counts[answer.strip()] += 1
            question_lengths.append(len(question))
            context_lengths.append(len(context))

    print(f"Total valid examples: {total}")
    print(f"Unique expected answers: {len(answer_counts)}")
    print(f"Average question length: {sum(question_lengths) / total:.1f}")
    print(f"Average context length: {sum(context_lengths) / total:.1f}")

    print("\nMost common expected answers:")
    for answer, count in answer_counts.most_common(10):
        print(f"{answer}: {count}")


if __name__ == "__main__":
    main()
