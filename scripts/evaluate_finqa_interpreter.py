
"""Evaluate the FinQA interpreter against annotated test programs."""

import json
import math
from collections import Counter
from pathlib import Path

from domaintune.tools.finqa_interpreter import execute_program


DATA_PATH = Path("data/raw/test.json")


def main():
    with DATA_PATH.open(encoding="utf-8") as file:
        records = json.load(file)

    total = len(records)
    executed = 0
    correct = 0
    missing_program = 0
    missing_expected = 0

    failures = Counter()
    examples = []

    for record in records:
        qa = record.get("qa", {})
        program = qa.get("program")
        expected = qa.get("exe_ans")

        if not program:
            missing_program += 1
            continue

        if expected is None:
            missing_expected += 1
            continue

        try:
            expected = float(expected)

            if not math.isfinite(expected):
                missing_expected += 1
                continue

        except (TypeError, ValueError):
            missing_expected += 1
            continue

        try:
            predicted = execute_program(program)
            executed += 1

            is_correct = math.isclose(
                predicted,
                expected,
                rel_tol=1e-3,
                abs_tol=1e-3,
            )

            if is_correct:
                correct += 1
            elif len(examples) < 10:
                examples.append({
                    "question": qa.get("question", ""),
                    "program": program,
                    "expected": expected,
                    "predicted": predicted,
                })

        except NotImplementedError:
            failures["unsupported_operation"] += 1

        except ZeroDivisionError:
            failures["division_by_zero"] += 1

        except (ValueError, TypeError, OverflowError):
            failures["execution_error"] += 1

        except Exception as exc:
            failures[f"unexpected_{type(exc).__name__}"] += 1

    evaluable = total - missing_program - missing_expected

    print("\n========== FINQA INTERPRETER EVALUATION ==========")
    print(f"Total records:             {total}")
    print(f"Missing programs:          {missing_program}")
    print(f"Missing expected values:   {missing_expected}")
    print(f"Evaluable records:         {evaluable}")
    print(f"Successfully executed:     {executed}")
    print(f"Correct results:           {correct}")

    if evaluable:
        print(
            f"Execution coverage:        "
            f"{executed / evaluable * 100:.2f}%"
        )

    if executed:
        print(
            f"Accuracy on executed:      "
            f"{correct / executed * 100:.2f}%"
        )

    print("\nFailure categories:")
    for category, count in failures.most_common():
        print(f"{category:25} {count}")

    print("\nIncorrect execution examples:")
    for example in examples:
        print("-" * 60)
        print("Question: ", example["question"])
        print("Program:  ", example["program"])
        print("Expected: ", example["expected"])
        print("Predicted:", example["predicted"])

    print("\n==================================================")


if __name__ == "__main__":
    main()
