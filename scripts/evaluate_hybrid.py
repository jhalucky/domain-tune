
"""Evaluate the deployed DomainTune model against FinQA."""

import argparse
import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "test.jsonl"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "test.json"

API_BASE = (
    "https://theluckyjha-domaintune-inference.hf.space"
)

API_SUBMIT = f"{API_BASE}/gradio_api/call/predict"

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "evaluation"


def load_processed_records():
    records = []

    with PROCESSED_PATH.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def load_expected_answers():
    with RAW_PATH.open(encoding="utf-8") as file:
        raw_records = json.load(file)

    expected = {}

    for record in raw_records:
        qa = record.get("qa", {})
        expected[record["id"]] = qa.get("exe_ans")

    return expected


def extract_context_and_question(record):
    messages = record["messages"]

    user_message = next(
        message["content"]
        for message in messages
        if message["role"] == "user"
    )

    context_marker = "Financial Context:\n"
    question_marker = "\n\nQuestion:\n"

    if context_marker not in user_message:
        raise ValueError("Financial Context marker not found.")

    context_and_question = user_message.split(
        context_marker, 1
    )[1]

    if question_marker not in context_and_question:
        raise ValueError("Question marker not found.")

    context, question = context_and_question.rsplit(
        question_marker, 1
    )

    if not context.strip() or not question.strip():
        raise ValueError("Empty context or question.")

    return context.strip(), question.strip()


def submit_prediction(context, question, timeout=120):
    payload = json.dumps({
        "data": [context, question]
    }).encode("utf-8")

    request = urllib.request.Request(
        API_SUBMIT,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(
        request, timeout=timeout
    ) as response:
        result = json.loads(response.read().decode("utf-8"))

    event_id = result.get("event_id")

    if not event_id:
        raise RuntimeError(
            f"No event_id returned: {result}"
        )

    result_url = f"{API_SUBMIT}/{event_id}"

    request = urllib.request.Request(result_url)

    with urllib.request.urlopen(
        request, timeout=timeout
    ) as response:
        stream = response.read().decode("utf-8")

    for line in stream.splitlines():
        if line.startswith("data:"):
            data = json.loads(line[5:].strip())

            if isinstance(data, list) and data:
                return str(data[0])

    raise RuntimeError(
        f"No prediction found in API response: {stream}"
    )


def extract_number(answer):
    if answer is None:
        return None

    text = str(answer).strip().replace(",", "")

    if not text:
        return None

    if "insufficient information" in text.lower():
        return None

    matches = re.findall(
        r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
        text,
    )

    if not matches:
        return None

    try:
        value = float(matches[-1])

        if math.isfinite(value):
            return value

    except ValueError:
        pass

    return None


def answers_match(predicted, expected):
    return math.isclose(
        predicted,
        expected,
        rel_tol=1e-3,
        abs_tol=1e-3,
    )


def evaluate(sample_size=20, delay=1.0):
    processed = load_processed_records()
    expected_answers = load_expected_answers()

    if sample_size <= 0:
        raise ValueError("Sample size must be greater than zero.")

    selected = processed[:sample_size]

    results = []

    successful = 0
    correct = 0
    invalid_predictions = 0
    failures = 0

    latencies = []

    print("\n========== DOMAINTUNE HYBRID EVALUATION ==========")
    print(f"Processed records: {len(processed)}")
    print(f"Selected records:  {len(selected)}")
    print("Starting inference...\n")

    for index, record in enumerate(selected, start=1):
        record_id = record.get("id")

        expected_raw = expected_answers.get(record_id)

        result = {
            "id": record_id,
            "status": "failed",
            "expected": expected_raw,
            "predicted_text": None,
            "predicted_numeric": None,
            "correct": False,
            "latency_seconds": None,
            "error": None,
        }

        if expected_raw is None:
            result["error"] = "Missing expected answer"
            failures += 1
            results.append(result)
            print(f"[{index}/{len(selected)}] Missing expected answer")
            continue

        try:
            expected = float(expected_raw)

            if not math.isfinite(expected):
                raise ValueError("Non-finite expected answer")

            context, question = extract_context_and_question(
                record
            )

            start_time = time.perf_counter()

            prediction = submit_prediction(
                context,
                question,
            )

            latency = time.perf_counter() - start_time
            latencies.append(latency)

            predicted = extract_number(prediction)

            successful += 1

            result["status"] = "success"
            result["predicted_text"] = prediction
            result["predicted_numeric"] = predicted
            result["latency_seconds"] = round(latency, 3)

            if predicted is None:
                invalid_predictions += 1
            else:
                result["correct"] = answers_match(
                    predicted,
                    expected,
                )

                if result["correct"]:
                    correct += 1

        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            KeyError,
            ValueError,
            RuntimeError,
        ) as error:
            failures += 1
            result["error"] = str(error)

        except Exception as error:
            failures += 1
            result["error"] = (
                f"{type(error).__name__}: {error}"
            )

        results.append(result)

        status = (
            "CORRECT"
            if result["correct"]
            else "INCORRECT"
            if result["status"] == "success"
            else "FAILED"
        )

        print(
            f"[{index}/{len(selected)}] "
            f"{status} | "
            f"Expected: {result['expected']} | "
            f"Predicted: {result['predicted_text']} | "
            f"Latency: {result['latency_seconds']}"
        )

        if index < len(selected) and delay > 0:
            time.sleep(delay)

    total = len(selected)

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Total examples:          {total}")
    print(f"Successful inferences:   {successful}")
    print(f"Failed inferences:       {failures}")
    print(f"Invalid predictions:     {invalid_predictions}")
    print(f"Correct predictions:     {correct}")

    if total:
        print(
            f"Inference success rate:  "
            f"{successful / total * 100:.2f}%"
        )

    if successful:
        print(
            f"Accuracy (all success):  "
            f"{correct / successful * 100:.2f}%"
        )

    if latencies:
        print(
            f"Average latency:         "
            f"{mean(latencies):.2f} seconds"
        )

    print("========================================")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "hybrid_evaluation.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "total": total,
                "successful": successful,
                "failed": failures,
                "invalid_predictions": invalid_predictions,
                "correct": correct,
                "accuracy": (
                    correct / successful
                    if successful else 0
                ),
                "average_latency_seconds": (
                    mean(latencies) if latencies else None
                ),
                "results": results,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nDetailed results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate deployed DomainTune on FinQA."
    )

    parser.add_argument(
        "--sample",
        type=int,
        default=20,
        help="Number of examples to evaluate.",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between API requests in seconds.",
    )

    args = parser.parse_args()

    evaluate(
        sample_size=args.sample,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
