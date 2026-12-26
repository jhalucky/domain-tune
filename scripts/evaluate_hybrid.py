
"""Evaluate deployed DomainTune against the FinQA test set."""

import argparse
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "test.jsonl"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "test.json"

API_BASE = "https://theluckyjha-domaintune-inference.hf.space"
API_SUBMIT = f"{API_BASE}/gradio_api/call/predict"

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "evaluation"
OUTPUT_PATH = OUTPUT_DIR / "hybrid_evaluation.json"

NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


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

    return {
        record["id"]: record.get("qa", {}).get("exe_ans")
        for record in raw_records
    }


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

    content = user_message.split(context_marker, 1)[1]

    if question_marker not in content:
        raise ValueError("Question marker not found.")

    context, question = content.rsplit(question_marker, 1)

    if not context.strip() or not question.strip():
        raise ValueError("Empty context or question.")

    return context.strip(), question.strip()


def auth_headers():
    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is missing. Export your Hugging Face token first."
        )

    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def submit_prediction(context, question, timeout=300):
    headers = auth_headers()

    payload = json.dumps({
        "data": [context, question]
    }).encode("utf-8")

    request = urllib.request.Request(
        API_SUBMIT,
        data=payload,
        headers=headers,
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))

    event_id = result.get("event_id")

    if not event_id:
        raise RuntimeError(f"No event_id returned: {result}")

    result_url = f"{API_SUBMIT}/{event_id}"

    request = urllib.request.Request(
        result_url,
        headers={"Authorization": headers["Authorization"]},
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        stream = response.read().decode("utf-8")

    current_event = None

    for line in stream.splitlines():
        if line.startswith("event:"):
            current_event = line[len("event:"):].strip()

        elif line.startswith("data:"):
            raw_data = line[len("data:"):].strip()

            if current_event == "error":
                raise RuntimeError(
                    f"Gradio inference event failed: {raw_data}"
                )

            if current_event == "complete":
                data = json.loads(raw_data)

                if isinstance(data, list) and data:
                    return str(data[0]).strip()

                raise RuntimeError(
                    f"Unexpected completed response: {data}"
                )

    raise RuntimeError(
        f"No completed prediction in SSE response: {stream[-1500:]}"
    )


def parse_expected(value):
    """Return ('numeric', float) or ('categorical', normalized string)."""

    if value is None:
        return None, None

    text = str(value).strip()

    if not text:
        return None, None

    numeric_text = text.replace(",", "")

    try:
        number = float(numeric_text)

        if math.isfinite(number):
            return "numeric", number

    except ValueError:
        pass

    return "categorical", text.lower().strip(" .!?:;")


def extract_number(answer):
    if answer is None:
        return None

    text = str(answer).replace(",", "").strip()

    if "insufficient information" in text.lower():
        return None

    matches = list(NUMBER_PATTERN.finditer(text))

    if not matches:
        return None

    match = matches[-1]

    try:
        value = float(match.group())

        # Convert an explicitly percentage-formatted final answer
        # into the decimal representation used by FinQA exe_ans.
        suffix = text[match.end():].lstrip().lower()

        if suffix.startswith("%") or suffix.startswith("percent"):
            value /= 100.0

        if math.isfinite(value):
            return value

    except ValueError:
        pass

    return None


def extract_categorical(answer):
    if answer is None:
        return None

    text = str(answer).lower()

    if "insufficient information" in text:
        return None

    matches = re.findall(r"\b(yes|no)\b", text)

    return matches[-1] if matches else None


def answers_match(predicted, expected):
    return math.isclose(
        predicted,
        expected,
        rel_tol=1e-3,
        abs_tol=1e-3,
    )


def save_results(results, summary):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        **summary,
        "results": results,
    }

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temporary_path.replace(OUTPUT_PATH)


def build_summary(results, selected_count):
    successful_results = [
        item for item in results
        if item["status"] == "success"
    ]

    failed = sum(
        item["status"] == "failed"
        for item in results
    )

    skipped = sum(
        item["status"] == "skipped"
        for item in results
    )

    correct = sum(
        item["correct"]
        for item in successful_results
    )

    numeric_results = [
        item for item in successful_results
        if item["answer_type"] == "numeric"
    ]

    categorical_results = [
        item for item in successful_results
        if item["answer_type"] == "categorical"
    ]

    numeric_correct = sum(
        item["correct"] for item in numeric_results
    )

    categorical_correct = sum(
        item["correct"] for item in categorical_results
    )

    latencies = [
        item["latency_seconds"]
        for item in successful_results
        if item["latency_seconds"] is not None
    ]

    return {
        "selected": selected_count,
        "processed": len(results),
        "successful": len(successful_results),
        "failed": failed,
        "skipped": skipped,
        "correct": correct,
        "accuracy": (
            correct / len(successful_results)
            if successful_results else 0
        ),
        "inference_success_rate": (
            len(successful_results) / selected_count
            if selected_count else 0
        ),
        "numeric_total": len(numeric_results),
        "numeric_correct": numeric_correct,
        "numeric_accuracy": (
            numeric_correct / len(numeric_results)
            if numeric_results else None
        ),
        "categorical_total": len(categorical_results),
        "categorical_correct": categorical_correct,
        "categorical_accuracy": (
            categorical_correct / len(categorical_results)
            if categorical_results else None
        ),
        "average_latency_seconds": (
            mean(latencies) if latencies else None
        ),
        "total_latency_seconds": sum(latencies),
    }


def print_summary(summary):
    print("\n========== DOMAINTUNE FINQA EVALUATION ==========")

    print(f"Selected examples:       {summary['selected']}")
    print(f"Processed examples:      {summary['processed']}")
    print(f"Successful inferences:   {summary['successful']}")
    print(f"Failed inferences:       {summary['failed']}")
    print(f"Skipped examples:        {summary['skipped']}")
    print(f"Correct predictions:     {summary['correct']}")

    print(
        f"Inference success rate:  "
        f"{summary['inference_success_rate'] * 100:.2f}%"
    )

    print(
        f"Overall accuracy:        "
        f"{summary['accuracy'] * 100:.2f}%"
    )

    print("\n--- Numeric answers ---")
    print(
        f"Correct:                 "
        f"{summary['numeric_correct']}/{summary['numeric_total']}"
    )

    if summary["numeric_accuracy"] is not None:
        print(
            f"Numeric accuracy:        "
            f"{summary['numeric_accuracy'] * 100:.2f}%"
        )

    print("\n--- Categorical answers ---")
    print(
        f"Correct:                 "
        f"{summary['categorical_correct']}/"
        f"{summary['categorical_total']}"
    )

    if summary["categorical_accuracy"] is not None:
        print(
            f"Categorical accuracy:    "
            f"{summary['categorical_accuracy'] * 100:.2f}%"
        )

    if summary["average_latency_seconds"] is not None:
        print(
            f"\nAverage latency:         "
            f"{summary['average_latency_seconds']:.2f} seconds"
        )

    print("=================================================")


def evaluate(sample_size=20, delay=1.0):
    token = os.environ.get("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Run: export HF_TOKEN=your_token"
        )

    processed = load_processed_records()
    expected_answers = load_expected_answers()

    if sample_size < 0:
        raise ValueError("Sample size cannot be negative.")

    selected = (
        processed[:sample_size]
        if sample_size > 0
        else processed
    )

    results = []

    print("\n========== DOMAINTUNE EVALUATION ==========")
    print(f"Available processed records: {len(processed)}")
    print(f"Selected records:             {len(selected)}")
    print("Authenticated API:            Yes")
    print("Starting inference...\n")

    for index, record in enumerate(selected, start=1):
        record_id = record.get("id")
        expected_raw = expected_answers.get(record_id)

        result = {
            "id": record_id,
            "status": "failed",
            "answer_type": None,
            "expected": expected_raw,
            "predicted_text": None,
            "predicted_numeric": None,
            "predicted_categorical": None,
            "correct": False,
            "latency_seconds": None,
            "error": None,
        }

        answer_type, expected = parse_expected(expected_raw)
        result["answer_type"] = answer_type

        if expected is None:
            result["status"] = "skipped"
            result["error"] = "Missing expected answer"
            results.append(result)

            summary = build_summary(results, index)
            save_results(results, summary)

            print(
                f"[{index}/{len(selected)}] SKIPPED | "
                f"Missing expected answer"
            )
            continue

        try:
            context, question = extract_context_and_question(record)

            start_time = time.perf_counter()

            prediction = submit_prediction(context, question)

            latency = time.perf_counter() - start_time

            result["latency_seconds"] = round(latency, 3)
            result["predicted_text"] = prediction
            result["status"] = "success"

            if answer_type == "numeric":
                predicted = extract_number(prediction)

                result["predicted_numeric"] = predicted

                if predicted is not None:
                    result["correct"] = answers_match(
                        predicted,
                        expected,
                    )

            else:
                predicted = extract_categorical(prediction)

                result["predicted_categorical"] = predicted

                if predicted is not None:
                    result["correct"] = predicted == expected

        except Exception as error:
            result["status"] = "failed"
            result["error"] = (
                f"{type(error).__name__}: {error}"
            )

        results.append(result)

        summary = build_summary(results, index)
        save_results(results, summary)

        status = (
            "CORRECT"
            if result["correct"]
            else "INCORRECT"
            if result["status"] == "success"
            else "FAILED"
        )

        print(
            f"[{index}/{len(selected)}] {status} | "
            f"Expected: {expected_raw} | "
            f"Predicted: {result['predicted_text']} | "
            f"Latency: {result['latency_seconds']}"
        )

        if index < len(selected) and delay > 0:
            time.sleep(delay)

    summary = build_summary(results, len(selected))

    print_summary(summary)
    print(f"\nDetailed results saved to: {OUTPUT_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate deployed DomainTune against FinQA."
    )

    parser.add_argument(
        "--sample",
        type=int,
        default=20,
        help="Number of examples. Use 0 for the full dataset.",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between API requests.",
    )

    args = parser.parse_args()

    evaluate(
        sample_size=args.sample,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
