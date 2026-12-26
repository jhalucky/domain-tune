"""Retry failed DomainTune inference records without rerunning successes."""

import argparse
import json
import time
from pathlib import Path

import evaluate_hybrid as evaluator


def retry_failed(delay=1.5):
    if not evaluator.OUTPUT_PATH.exists():
        raise FileNotFoundError(evaluator.OUTPUT_PATH)

    # Load existing results.
    with evaluator.OUTPUT_PATH.open(encoding="utf-8") as file:
        saved_data = json.load(file)

    results = saved_data["results"]

    # Index the original processed dataset by record ID.
    processed_records = {
        record["id"]: record
        for record in evaluator.load_processed_records()
    }

    failed_ids = [
        item["id"]
        for item in results
        if item["status"] == "failed"
    ]

    print("\n========== DOMAINTUNE RETRY ==========")
    print(f"Existing records: {len(results)}")
    print(f"Successful records preserved: "
          f"{sum(r['status'] == 'success' for r in results)}")
    print(f"Failed records to retry: {len(failed_ids)}")
    print("======================================\n")

    if not failed_ids:
        print("No failed records remain.")
        return

    # Keep references to the existing records.
    results_by_id = {
        item["id"]: item
        for item in results
    }

    for index, record_id in enumerate(failed_ids, start=1):
        record = processed_records.get(record_id)

        if record is None:
            print(f"[{index}/{len(failed_ids)}] "
                  f"FAILED | Dataset record not found: {record_id}")
            continue

        result = results_by_id[record_id]

        try:
            context, question = evaluator.extract_context_and_question(
                record
            )

            start_time = time.perf_counter()
            prediction = evaluator.submit_prediction(context, question)
            latency = time.perf_counter() - start_time

            answer_type, expected = evaluator.parse_expected(
                result["expected"]
            )

            result["predicted_text"] = prediction
            result["latency_seconds"] = round(latency, 3)
            result["status"] = "success"
            result["error"] = None
            result["correct"] = False

            if answer_type == "numeric":
                predicted = evaluator.extract_number(prediction)
                result["predicted_numeric"] = predicted
                result["predicted_categorical"] = None

                if predicted is not None:
                    result["correct"] = evaluator.answers_match(
                        predicted, expected
                    )

            elif answer_type == "categorical":
                predicted = evaluator.extract_categorical(prediction)
                result["predicted_categorical"] = predicted
                result["predicted_numeric"] = None

                if predicted is not None:
                    result["correct"] = predicted == expected

            else:
                result["status"] = "skipped"
                result["error"] = "Missing expected answer"

        except Exception as error:
            result["status"] = "failed"
            result["error"] = (
                f"{type(error).__name__}: {error}"
            )

        # Rebuild and save the complete evaluation after every attempt.
        summary = evaluator.build_summary(results, len(results))
        evaluator.save_results(results, summary)

        status = (
            "CORRECT"
            if result["status"] == "success" and result["correct"]
            else "INCORRECT"
            if result["status"] == "success"
            else "FAILED"
        )

        print(
            f"[{index}/{len(failed_ids)}] {status} | "
            f"ID: {record_id} | "
            f"Prediction: {result['predicted_text']} | "
            f"Error: {result['error']}"
        )

        if index < len(failed_ids) and delay > 0:
            time.sleep(delay)

    # Final summary.
    summary = evaluator.build_summary(results, len(results))

    print("\n========== RETRY SUMMARY ==========")
    evaluator.print_summary(summary)
    print(f"\nResults saved to: {evaluator.OUTPUT_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="Retry failed DomainTune evaluation records."
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay between inference requests."
    )

    args = parser.parse_args()

    if args.delay < 0:
        parser.error("--delay cannot be negative.")

    retry_failed(delay=args.delay)


if __name__ == "__main__":
    main()
