
import json

with open("data/raw/test.json", encoding="utf-8") as f:
    records = json.load(f)

shown = 0

for record in records:
    qa = record.get("qa", {})
    program = qa.get("program", "")

    if not any(op in program for op in [
        "table_average(",
        "table_max(",
        "table_min(",
        "table_sum(",
    ]):
        continue

    print("=" * 80)
    print("QUESTION:", qa.get("question"))
    print("PROGRAM:", program)
    print("ANSWER:", qa.get("answer"))
    print("EXPECTED NUMERIC RESULT:", qa.get("exe_ans"))

    print("\nTABLE:")
    for row in record.get("table", []):
        print(row)

    shown += 1

    if shown == 39:
        break
