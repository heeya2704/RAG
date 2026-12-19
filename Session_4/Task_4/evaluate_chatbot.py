"""Evaluate pdf_chatbot.answer_question across 10 handbook & out-of-scope questions."""

import csv
import sys
from pathlib import Path

TASK3_DIR = Path(__file__).resolve().parents[1] / "Task_3"
sys.path.insert(0, str(TASK3_DIR))

from pdf_chatbot import answer_question  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_CSV = BASE_DIR / "chatbot_questions.csv"
OUTPUTS_CSV = BASE_DIR / "chatbot_outputs.csv"
SUMMARY_CSV = BASE_DIR / "evaluation_summary.csv"


def run_evaluation() -> None:
    """Run all 10 questions through answer_question() and write chatbot_outputs.csv."""
    with QUESTIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    results = []
    in_total = 0
    in_passed = 0
    out_total = 0
    out_passed = 0

    for row in rows:
        qid = row["question_id"]
        question = row["question"]
        in_handbook = row["in_handbook"].strip().lower() == "true"
        expected = row["expected_keyword"].strip()

        res = answer_question(question)
        answer = res["answer"].strip()
        pages = ",".join(str(p) for p in res["pages"])

        if in_handbook:
            in_total += 1
            correct = expected.lower() in answer.lower()
            if correct:
                in_passed += 1
        else:
            out_total += 1
            correct = answer == "Not in the handbook."
            if correct:
                out_passed += 1

        results.append(
            {
                "question": question,
                "answer": answer,
                "source_pages": pages,
                "correct": correct,
            }
        )
        status = "PASS" if correct else "FAIL"
        print(f"[{status}] Q{qid}: {answer} (pages={pages or '-'})")

    with OUTPUTS_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question", "answer", "source_pages", "correct"],
        )
        writer.writeheader()
        writer.writerows(results)

    total = in_total + out_total
    total_passed = in_passed + out_passed
    summary_rows = [
        {
            "category": "In-Handbook Questions",
            "passed": in_passed,
            "total": in_total,
            "accuracy_pct": round(100 * in_passed / in_total, 1) if in_total else 0.0,
        },
        {
            "category": "Out-of-Handbook Refusals",
            "passed": out_passed,
            "total": out_total,
            "accuracy_pct": round(100 * out_passed / out_total, 1) if out_total else 0.0,
        },
        {
            "category": "Overall",
            "passed": total_passed,
            "total": total,
            "accuracy_pct": round(100 * total_passed / total, 1) if total else 0.0,
        },
    ]

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["category", "passed", "total", "accuracy_pct"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSummary:")
    for s in summary_rows:
        print(f"  {s['category']}: {s['passed']}/{s['total']} ({s['accuracy_pct']}%)")


if __name__ == "__main__":
    run_evaluation()
