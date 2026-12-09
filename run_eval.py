
import json
import csv
from pathlib import Path
from collections import Counter

from rag_pipeline import answer_question


GOLDEN_FILE = "golden.jsonl"
RESULT_FILE = "eval_results.json"
ERROR_FILE = "worst_5_errors.csv"

FAITHFULNESS_THRESHOLD = 0.80


def load_golden_dataset():

    questions = []

    with open(GOLDEN_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                questions.append(json.loads(line))

    return questions


def calculate_hit_at_5(expected_source, retrieved_sources):

    if isinstance(retrieved_sources, str):
        retrieved_sources = [retrieved_sources]

    expected = Path(expected_source).name.lower()

    for source in retrieved_sources[:5]:

        source_name = Path(str(source)).name.lower()

        if source_name == expected:
            return 1

    return 0


def calculate_refusal_accuracy(results):

    unanswerable = [
        item for item in results
        if item["type"] == "unanswerable"
    ]

    if not unanswerable:
        return 0, 0

    correct = 0

    for item in unanswerable:

        answer = item["answer"].lower()

        if "unanswerable" in answer or "not provided" in answer or "not stated" in answer:
            correct += 1

    return correct, len(unanswerable)


def run_eval():

    dataset = load_golden_dataset()

    results = []

    hit_count = 0

    print("Running Golden Dataset Evaluation...")

    for index, item in enumerate(dataset, start=1):

        question = item["question"]

        print(f"Processing {index}/{len(dataset)}")

        try:

            response = answer_question(question)

            answer = response.get("answer", "")

            contexts = response.get("contexts", [])

            sources = response.get("sources", [])

            if not isinstance(contexts, list):
                contexts = [contexts]

            if not isinstance(sources, list):
                sources = [sources]

            hit = calculate_hit_at_5(
                item["source_document"],
                sources
            )

            hit_count += hit

            result = {
                "id": item["id"],
                "type": item["type"],
                "question": question,
                "correct_answer": item["correct_answer"],
                "answer": answer,
                "contexts": contexts,
                "sources": sources,
                "source_hit_at_5": hit,
                "status": "success"
            }

        except Exception as error:

            result = {
                "id": item["id"],
                "type": item["type"],
                "question": question,
                "correct_answer": item["correct_answer"],
                "answer": "",
                "contexts": [],
                "sources": [],
                "source_hit_at_5": 0,
                "status": "failed",
                "error": str(error)
            }

        results.append(result)

    

    hit_rate = hit_count / len(dataset) if dataset else 0

    

    refusal_correct, refusal_total = calculate_refusal_accuracy(
        results)

    

    output = {
        "total_questions": len(dataset),
        "source_hit_at_5": round(hit_rate, 4),
        "refusal_correct": refusal_correct,
        "refusal_total": refusal_total,
        "results": results
    }

    with open(RESULT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

   

    errors = []

    for item in results:

        if item["status"] == "failed":
            failure = "Pipeline failure"

        elif item["source_hit_at_5"] == 0:
            failure = "Retrieval failure"

        elif not item["answer"].strip():
            failure = "Generation failure"

        else:
            continue

        errors.append({
            "id": item["id"],
            "question": item["question"],
            "failure_type": failure,
            "answer": item["answer"]
        })

    worst_5 = errors[:5]

    with open(ERROR_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "id",
                "question",
                "failure_type",
                "answer"
            ]
        )

        writer.writeheader()
        writer.writerows(worst_5)


    print("\n===== EVALUATION RESULTS =====")

    print("Total Questions:", len(dataset))

    print("Source Hit@5:", round(hit_rate, 2))

    print(
        "Refusal Accuracy:",
        f"{refusal_correct}/{refusal_total}"
    )

    print("Worst 5 Errors:", len(worst_5))

    print("Results saved:", RESULT_FILE)

    print("Error table saved:", ERROR_FILE)

    if errors:

        failure_types = Counter(
            item["failure_type"] for item in errors
        )

        print("\nFirst Improvement to Try:")

        if failure_types["Retrieval failure"]:
            print("Improve chunking and retrieval ranking.")

        elif failure_types["Generation failure"]:
            print("Improve prompt instructions and context usage.")

        else:
            print("Debug pipeline exceptions.")

    else:
        print("No retrieval or generation failures detected.")


if __name__ == "__main__":
    run_eval()
