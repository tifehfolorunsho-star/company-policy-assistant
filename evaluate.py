
import csv
import requests

API_URL = "http://localhost:8000/ask"

with open("test_questions.csv", "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    questions = list(reader)

results = []

for item in questions:
    question = item.get("question", "").strip()

    if not question:
        continue

    try:
        response = requests.post(
            API_URL,
            json={"question": question},
            timeout=120
        )

        data = response.json()

        results.append({
            "id": item.get("id", ""),
            "question": question,
            "answered": data.get("answered", False),
            "answer": data.get("answer", data.get("error", "")),
            "citations": "; ".join(
                f"{c.get('doc_id', '')}#"
                f"{c.get('section', '')}"
                for c in data.get("citations", [])
            ),
            "outcome": "needs_review",
            "notes": "Check answer and citations against policy documents."
        })

        print(f"Completed question {item.get('id', '')}")

    except Exception as error:
        print(f"Error on question {item.get('id', '')}: {error}")

with open("results.csv", "w", newline="", encoding="utf-8") as file:
    fields = [
        "id", "question", "answered", "answer",
        "citations", "outcome", "notes"
    ]
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print(f"\nCreated results.csv with {len(results)} responses.")
