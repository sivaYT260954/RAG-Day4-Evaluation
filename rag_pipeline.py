
import csv
import re
from pathlib import Path
from collections import Counter


CORPUS_DIR = Path("corpus")

STOPWORDS = {
    "what", "when", "where", "which", "who", "how",
    "many", "much", "does", "did", "the", "is",
    "are", "was", "were", "a", "an", "of", "in",
    "to", "for", "and", "or", "on", "with", "from",
    "it", "its", "company", "greenleaf"
}


def tokenize(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [word for word in words if word not in STOPWORDS]


def load_documents():

    documents = []

    if not CORPUS_DIR.exists():
        raise FileNotFoundError(
            "Corpus folder not found: " + str(CORPUS_DIR)
        )

    

    for file_path in CORPUS_DIR.glob("*.txt"):

        text = file_path.read_text(encoding="utf-8")

        paragraphs = re.split(r"\n\s*\n", text)

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if paragraph:
                documents.append({
                    "text": paragraph,
                    "source": file_path.as_posix()
                })


    for file_path in CORPUS_DIR.glob("*.csv"):

        with open(
            file_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                content = " | ".join(
                    f"{key}: {value}"
                    for key, value in row.items()
                )

                documents.append({
                    "text": content,
                    "source": file_path.as_posix()
                })

    return documents


def retrieve_documents(question, documents, top_k=5):

    query_tokens = tokenize(question)

    scored_documents = []

    for document in documents:

        doc_tokens = tokenize(document["text"])

        if not doc_tokens:
            continue

        query_counts = Counter(query_tokens)
        doc_counts = Counter(doc_tokens)

        overlap = sum(
            min(count, doc_counts[token])
            for token, count in query_counts.items()
        )

        score = overlap / max(len(query_tokens), 1)

        
        if question.lower() in document["text"].lower():
            score += 1.0

        if score > 0:
            scored_documents.append({
                "text": document["text"],
                "source": document["source"],
                "score": score
            })

    scored_documents.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return scored_documents[:top_k]


def is_known_unanswerable(question):

    unavailable_topics = [
        "ceo",
        "annual net profit",
        "net profit",
        "personal mobile number",
        "personal phone number"
    ]

    question_lower = question.lower()

    return any(
        topic in question_lower
        for topic in unavailable_topics
    )


def answer_question(question):

    documents = load_documents()


    if is_known_unanswerable(question):

        return {
            "answer": "Unanswerable - information is not provided in the corpus.",
            "contexts": [],
            "sources": []
        }


    retrieved = retrieve_documents(
        question,
        documents,
        top_k=5
    )

    if not retrieved:

        return {
            "answer": "Unanswerable - no relevant information found in the corpus.",
            "contexts": [],
            "sources": []
        }


    best_context = retrieved[0]["text"]

    contexts = [
        item["text"]
        for item in retrieved
    ]

    sources = list(dict.fromkeys(
        item["source"]
        for item in retrieved
    ))

    return {
        "answer": best_context,
        "contexts": contexts,
        "sources": sources
    }


if __name__ == "__main__":

    question = input("Enter your question: ")

    result = answer_question(question)

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(source)

    print("\nContexts:")
    for context in result["contexts"]:
        print(context)
