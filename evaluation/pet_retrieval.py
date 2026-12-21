"""Run with python -m evaluation.pet_retrieval against the Pet Health Passport index."""
import argparse
from src.embeddings import EmbeddingGenerator
from src.vector_store import FaissVectorStore
from src.retriever import SemanticRetriever

CASES = [
    ("is there weight tracking option", "weight & growth tracking"),
    ("is there weight tracking and growth option", "weight & growth tracking"),
    ("Can I monitor my pet's weight?", "weight & growth tracking"),
    ("How can I tell if my dog is gaining weight?", "weight & growth tracking"),
    ("Can one owner manage several pets?", "multiple pets"),
    ("How does the vet scan the QR code?", "veterinarian can scan"),
    ("When is Bruno's rabies vaccination due?", "7 days"),
    ("Which roles should a student project start with?", "student project"),
    ("Does the app track sleep?", None),
    ("Can I book a flight?", None),
    ("Does the passport include GPS tracking?", None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    store = FaissVectorStore.load("storage/vector_index.faiss", "storage/chunks.json")
    if not any("weight & growth tracking" in c["text"].lower() for c in store.chunks):
        parser.error("Expected the Pet Health Passport index")
    retriever = SemanticRetriever(EmbeddingGenerator(), store)
    options = {"rerank": True} if args.rerank else {}
    ranks, negatives = [], []
    for question, phrase in CASES:
        hits = retriever.retrieve(question, top_k=3, **options).results
        if phrase:
            rank = next((i for i, h in enumerate(hits, 1) if phrase in h["text"].lower()), 0)
            ranks.append(rank)
            print(rank or "miss", question)
        else:
            negatives.append(bool(hits))
            print("returned" if hits else "empty", question)
    print("Top 1", ranks.count(1), "Top 3", sum(map(bool, ranks)), "of", len(ranks),
          "Unsupported queries with hits", sum(negatives), "of", len(negatives))


if __name__ == "__main__":
    main()
