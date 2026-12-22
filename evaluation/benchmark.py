"""Run with python -m evaluation.benchmark [--book] [--dense]. No remote generation."""

from time import perf_counter

start = perf_counter()
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import faiss  # noqa: F401
import numpy as np
from evaluation.corpus import manual, records
from src.rag_pipeline import RAGPipeline
from src.vector_store import FaissVectorStore
from src.chunker import chunk_documents
from src.document_loader import load_pdf_from_bytes
from src.preprocessing import preprocess_documents
from src.hybrid import BM25
from src.evaluator import ndcg_at_k


def elapsed(t):
    return round(1000 * (perf_counter() - t), 3)


def stats(values):
    return dict(n=len(values), p50=median(values), p95=round(float(np.percentile(values, 95)), 3))


def timed(fn, n=20):
    times = []
    for _ in range(n):
        t = perf_counter()
        fn()
        times.append(elapsed(t))
    return stats(times)


def run(book=False, dense=False):
    output = {"imports_ms": elapsed(start)}
    raw = manual()
    t = perf_counter()
    pages, _ = load_pdf_from_bytes(raw, "manual.pdf")
    output["extract_ms"] = elapsed(t)
    t = perf_counter()
    data = chunk_documents(preprocess_documents(pages), strategy="words", chunk_size=40, chunk_overlap=8)
    output["chunk_ms"] = elapsed(t)
    p = RAGPipeline(auto_load_storage=False)
    p.cloud_allowed = False
    with TemporaryDirectory() as tmp:
        store = FaissVectorStore(2, Path(tmp) / "a.faiss", Path(tmp) / "a.json")
        t = perf_counter()
        store.add_chunks(data, np.tile(np.array([[1, 0]], dtype="float32"), (len(data), 1)))
        store.save()
        output["snapshot_ms_no_embedding"] = elapsed(t)
        output["reload_ms"] = timed(
            lambda: FaissVectorStore.load(store.index_path, store.metadata_path), 5
        )
        for name, db in [("generated", store)] + (
            [("legacy", FaissVectorStore.load("storage/vector_index.faiss", "storage/chunks.json"))]
            if book
            else []
        ):
            rag = RAGPipeline(vector_store=db)
            rag.cloud_allowed = False
            for q, label in [
                ("how many lows in this documnt", "count"),
                ("list down the 48 lows", "list"),
                ("what is the third low", "third"),
            ]:
                t = perf_counter()
                a = rag.ask(q)
                first = elapsed(t)
                output[name + "_" + label] = dict(
                    first_ms=first,
                    ms=timed(lambda: rag.ask(q)),
                    status=a["status"],
                    unique=len(set(a["identifiers"])),
                    citations=len(a["cited_source_ids"]),
                    invalid=len(a["invalid_citations"]),
                    provider=a["diagnostics"]["provider_called"],
                )
    if dense:
        data = records(
            [
                "Weight & Growth Tracking\nMonitor your pet's weight and growth.",
                "ZX42 inspection procedure: inspect the valve.",
                "Vaccination reminders are sent every Monday.",
                "Appointment bookings at the veterinary clinic.",
                "The clinic has three branches.",
                "Diet and nutrition guide for dogs.",
            ]
        )
        t = perf_counter()
        vectors = p.embedder.embed_chunks(data)
        output["cold_model_and_embed_ms"] = elapsed(t)
        p.vector_store.add_chunks(data, vectors)
        cases = json.loads(Path("evaluation/quality.json").read_text(encoding="utf-8-sig"))
        sparse = BM25(data)
        output["sparse_ms"] = timed(lambda: sparse.search(cases[0]["query"], 3))
        qv = p.embedder.embed_query(cases[0]["query"])
        output["dense_search_ms"] = timed(lambda: p.vector_store.search(qv, 3))
        for hybrid in [False, True]:
            values = []
            for case in cases:
                q = case["query"]
                hits = p.retriever.retrieve(q, top_k=3, use_hybrid=hybrid).results
                ids = [h["page"] for h in hits]
                gold = case["page"]
                values.append(
                    dict(
                        type=case["type"],
                        rank=ids.index(gold) + 1 if gold in ids else 0,
                        hits=len(ids),
                        ndcg=ndcg_at_k(ids, {gold}, 3),
                    )
                )
            output["hybrid" if hybrid else "dense"] = values
        output["warm_hybrid_ms"] = timed(lambda: p.retriever.retrieve(cases[0]["query"], top_k=3))
    try:
        import psutil

        mem = psutil.Process().memory_info()
        output["memory_mib"] = round(getattr(mem, "peak_wset", mem.rss) / 2**20, 1)
    except ImportError:
        pass
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", action="store_true")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    run(args.book, args.dense)
