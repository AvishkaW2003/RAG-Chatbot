"""Run retrieval-only evaluation for the current index."""
import argparse
from src.evaluator import RAGEvaluator
from src.rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    args = parser.parse_args()
    evaluator = RAGEvaluator(RAGPipeline())
    summary = evaluator.evaluate(
        evaluator.load_dataset(args.dataset),
        run_generation=False,
        output_path="evaluation/results.json",
    )
    print(summary["retrieval_metrics"])


if __name__ == "__main__":
    main()
