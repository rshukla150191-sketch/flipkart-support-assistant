"""Part 3 Task 10 -- retrieval evaluation at the document level."""
import json
import os

from retriever import build_default_index

HERE = os.path.dirname(__file__)


def main():
    index, docs, chunks = build_default_index()
    with open(os.path.join(HERE, "knowledge_base", "eval_queries.json")) as f:
        eval_queries = json.load(f)

    precisions, recalls = [], []
    print(f"Embedding backend: {index.backend}\n")

    for item in eval_queries:
        query = item["query"]
        relevant = set(item["relevant_doc_ids"])
        results = index.search(query, k=3)
        # map retrieved chunks back to parent docs and dedupe (Task 10 requirement)
        retrieved_docs = []
        for chunk, score in results:
            if chunk["doc_id"] not in retrieved_docs:
                retrieved_docs.append(chunk["doc_id"])

        hits = [d for d in retrieved_docs if d in relevant]
        precision = len(hits) / len(retrieved_docs) if retrieved_docs else 0.0
        recall = len(hits) / len(relevant) if relevant else 0.0
        precisions.append(precision)
        recalls.append(recall)

        print(f"Query: {query!r}")
        print(f"  Relevant docs (answer key): {sorted(relevant)}")
        print(f"  Retrieved docs (deduped, top-3 chunks): {retrieved_docs}")
        print(f"  Hits: {hits}")
        print(f"  Precision@3 = {len(hits)}/{len(retrieved_docs)} = {precision:.3f}")
        print(f"  Recall@3    = {len(hits)}/{len(relevant)} = {recall:.3f}\n")

    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    print("=" * 60)
    print(f"Average Precision@3 across {len(eval_queries)} queries: {avg_p:.3f}")
    print(f"Average Recall@3 across {len(eval_queries)} queries:    {avg_r:.3f}")


if __name__ == "__main__":
    main()
