"""
End-to-End Example Script
=========================
Demonstrates the full pipeline without the HTTP API layer:

  1. Ingest a text document   (annual_report.txt)
  2. Ingest a CSV table       (sales_data.csv)
  3. Query: "What was the total cloud revenue in FY 2023?"
  4. Query: "Summarize the executive overview of the report"
  5. Query: "Show revenue by region for Q4 2023"

Run:
    python example_usage.py

The script imports from the multimodal_rag package directly so no server
needs to be running.  Start the server separately with:
    python -m multimodal_rag.main
"""

import sys
import textwrap
from pathlib import Path

# Make sure the project root is on the path when running standalone
sys.path.insert(0, str(Path(__file__).parent))

from multimodal_rag.ingestion import ingest_file
from multimodal_rag.chunking import chunk_document
from multimodal_rag.embeddings import embed_texts, embed_query
from multimodal_rag.vector_store import VectorStore
from multimodal_rag.retrieval import retrieve, build_context
from multimodal_rag.logger import logger

SAMPLES_DIR = Path(__file__).parent / "samples"

# ── Use a fresh in-memory index for the demo ────────────────────────────────
import tempfile, os
_TMP_INDEX = tempfile.mkdtemp(prefix="rag_demo_")
store = VectorStore(index_dir=_TMP_INDEX)


def ingest_and_index(filepath: str):
    """Full pipeline: load → classify → chunk → embed → index."""
    doc = ingest_file(filepath)
    chunks = chunk_document(doc)
    print(f"\n  ✔ Ingested '{Path(filepath).name}'")
    print(f"    type={doc.classified_type}  size={doc.classified_size}"
          f"  tokens={doc.token_count}  chunks={len(chunks)}")

    # Show chunk breakdown
    from collections import Counter
    ctype_counts = Counter(c.chunk_type for c in chunks)
    for ctype, cnt in ctype_counts.most_common():
        print(f"    └─ chunk_type={ctype}: {cnt}")

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts, task="document")
    store.add_chunks(chunks, embeddings)
    return doc


def run_query(query: str, k: int = 4):
    """Retrieve and display results for a query."""
    print(f"\n{'─'*70}")
    print(f"  QUERY: {query!r}")
    print(f"{'─'*70}")

    results = retrieve(query, k=k, store=store)

    if not results:
        print("  No results found.")
        return

    for i, r in enumerate(results, 1):
        score = r.get("rerank_score", r.get("score", 0.0))
        print(f"\n  [{i}] score={score:.4f}  type={r['type']}/{r['chunk_type']}"
              f"  source={Path(r['source']).name}"
              + (f"  section={r['section']}" if r.get("section") else ""))
        snippet = r["text"][:300].replace("\n", " ")
        print(textwrap.fill(f"      {snippet}…", width=78, subsequent_indent="      "))

    context = build_context(results)
    print(f"\n  ── LLM-READY CONTEXT ({len(context.split())} tokens) ──")
    # Show truncated context
    preview = context[:600].replace("\n", "\n  ")
    print(f"  {preview}\n  …")


def main():
    print("\n" + "═"*70)
    print("  Multi-Modal RAG — End-to-End Demo")
    print("═"*70)

    # ── Ingestion ─────────────────────────────────────────────────────────────
    print("\n[1/2] INGESTING DOCUMENTS")
    ingest_and_index(str(SAMPLES_DIR / "annual_report.txt"))
    ingest_and_index(str(SAMPLES_DIR / "sales_data.csv"))

    print(f"\n  Total vectors indexed: {store.total_vectors}")

    # ── Queries ───────────────────────────────────────────────────────────────
    print("\n[2/2] RUNNING QUERIES")

    run_query("What was the total cloud services revenue in FY 2023?")
    run_query("Summarize the executive overview of the annual report")
    run_query("Show revenue by region for Q4 2023")
    run_query("What are the key risk factors mentioned in the report?")
    run_query("What is the gross margin percentage for DataCore AI?")

    print("\n" + "═"*70)
    print("  Demo complete. Start the API server with:")
    print("    python -m multimodal_rag.main")
    print("  Then visit:  http://localhost:8000/docs")
    print("═"*70 + "\n")

    # Cleanup temp index
    import shutil
    shutil.rmtree(_TMP_INDEX, ignore_errors=True)


if __name__ == "__main__":
    main()
