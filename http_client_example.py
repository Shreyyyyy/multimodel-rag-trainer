"""
HTTP Client Example
===================
Shows how to interact with the running FastAPI server.
Requires:  pip install httpx
Start the server first:  python -m multimodal_rag.main
"""

import httpx
import json
from pathlib import Path

BASE_URL = "http://localhost:8000"
SAMPLES  = Path(__file__).parent / "samples"


def pretty(data: dict):
    print(json.dumps(data, indent=2, default=str))


def main():
    client = httpx.Client(base_url=BASE_URL, timeout=120.0)

    # ── Health check ─────────────────────────────────────────────────────────
    print("\n── GET /health ──────────────────────────────────────────")
    pretty(client.get("/health").json())

    # ── Ingest text document ──────────────────────────────────────────────────
    print("\n── POST /ingest  (annual_report.txt) ────────────────────")
    with open(SAMPLES / "annual_report.txt", "rb") as f:
        resp = client.post("/ingest", files={"file": ("annual_report.txt", f, "text/plain")})
    pretty(resp.json())

    # ── Ingest CSV ────────────────────────────────────────────────────────────
    print("\n── POST /ingest  (sales_data.csv) ───────────────────────")
    with open(SAMPLES / "sales_data.csv", "rb") as f:
        resp = client.post("/ingest", files={"file": ("sales_data.csv", f, "text/csv")})
    pretty(resp.json())

    # ── List documents ────────────────────────────────────────────────────────
    print("\n── GET /documents ───────────────────────────────────────")
    pretty(client.get("/documents").json())

    # ── Queries ───────────────────────────────────────────────────────────────
    queries = [
        "What was total cloud services revenue in FY 2023?",
        "Summarize the executive overview",
        "Show revenue figures by region for Q4 2023",
        "What is the gross margin for DataCore AI?",
        "What are the key risk factors?",
    ]

    for q in queries:
        print(f"\n── POST /query  [{q[:50]}…] ───────────────────────────")
        payload = {"query": q, "k": 3, "use_hybrid": True, "use_rerank": True}
        resp = client.post("/query", json=payload)
        data = resp.json()
        print(f"  Results: {data.get('num_results')}  Filter: {data.get('metadata_filter')}")
        print(f"  Time: {data.get('retrieval_time_s')}s")
        for i, chunk in enumerate(data.get("chunks", []), 1):
            print(f"  [{i}] {chunk['type']}/{chunk['chunk_type']}  score={chunk.get('rerank_score', chunk['score']):.4f}")
            print(f"      {chunk['text'][:120].replace(chr(10),' ')}…")

    client.close()
    print("\n Done.")


if __name__ == "__main__":
    main()
