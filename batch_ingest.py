"""Batch-ingest all PDFs from data/raw_resumes/ into ChromaDB + graph."""
import os, sys, time
os.environ["ANONYMIZED_TELEMETRY"] = "False"
sys.path.insert(0, ".")

from pathlib import Path
from src.ingestion.langgraph_workflow import IngestionWorkflow

PDF_DIR = Path("data/raw_resumes")
pdfs = sorted(PDF_DIR.glob("*.pdf"))
if not pdfs:
    print("No PDF files found in", PDF_DIR)
    sys.exit(1)

print(f"Found {len(pdfs)} PDFs to ingest:\n")
for p in pdfs:
    print(f"  {p.name}")
print()

workflow = IngestionWorkflow()
results = {"ok": [], "fail": []}

for pdf in pdfs:
    print(f"\n{'─'*60}")
    print(f"Ingesting: {pdf.name}")
    print(f"{'─'*60}")
    t0 = time.time()
    try:
        candidate = workflow.ingest_resume(pdf)
        elapsed = time.time() - t0
        print(f"  ✅  {candidate.name}  ({elapsed:.1f}s)")
        print(f"      exp={candidate.total_years_experience}y  "
              f"skills={len(candidate.skills)}  "
              f"jobs={len(candidate.work_experience)}  "
              f"chunks=ingest queued")
        results["ok"].append(candidate.name)
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  ❌  {pdf.name}  ({elapsed:.1f}s)  ERROR: {e}")
        results["fail"].append(pdf.name)

print(f"\n{'='*60}")
print("BATCH INGEST SUMMARY")
print(f"{'='*60}")
print(f"  Succeeded: {len(results['ok'])}")
for n in results["ok"]:
    print(f"    ✅ {n}")
if results["fail"]:
    print(f"  Failed: {len(results['fail'])}")
    for n in results["fail"]:
        print(f"    ❌ {n}")

# Final ChromaDB count
print()
try:
    from langchain_chroma import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from config.settings import get_settings
    from collections import Counter
    s = get_settings()
    emb = HuggingFaceEmbeddings(
        model_name=s.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = Chroma(
        persist_directory=str(s.chroma_db_path),
        embedding_function=emb,
        collection_name="resumes",
    )
    raw = vs._collection.get(include=["metadatas"])
    by_cand = Counter(m.get("candidate_name", "?") for m in raw["metadatas"])
    print(f"ChromaDB total chunks: {len(raw['metadatas'])}")
    for name, cnt in sorted(by_cand.items(), key=lambda x: -x[1]):
        print(f"  {cnt:3d}  {name}")
except Exception as e:
    print(f"ChromaDB verification error: {e}")
