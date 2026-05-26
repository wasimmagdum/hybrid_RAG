"""Independent vector DB retrieval test."""
import sys, os
sys.path.insert(0, ".")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config.settings import get_settings

settings = get_settings()

# ── Load embedding model (same as main app) ────────────────────────────────
print("Loading embedding model:", settings.embedding_model)
embeddings = HuggingFaceEmbeddings(
    model_name=settings.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# ── Connect to ChromaDB ────────────────────────────────────────────────────
vector_store = Chroma(
    persist_directory=str(settings.chroma_db_path),
    embedding_function=embeddings,
    collection_name="resumes",
)

total = vector_store._collection.count()
print(f"Collection 'resumes' — total chunks: {total}\n")

# ── Helper ─────────────────────────────────────────────────────────────────
def search(label: str, query: str, k: int = 5, filter_meta: dict = None):
    print(f"\n{'='*65}")
    print(f"QUERY: {label}")
    print(f"  text: \"{query}\"" + (f"  filter: {filter_meta}" if filter_meta else ""))
    print(f"{'='*65}")

    kwargs = {"k": k}
    if filter_meta:
        kwargs["filter"] = filter_meta

    results = vector_store.similarity_search_with_relevance_scores(query, **kwargs)

    if not results:
        print("  (no results)")
        return

    for i, (doc, score) in enumerate(results, 1):
        m = doc.metadata
        print(f"\n  [{i}] score={score:.4f}  candidate={m.get('candidate_name','?')}"
              f"  section={m.get('section','?')}")
        print(f"       exp={m.get('total_years_experience','?')}y  seniority={m.get('seniority','?')}  company={m.get('company','') or '—'}")
        # Show first 300 chars of chunk text
        snippet = doc.page_content.replace("\n", " ")[:300]
        print(f"       text: {snippet}")

# ── 1. Semantic queries ────────────────────────────────────────────────────
search("ML / AI experience",
       "machine learning deep learning neural networks AI experience")

search("RAG and LLM experience",
       "retrieval augmented generation large language model LangChain vector database")

search("Frontend / web development",
       "React JavaScript frontend web development UI components")

search("Cloud and DevOps skills",
       "AWS Azure cloud deployment Docker Kubernetes CI/CD infrastructure")

search("Data engineering / pipelines",
       "data pipeline ETL Apache Spark data engineering transformation")

# ── 2. Metadata-filtered queries ───────────────────────────────────────────
search("OMKAR's skills chunks only",
       "skills technologies tools programming",
       filter_meta={"candidate_name": "OMKAR MADALE"})

search("Education sections only",
       "bachelor master degree university GPA academic qualification",
       filter_meta={"section": "education"})

search("Work experience sections only",
       "software engineer developer role responsibilities achievements",
       filter_meta={"section": "work_experience"})

# ── 3. Collection metadata overview ───────────────────────────────────────
print(f"\n{'='*65}")
print("COLLECTION BREAKDOWN")
print(f"{'='*65}")
raw = vector_store._collection.get(include=["metadatas"])
from collections import Counter
by_candidate = Counter(m.get("candidate_name", "?") for m in raw["metadatas"])
by_section   = Counter(m.get("section", "?")        for m in raw["metadatas"])

print("\nChunks per candidate:")
for name, cnt in sorted(by_candidate.items(), key=lambda x: -x[1]):
    print(f"  {cnt:3d}  {name}")

print("\nChunks per section type:")
for section, cnt in sorted(by_section.items(), key=lambda x: -x[1]):
    print(f"  {cnt:3d}  {section}")

print(f"\n{'='*65}")
print("VECTOR TESTS COMPLETE")
print(f"{'='*65}")
