"""
Retriever accuracy test — verifies that the vector retriever surfaces
the *right* chunks for realistic recruiter queries.

Each test case defines:
  query        : the natural-language question
  expected     : list of (candidate_name_substr, section) pairs that MUST
                 appear in the top-k results (any ordering)
  k            : how many results to fetch (default 5)
  filter_meta  : optional ChromaDB where= filter

Run:
    python test_retriever.py
"""
import os, sys
os.environ["ANONYMIZED_TELEMETRY"] = "False"
sys.path.insert(0, ".")

from langchain_chroma import Chroma
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from config.settings import get_settings

# ── Init ──────────────────────────────────────────────────────────────────
settings = get_settings()

print("Loading embedding model:", settings.embedding_model)
embeddings = HuggingFaceEmbeddings(
    model_name=settings.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vector_store = Chroma(
    persist_directory=str(settings.chroma_db_path),
    embedding_function=embeddings,
    collection_name="resumes",
)

retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.02},
)

total = vector_store._collection.count()
print(f"ChromaDB ready — {total} chunks across all candidates\n")

# ── Test cases ────────────────────────────────────────────────────────────
# expected = list of (candidate_substr, section) — all must appear in top-k
TEST_CASES = [
    {
        "id": "T1",
        "label": "RAG / LLM pipeline builder",
        "query": "candidates who have built RAG pipelines using LLMs and vector databases",
        "k": 5,
        "expected": [
            ("AJINKYA", "projects"),   # top scorer: GenAI knowledge assistant project
            ("SUMIT", "work_experience"),
        ],
    },
    {
        "id": "T2",
        "label": "Generative AI / LLM engineer",
        "query": "generative AI engineer with LLM and prompt engineering experience",
        "k": 5,
        "expected": [
            ("OMKAR", None),          # section=any
            ("AJINKYA", None),
        ],
    },
    {
        "id": "T3",
        "label": "API / Open Finance developer",
        "query": "API development Open Finance banking integrations REST",
        "k": 5,
        "expected": [
            ("Alfiya", "work_experience"),
        ],
    },
    {
        "id": "T4",
        "label": "Data science & ML pipeline",
        "query": "machine learning model training feature engineering ETL pipeline data science",
        "k": 5,
        "expected": [
            ("Atharva", None),
            ("SUMIT", None),
        ],
    },
    {
        "id": "T5",
        "label": "Cloud infrastructure (AWS / Azure)",
        "query": "cloud deployment AWS Lambda serverless infrastructure Docker",
        "k": 5,
        "expected": [
            ("OMKAR", None),
            ("Atharva", None),
        ],
    },
    {
        "id": "T6",
        "label": "NLP / text processing",
        "query": "NLP natural language processing spaCy BERT text classification",
        "k": 5,
        "expected": [
            ("SUMIT", None),
            ("OMKAR", None),
        ],
    },
    {
        "id": "T7",
        "label": "Spark / big data",
        "query": "Apache Spark streaming big data distributed computing HDFS",
        "k": 3,
        "expected": [
            ("Atharva", "projects"),
        ],
    },
    {
        "id": "T8",
        "label": "Skills section — Alfiya only (filtered)",
        "query": "JavaScript TypeScript Node.js API testing automation",
        "k": 5,
        "filter": {"candidate_name": "Alfiya Khan"},
        "expected": [
            ("Alfiya", "skills"),
        ],
    },
    {
        "id": "T9",
        "label": "Education — master degree only (filtered)",
        "query": "master degree data science computer science engineering",
        "k": 5,
        "filter": {"section": "education"},
        "expected": [
            ("Atharva", "education"),   # RMIT Master of Data Science
            ("SUMIT", "education"),     # MSc Pune
        ],
    },
    {
        "id": "T10",
        "label": "Current job — AI product manager",
        "query": "AI product manager payments fintech currently working",
        "k": 5,
        "filter": {"is_current": True},
        "expected": [
            ("Alfiya", "work_experience"),
        ],
    },
    {
        "id": "T11",
        "label": "Agentic AI / multi-agent systems",
        "query": "agentic AI autonomous agents tool orchestration multi-step workflow",
        "k": 5,
        "expected": [
            ("OMKAR", None),
            ("AJINKYA", None),
        ],
    },
    {
        "id": "T12",
        "label": "Senior candidates only (filtered)",
        "query": "senior software engineer developer leadership technical",
        "k": 5,
        "filter": {"seniority": "senior"},
        "expected": [
            ("Alfiya", None),
        ],
    },
]

# ── Runner ────────────────────────────────────────────────────────────────
PASS = "✅ PASS"
FAIL = "❌ FAIL"

results = {"pass": 0, "fail": 0, "cases": []}

def check_expected(docs_with_scores, expected):
    """Return list of (requirement, met: bool) pairs."""
    checks = []
    for (cand_substr, section) in expected:
        found = False
        for doc, score in docs_with_scores:
            m = doc.metadata
            name_ok    = cand_substr.lower() in m.get("candidate_name", "").lower()
            section_ok = (section is None) or (m.get("section", "") == section)
            if name_ok and section_ok:
                found = True
                break
        label = f"{cand_substr}" + (f" / {section}" if section else "")
        checks.append((label, found))
    return checks

print("=" * 70)
print("RETRIEVER ACCURACY TEST")
print("=" * 70)

for tc in TEST_CASES:
    query      = tc["query"]
    k          = tc.get("k", 5)
    filt       = tc.get("filter", None)
    expected   = tc.get("expected", [])
    label      = tc["label"]
    tid        = tc["id"]

    # Fetch
    kwargs = {"k": k}
    if filt:
        kwargs["filter"] = filt

    docs_with_scores = vector_store.similarity_search_with_relevance_scores(
        query, **kwargs
    )

    # Check expectations
    checks = check_expected(docs_with_scores, expected)
    all_pass = all(met for _, met in checks)

    status = PASS if all_pass else FAIL
    results["pass" if all_pass else "fail"] += 1
    results["cases"].append({"id": tid, "status": all_pass, "label": label})

    print(f"\n{tid}  [{status}]  {label}")
    print(f"     Query: \"{query[:80]}\"")
    if filt:
        print(f"     Filter: {filt}")

    # Expectation checks
    for req, met in checks:
        mark = "  ✓" if met else "  ✗ MISSING"
        print(f"     Expected {req}{mark}")

    # Retrieved chunks
    print(f"     Retrieved ({len(docs_with_scores)} chunks):")
    for rank, (doc, score) in enumerate(docs_with_scores, 1):
        m = doc.metadata
        snippet = doc.page_content.replace("\n", " ")[:120]
        print(
            f"       [{rank}] score={score:.4f}"
            f"  {m.get('candidate_name','?')}"
            f"  [{m.get('section','?')}]"
            f"  exp={m.get('total_years_experience','?')}y"
            f"  company={m.get('company','') or '—'}"
        )
        print(f"            {snippet}")

# ── Summary ───────────────────────────────────────────────────────────────
total_t = results["pass"] + results["fail"]
print("\n" + "=" * 70)
print(f"SUMMARY  —  {results['pass']}/{total_t} passed")
print("=" * 70)
for c in results["cases"]:
    mark = "✅" if c["status"] else "❌"
    print(f"  {mark}  {c['id']}  {c['label']}")

print()
if results["fail"] == 0:
    print("All retriever tests passed ✅")
else:
    print(f"{results['fail']} test(s) FAILED — review the chunks above.")
