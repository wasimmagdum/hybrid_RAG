"""
End-to-end integration audit for the main Hybrid RAG application.

Checks every link in the chain from ingestion -> graph/vector -> retrieval -> app.
Runs without Streamlit; uses the same classes the app instantiates.

Layers tested:
  L1  Settings / env loading
  L2  Embeddings model (BGE-large-en-v1.5, 1024-dim)
  L3  ChromaDB vector store (chunk count, metadata schema)
  L4  GraphIngestor / stats (nodes, edges, domains)
  L5  VectorRetriever - similarity_search_with_relevance_scores (scores populated)
  L6  GraphRetriever - domain / skill / company / university queries
  L7  _retrieve_from_graph - extraction prompt includes generative_ai
  L8  query_vector()  - returns answer + retrieved_docs with scores
  L9  query_graph()   - returns answer + graph_context
  L10 query_hybrid()  - returns answer + both sources populated
  L11 IngestionWorkflow - ingest_pdf_bytes method present
  L12 App helpers - SECTION_ICONS complete, _render_sources keys present
"""
import os, sys, json, re, importlib
os.environ["ANONYMIZED_TELEMETRY"] = "False"
sys.path.insert(0, ".")
import logging
logging.disable(logging.CRITICAL)

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"
results = []

def check(lid: str, desc: str, ok: bool, detail: str = "", warn: bool = False):
    status = (WARN if warn else FAIL) if not ok else PASS
    results.append((lid, status, desc))
    print(f"  {status}  [{lid}] {desc}")
    if detail:
        for line in detail.strip().splitlines():
            print(f"           {line}")

print("=" * 68)
print("END-TO-END INTEGRATION AUDIT")
print("=" * 68)

# ── L1  Settings ───────────────────────────────────────────────────────
from config.settings import get_settings
settings = get_settings()
check("L1a", "Settings loaded from .env",          True)
check("L1b", f"LLM provider = {settings.llm_provider}",
      settings.llm_provider in ("gemini", "openai", "ollama"))
check("L1c", f"Embedding model = {settings.embedding_model}",
      "bge-large-en" in settings.embedding_model.lower(),
      f"got: {settings.embedding_model}")
check("L1d", "top_k_vector set",                   settings.top_k_vector > 0,
      f"top_k_vector={settings.top_k_vector}")
check("L1e", "ChromaDB path configured",
      settings.chroma_db_path.exists(),
      f"path={settings.chroma_db_path}")
check("L1f", "Graph DB path configured",
      settings.graph_db_path.exists(),
      f"path={settings.graph_db_path}")

# ── L2  Embeddings ─────────────────────────────────────────────────────
try:
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    emb = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    test_vec = emb.embed_query("test")
    check("L2a", f"BGE embeddings dim = {len(test_vec)}",
          len(test_vec) == 1024, f"got dim={len(test_vec)}")
    check("L2b", "normalize_embeddings=True in encode_kwargs",
          emb.encode_kwargs.get("normalize_embeddings") is True)
except Exception as e:
    check("L2a", "BGE embeddings load", False, str(e))
    check("L2b", "normalize_embeddings", False)

# ── L3  ChromaDB ───────────────────────────────────────────────────────
try:
    from langchain_chroma import Chroma
    vstore = Chroma(
        persist_directory=str(settings.chroma_db_path),
        embedding_function=emb,
        collection_name="resumes",
    )
    total_chunks = vstore._collection.count()
    check("L3a", f"ChromaDB chunks = {total_chunks}",
          total_chunks >= 40,
          f"expected >=40, got {total_chunks}")

    # Spot-check metadata schema on first doc
    sample = vstore._collection.get(limit=1, include=["metadatas"])
    meta = sample["metadatas"][0] if sample["metadatas"] else {}
    required_keys = {"candidate_id", "candidate_name", "ingestion_date",
                     "section", "seniority", "total_years_experience"}
    missing_keys = required_keys - set(meta.keys())
    check("L3b", "Metadata schema - required keys present",
          not missing_keys,
          f"missing: {missing_keys}  present: {set(meta.keys())}")
    check("L3c", "candidate_name populated",
          bool(meta.get("candidate_name")),
          f"candidate_name={meta.get('candidate_name')!r}")
    check("L3d", "section field present",
          "section" in meta,
          f"section={meta.get('section')!r}")
except Exception as e:
    check("L3a", "ChromaDB load", False, str(e))

# ── L4  GraphIngestor stats ────────────────────────────────────────────
try:
    from src.ingestion.graph_ingestor import GraphIngestor, _normalise
    gi = GraphIngestor()
    stats = gi.get_stats()
    nodes = stats["nodes"]
    edges = stats["edges"]
    check("L4a", f"Candidate nodes = {nodes.get('Candidate', 0)}",
          nodes.get("Candidate", 0) == 5,
          f"got: {nodes.get('Candidate', 0)}")
    check("L4b", f"Skill nodes = {nodes.get('Skill', 0)}",
          nodes.get("Skill", 0) >= 50,
          f"got: {nodes.get('Skill', 0)}")
    check("L4c", f"Domain nodes = {nodes.get('Domain', 0)}",
          nodes.get("Domain", 0) >= 5,
          f"got: {nodes.get('Domain', 0)}")
    check("L4d", "WORKS_IN_DOMAIN edges exist",
          edges.get("WORKS_IN_DOMAIN", 0) >= 5,
          f"got: {edges.get('WORKS_IN_DOMAIN', 0)}")
    check("L4e", "HAS_SKILL edges exist",
          edges.get("HAS_SKILL", 0) >= 50,
          f"got: {edges.get('HAS_SKILL', 0)}")
    # Verify generative_ai domain node exists
    genai_node = f"domain::generative_ai"
    check("L4f", "domain::generative_ai node in graph",
          genai_node in gi.graph,
          f"all domain nodes: {[n for n in gi.graph.nodes if n.startswith('domain::')]}")
    # Normaliser fixes
    check("L4g", "_normalise('C++') = 'cpp'",          _normalise("C++")    == "cpp")
    check("L4h", "_normalise('C#') = 'csharp'",        _normalise("C#")     == "csharp")
    check("L4i", "_normalise('.NET') = 'dotnet'",       _normalise(".NET")   == "dotnet")
    check("L4j", "_normalise('LangChain') = 'langchain'", _normalise("LangChain") == "langchain")
except Exception as e:
    check("L4a", "GraphIngestor load", False, str(e))

# ── L5  VectorRetriever — scores populated ─────────────────────────────
try:
    docs_scores = vstore.similarity_search_with_relevance_scores(
        "Python machine learning engineer", k=3, score_threshold=0.02
    )
    check("L5a", f"similarity_search_with_relevance_scores returns {len(docs_scores)} docs",
          len(docs_scores) >= 1)
    if docs_scores:
        d, score = docs_scores[0]
        check("L5b", f"Score is a float (score={score:.4f})",
              isinstance(score, float),
              f"type={type(score)}")
        check("L5c", "Score is NOT None",
              score is not None)
        check("L5d", "Score threshold=0.02 filters negative-cosine docs",
              score >= 0.02,
              f"score={score:.4f}")
except Exception as e:
    check("L5a", "VectorRetriever scores", False, str(e))

# ── L6  GraphRetriever ─────────────────────────────────────────────────
try:
    from src.retrieval.graph_retriever import GraphRetriever
    gr = GraphRetriever()

    # Domain queries
    t_genai = gr.find_candidates_in_domain("generative_ai")
    check("L6a", f"Domain generative_ai -> {len(t_genai)} candidates (>=3)",
          len(t_genai) >= 3,
          f"{[r.candidate_name for r in t_genai]}")

    t_ml = gr.find_candidates_in_domain("machine_learning")
    check("L6b", f"Domain machine_learning -> {len(t_ml)} candidates (>=3)",
          len(t_ml) >= 3,
          f"{[r.candidate_name for r in t_ml]}")

    # Skill queries
    t_py = gr.find_candidates_with_skill("Python")
    check("L6c", f"Skill Python -> {len(t_py)} candidates (= 5)",
          len(t_py) == 5,
          f"{[r.candidate_name for r in t_py]}")

    t_lc = gr.find_candidates_with_skill("LangChain")
    check("L6d", f"Skill LangChain -> {len(t_lc)} candidates (>=1)",
          len(t_lc) >= 1,
          f"{[r.candidate_name for r in t_lc]}")

    # Ranked
    t_ranked = gr.find_candidates_ranked(
        skills=["Python"], domains=["generative_ai"], top_k=5
    )
    check("L6e", f"Ranked(Python + GenAI) -> {len(t_ranked)} results (>=1)",
          len(t_ranked) >= 1,
          f"{[f'{r.candidate_name} {r.score:.2f}' for r in t_ranked]}")

    # Scores not None
    if t_ranked:
        check("L6f", "Ranked scores are floats",
              all(isinstance(r.score, float) for r in t_ranked))
except Exception as e:
    check("L6a", "GraphRetriever", False, str(e))

# ── L7  extraction_template has generative_ai ──────────────────────────
try:
    import inspect
    from src.retrieval import langchain_rag as rag_module
    source = inspect.getsource(rag_module.HybridRAGRetriever._retrieve_from_graph)
    check("L7a", "extraction_template contains 'generative_ai'",
          "generative_ai" in source,
          "The extraction_template domain list must include generative_ai")
    check("L7b", "'blockchain' removed from extraction_template",
          "blockchain" not in source,
          "blockchain domain no longer in DOMAIN_SKILL_MAP - remove from prompt")
    check("L7c", "extraction_template contains 'machine_learning'",
          "machine_learning" in source)
    check("L7d", "extraction_template contains 'data_science'",
          "data_science" in source)
except Exception as e:
    check("L7a", "extraction_template inspect", False, str(e))

# ── L8  query_vector() ─────────────────────────────────────────────────
try:
    from src.retrieval.langchain_rag import HybridRAGRetriever
    retriever = HybridRAGRetriever()

    res_v = retriever.query_vector("Who has Python and machine learning experience?")
    check("L8a", "query_vector returns 'answer'",        bool(res_v.get("answer")))
    check("L8b", "query_vector source = 'vector'",       res_v.get("source") == "vector")
    check("L8c", "query_vector retrieved_docs present",  isinstance(res_v.get("retrieved_docs"), list))
    check("L8d", "retrieved_docs non-empty",             len(res_v.get("retrieved_docs", [])) >= 1,
          f"got {len(res_v.get('retrieved_docs', []))} docs")
    docs_v = res_v.get("retrieved_docs", [])
    if docs_v:
        d = docs_v[0]
        check("L8e", f"retrieved_docs[0] has 'score' (={d.get('score')})",
              d.get("score") is not None,
              f"keys: {list(d.keys())}")
        check("L8f", "retrieved_docs[0] has 'candidate'",
              bool(d.get("candidate")))
        check("L8g", "retrieved_docs[0] has 'section'",
              bool(d.get("section")))
        check("L8h", "retrieved_docs[0] has 'snippet'",
              bool(d.get("snippet")))
    check("L8i", "query_vector graph_context = None",
          res_v.get("graph_context") is None)
except Exception as e:
    check("L8a", "query_vector", False, str(e))

# ── L9  query_graph() ──────────────────────────────────────────────────
try:
    res_g = retriever.query_graph("Who has generative AI and LLM experience?")
    check("L9a", "query_graph returns 'answer'",       bool(res_g.get("answer")))
    check("L9b", "query_graph source = 'graph'",        res_g.get("source") == "graph")
    check("L9c", "query_graph graph_context present",   bool(res_g.get("graph_context")))
    check("L9d", "query_graph retrieved_docs = []",
          res_g.get("retrieved_docs") == [],
          f"got: {res_g.get('retrieved_docs')}")
    gc = res_g.get("graph_context", "")
    check("L9e", "graph_context not 'No graph matches found'",
          "No graph matches found" not in gc,
          f"graph_context snippet: {gc[:200]}")
except Exception as e:
    check("L9a", "query_graph", False, str(e))

# ── L10 query_hybrid() ─────────────────────────────────────────────────
try:
    res_h = retriever.query_hybrid("Senior Python engineers with RAG and cloud skills")
    check("L10a", "query_hybrid returns 'answer'",         bool(res_h.get("answer")))
    check("L10b", "query_hybrid source = 'hybrid'",        res_h.get("source") == "hybrid")
    check("L10c", "query_hybrid retrieved_docs non-empty",
          len(res_h.get("retrieved_docs", [])) >= 1,
          f"got {len(res_h.get('retrieved_docs', []))} docs")
    docs_h = res_h.get("retrieved_docs", [])
    if docs_h:
        check("L10d", "hybrid retrieved_docs[0] has score",
              docs_h[0].get("score") is not None)
    check("L10e", "query_hybrid graph_context present",
          bool(res_h.get("graph_context")))
except Exception as e:
    check("L10a", "query_hybrid", False, str(e))

# ── L11 IngestionWorkflow ──────────────────────────────────────────────
try:
    from src.ingestion.langgraph_workflow import IngestionWorkflow
    wf = IngestionWorkflow()
    check("L11a", "IngestionWorkflow instantiates",       True)
    check("L11b", "ingest_pdf_bytes method present",
          hasattr(wf, "ingest_pdf_bytes") and callable(wf.ingest_pdf_bytes))
    check("L11c", "ingest_resume method present",
          hasattr(wf, "ingest_resume") and callable(wf.ingest_resume))
    check("L11d", "workflow uses VectorIngestor",
          hasattr(wf, "vector_ingestor"))
    check("L11e", "workflow uses GraphIngestor",
          hasattr(wf, "graph_ingestor"))
except Exception as e:
    check("L11a", "IngestionWorkflow", False, str(e))

# ── L12 App helpers ────────────────────────────────────────────────────
try:
    import ast
    app_src = open("app/streamlit_app.py", encoding="utf-8").read()

    # SECTION_ICONS — check all 9 expected keys
    expected_icons = {
        "overview", "work_experience", "education", "skills",
        "projects", "certifications", "summary", "awards", "other",
    }
    for key in expected_icons:
        check(f"L12-{key[:4]}", f"SECTION_ICONS has '{key}'",
              f'"{key}"' in app_src or f"'{key}'" in app_src)

    # _render_sources uses 'score', 'snippet', 'section', 'candidate'
    check("L12-score",    "_render_sources uses 'score'",    "'score'" in app_src or '"score"' in app_src)
    check("L12-snippet",  "_render_sources uses 'snippet'",  "'snippet'" in app_src or '"snippet"' in app_src)
    check("L12-section",  "_render_sources uses 'section'",  "'section'" in app_src or '"section"' in app_src)
    check("L12-graph_ctx","app handles 'graph_context' key",
          "graph_context" in app_src or "graph_ctx" in app_src)
    check("L12-mode",     "app calls query_vector/graph/hybrid",
          'retriever.query_vector' in app_src and
          'retriever.query_graph'  in app_src and
          'retriever.query_hybrid' in app_src)
except Exception as e:
    check("L12a", "App helpers inspect", False, str(e))

# ── Summary ────────────────────────────────────────────────────────────
print()
print("=" * 68)
passed  = sum(1 for _, s, _ in results if s == PASS)
warned  = sum(1 for _, s, _ in results if s == WARN)
failed  = sum(1 for _, s, _ in results if s == FAIL)
total   = len(results)
print(f"RESULT:  {passed}/{total} PASS  |  {warned} WARN  |  {failed} FAIL")
if failed or warned:
    print()
    print("Issues:")
    for lid, status, desc in results:
        if status != PASS:
            print(f"  {status}  [{lid}] {desc}")
print("=" * 68)
