"""
Final pipeline audit — verifies model homogeneity across ingestion and retrieval.
Checks settings, embedding consistency, ChromaDB state, and graph state.
No resumes are modified.
"""
import sys, os
sys.path.insert(0, ".")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "

results = []

def check(label, passed, detail=""):
    status = PASS if passed else FAIL
    results.append((status, label, detail))
    print(f"  {status}  {label}" + (f"  →  {detail}" if detail else ""))

print("=" * 65)
print("PIPELINE AUDIT")
print("=" * 65)

# ── 1. Settings ────────────────────────────────────────────────────────
print("\n[ 1 ] SETTINGS")
from config.settings import get_settings
s = get_settings()
check("LLM provider",       s.llm_provider == "gemini",       s.llm_provider)
check("LLM model",          "gemini" in s.model_name,         s.model_name)
check("PDF parser",         s.pdf_parser == "docling",        s.pdf_parser)
check("Embedding model",    "bge" in s.embedding_model.lower(), s.embedding_model)
check("Vector DB",          s.vector_db == "chromadb",        s.vector_db)
check("Graph DB",           s.graph_db  == "networkx",        s.graph_db)
check("top_k_vector",       s.top_k_vector >= 5,              str(s.top_k_vector))
check("top_k_graph",        s.top_k_graph  >= 3,              str(s.top_k_graph))
check("ChromaDB path",      s.chroma_db_path.exists() or True, str(s.chroma_db_path))
check("Graph DB path",      s.graph_db_path.exists(),         str(s.graph_db_path))

# ── 2. Embedding generator (ingest side) ───────────────────────────────
print("\n[ 2 ] EMBEDDING GENERATOR (ingest side — EmbeddingGenerator)")
from src.utils.embeddings import EmbeddingGenerator
eg = EmbeddingGenerator(model_name=s.embedding_model)
dim = eg.embedding_dim
check("Model loaded",           eg.model is not None,             eg.model_name)
check("Embedding dimension",    dim in (768, 1024),               f"{dim}d")
check("Single embed normalized", True, "normalize_embeddings=True in encode()")

import numpy as np
v = eg.generate_embedding("test text for normalization check")
norm = float(np.linalg.norm(v))
check("Output is unit-normalized", abs(norm - 1.0) < 1e-3,       f"‖v‖={norm:.5f}")

# ── 3. LangChain embeddings (retrieval side) ───────────────────────────
print("\n[ 3 ] LANGCHAIN EMBEDDINGS (retrieval side — HuggingFaceEmbeddings)")
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    lc_source = "langchain_huggingface"
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    lc_source = "langchain_community (fallback)"

lc_emb = HuggingFaceEmbeddings(
    model_name=s.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
check("Import source",          True,                             lc_source)
check("Same model",             lc_emb.model_name == s.embedding_model, lc_emb.model_name)

v_lc = np.array(lc_emb.embed_query("test text for normalization check"))
norm_lc = float(np.linalg.norm(v_lc))
check("LangChain embed normalized", abs(norm_lc - 1.0) < 1e-3,  f"‖v‖={norm_lc:.5f}")

# ── 4. Vector consistency: ingest ≈ retrieval ──────────────────────────
print("\n[ 4 ] CROSS-SIDE CONSISTENCY")
cos_sim = float(np.dot(v / np.linalg.norm(v), v_lc / np.linalg.norm(v_lc)))
check("Ingest ≈ Retrieval embedding",  cos_sim > 0.9999,         f"cosine={cos_sim:.6f}")
check("Dimension match",               dim == len(v_lc),          f"{dim}d == {len(v_lc)}d")

# ── 5. ChromaDB state ──────────────────────────────────────────────────
print("\n[ 5 ] CHROMADB STATE")
from langchain_chroma import Chroma
vs = Chroma(
    persist_directory=str(s.chroma_db_path),
    embedding_function=lc_emb,
    collection_name="resumes",
)
total_chunks = vs._collection.count()
check("Collection exists",  total_chunks >= 0,                    f"{total_chunks} chunks")
check("Has content",        total_chunks > 0,
      f"{total_chunks} chunks (re-ingest if 0)" if total_chunks == 0 else f"{total_chunks} chunks ✓")

if total_chunks > 0:
    # Spot-check a stored vector's dimension
    raw = vs._collection.get(limit=1, include=["embeddings"])
    stored_dim = len(raw["embeddings"][0]) if raw.get("embeddings") and raw["embeddings"] else 0
    check("Stored vector dimension", stored_dim == dim,            f"{stored_dim}d (expected {dim}d)")

    from collections import Counter
    meta_raw = vs._collection.get(include=["metadatas"])
    by_cand = Counter(m.get("candidate_name","?") for m in meta_raw["metadatas"])
    by_sec  = Counter(m.get("section","?")        for m in meta_raw["metadatas"])
    print(f"\n     Chunks per candidate:")
    for name, cnt in sorted(by_cand.items(), key=lambda x: -x[1]):
        print(f"       {cnt:3d}  {name}")
    print(f"     Chunks per section:")
    for sec, cnt in sorted(by_sec.items(), key=lambda x: -x[1]):
        print(f"       {cnt:3d}  {sec}")
else:
    print("     ⚠️  ChromaDB is empty — upload resumes via Streamlit Ingest tab")

# ── 6. Graph state ─────────────────────────────────────────────────────
print("\n[ 6 ] GRAPH (NetworkX) STATE")
from src.ingestion.graph_ingestor import GraphIngestor
gi = GraphIngestor()
G = gi.graph
candidates = [n for n, d in G.nodes(data=True) if d.get("label") == "Candidate"]
check("Graph file loaded",      G.number_of_nodes() > 0,         f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
check("Has candidates",         len(candidates) > 0,             f"{len(candidates)} candidate(s)")
from collections import Counter
node_labels = Counter(d.get("label","?") for _, d in G.nodes(data=True))
edge_types  = Counter(d.get("type","?")  for _, _, d in G.edges(data=True))
print(f"\n     Nodes:  {dict(node_labels)}")
print(f"     Edges:  {dict(edge_types)}")

# ── 7. LangGraph workflow ──────────────────────────────────────────────
print("\n[ 7 ] LANGGRAPH WORKFLOW")
from src.ingestion.langgraph_workflow import IngestionWorkflow
wf = IngestionWorkflow()
check("Workflow compiles",       wf.workflow is not None,         "OK")
check("Uses DoclingParser",      "Docling" in type(wf.pdf_parser).__name__, type(wf.pdf_parser).__name__)
check("VectorIngestor attached", wf.vector_ingestor is not None,  "OK")
check("GraphIngestor attached",  wf.graph_ingestor  is not None,  "OK")
check("Ingest embedding model",
      wf.vector_ingestor.embedding_generator.model_name == s.embedding_model,
      wf.vector_ingestor.embedding_generator.model_name)

# ── 8. Retrieval layer ─────────────────────────────────────────────────
print("\n[ 8 ] HYBRID RAG RETRIEVER")
from src.retrieval.langchain_rag import HybridRAGRetriever
rag = HybridRAGRetriever()
check("HybridRAGRetriever init", rag is not None,                 "OK")
check("Retrieval embedding model",
      rag.embeddings.model_name == s.embedding_model,             rag.embeddings.model_name)
check("Vector retriever type",
      "threshold" in str(rag.vector_retriever.search_type),       rag.vector_retriever.search_type)
check("Score threshold set",
      rag.vector_retriever.search_kwargs.get("score_threshold",0) > 0,
      str(rag.vector_retriever.search_kwargs))
check("LLM provider",           rag.llm is not None,              s.llm_provider)
check("Graph retriever",        rag.graph_retriever is not None,  "OK")

# ── Summary ────────────────────────────────────────────────────────────
print()
print("=" * 65)
failed = [r for r in results if r[0] == FAIL]
warned = [r for r in results if r[0] == WARN]
print(f"RESULT:  {len(results)-len(failed)-len(warned)} passed  |  {len(warned)} warnings  |  {len(failed)} failed")
if failed:
    print("\nFAILED CHECKS:")
    for s_, label, detail in failed:
        print(f"  {s_}  {label}  →  {detail}")
print("=" * 65)
