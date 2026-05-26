"""
Step-by-step ingestion pipeline test.
Runs each LangGraph node individually, prints a full inspection after each stage,
then asks whether to continue to the next stage.

Usage:
    python test_ingestion_pipeline.py
    python test_ingestion_pipeline.py --resume "Omkar_Madale..."
    python test_ingestion_pipeline.py --auto          # no prompts, run all steps
"""
import sys, os, hashlib, argparse, json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, ".")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── CLI args ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--resume", default=None, help="Partial filename of the resume to test")
parser.add_argument("--auto",   action="store_true", help="Run all steps without pausing")
args = parser.parse_args()

RAW_DIR = Path("data/raw_resumes")
pdfs    = sorted(RAW_DIR.glob("*.pdf"))
if not pdfs:
    print("❌  No PDFs found in data/raw_resumes/")
    sys.exit(1)

if args.resume:
    matches = [p for p in pdfs if args.resume.lower() in p.name.lower()]
    pdf_path = matches[0] if matches else pdfs[0]
else:
    print("\nAvailable resumes:")
    for i, p in enumerate(pdfs):
        print(f"  [{i}] {p.name}")
    choice = input("\nEnter index (default 0): ").strip()
    pdf_path = pdfs[int(choice)] if choice.isdigit() else pdfs[0]

print(f"\n{'='*65}")
print(f"Testing pipeline on: {pdf_path.name}")
print(f"{'='*65}")

def pause(step_name):
    if not args.auto:
        ans = input(f"\n▶  Proceed to [{step_name}]? (y/n, default y): ").strip().lower()
        if ans == "n":
            print("Stopped by user.")
            sys.exit(0)

def section(title):
    print(f"\n{'─'*65}")
    print(f"  STEP: {title}")
    print(f"{'─'*65}")

def ok(msg):  print(f"  ✅  {msg}")
def info(msg): print(f"  ℹ️   {msg}")
def warn(msg): print(f"  ⚠️   {msg}")
def fail(msg): print(f"  ❌  {msg}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 0 — Settings snapshot
# ═══════════════════════════════════════════════════════════════════════════
section("0 — Settings")
from config.settings import get_settings
s = get_settings()
info(f"LLM:             {s.llm_provider} / {s.model_name}")
info(f"PDF parser:      {s.pdf_parser}")
info(f"Embedding model: {s.embedding_model}")
info(f"Vector DB:       {s.vector_db}  →  {s.chroma_db_path}")
info(f"Graph DB:        {s.graph_db}   →  {s.graph_db_path}")
ok("Settings loaded")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — PDF Parsing
# ═══════════════════════════════════════════════════════════════════════════
pause("1 — PDF Parsing")
section("1 — PDF Parsing")
from src.ingestion.langgraph_workflow import IngestionWorkflow

wf = IngestionWorkflow()
state = {
    "pdf_path": str(pdf_path),
    "candidate_id": "", "raw_text": "", "sections": {},
    "section_labels": {}, "extra_sections": {}, "candidate_name": "",
    "contact_info": {}, "extracted_entities": {}, "candidate": None,
    "chunks": [], "vector_ingested": False, "graph_ingested": False, "error": "",
}

state = wf._parse_pdf_node(state)

if state.get("error"):
    fail(f"Parse failed: {state['error']}")
    sys.exit(1)

ok(f"Candidate name:  {state['candidate_name']}")
ok(f"Candidate ID:    {state['candidate_id']}")
info(f"Raw text length: {len(state['raw_text'])} chars")
info(f"Sections found:  {list(state['sections'].keys())}")
info(f"Extra sections:  {list(state['extra_sections'].keys())}")
info(f"Section labels:  {state['section_labels']}")
info(f"Contact info:    {state['contact_info']}")

print("\n  --- RAW TEXT PREVIEW (first 600 chars) ---")
print("  " + state["raw_text"][:600].replace("\n", "\n  "))

# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — Entity Extraction (LLM call)
# ═══════════════════════════════════════════════════════════════════════════
pause("2 — Entity Extraction (LLM call)")
section("2 — Entity Extraction")
print("  Calling LLM for structured extraction (may take ~10s)…\n")

state = wf._extract_entities_node(state)

if state.get("error"):
    warn(f"Extraction warning: {state['error']}")

ent = state.get("extracted_entities", {})
ok(f"Name:            {ent.get('name')}")
ok(f"Title:           {ent.get('title')}")
ok(f"Email:           {ent.get('email')}")
ok(f"Location:        {ent.get('location')}")
ok(f"Stated exp:      {ent.get('stated_years_experience')}")

skills = ent.get("skills", [])
ok(f"Skills ({len(skills)}):       {[getattr(sk,'name',sk) for sk in skills[:10]]}{'...' if len(skills)>10 else ''}")

jobs = ent.get("work_experience", [])
ok(f"Work entries ({len(jobs)}):")
for j in jobs:
    company = getattr(j, 'company', j.get('company','?') if isinstance(j,dict) else '?')
    role    = getattr(j, 'role',    j.get('role','?')    if isinstance(j,dict) else '?')
    current = getattr(j, 'is_current', False)
    print(f"       • {role} @ {company}" + (" [CURRENT]" if current else ""))

edu = ent.get("education", [])
ok(f"Education ({len(edu)}):")
for e in edu:
    deg  = getattr(e, 'degree',      e.get('degree','?')      if isinstance(e,dict) else '?')
    inst = getattr(e, 'institution', e.get('institution','?') if isinstance(e,dict) else '?')
    print(f"       • {deg} @ {inst}")

certs = ent.get("certifications", [])
ok(f"Certifications ({len(certs)}): {[getattr(c,'name',c) for c in certs]}")

langs = ent.get("languages", [])
ok(f"Languages ({len(langs)}):    {[getattr(l,'name',l) for l in langs]}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — Build Candidate Object
# ═══════════════════════════════════════════════════════════════════════════
pause("3 — Build Candidate Object")
section("3 — Build Candidate Object")

state = wf._build_candidate_node(state)

if state.get("error"):
    fail(f"Build failed: {state['error']}")
    sys.exit(1)

c = state["candidate"]
ok(f"Name:                    {c.name}")
ok(f"Total exp (calculated):  {c.total_years_experience}y")
stated = f"{c.total_years_experience_stated}y" if c.total_years_experience_stated else "None"
ok(f"Total exp (stated):      {stated}")
ok(f"Current role:            {c.current_role}")
ok(f"Current company:         {c.current_company}")
ok(f"Skills count:            {len(c.skills)}")
ok(f"Certifications:          {len(c.certifications)}")
ok(f"Languages:               {len(c.languages)}")
ok(f"Projects:                {len(c.projects)}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 — Chunking
# ═══════════════════════════════════════════════════════════════════════════
pause("4 — Chunking")
section("4 — Chunking")

state = wf._create_chunks_node(state)

chunks = state.get("chunks", [])
if not chunks:
    fail("No chunks created!")
    sys.exit(1)

ok(f"Total chunks: {len(chunks)}")

from collections import Counter
by_section = Counter(ch.metadata.get("section", "?") for ch in chunks)
info("Chunks per section:")
for sec, cnt in sorted(by_section.items(), key=lambda x: -x[1]):
    print(f"       {cnt:3d}  {sec}")

print("\n  --- CHUNK PREVIEWS ---")
for i, ch in enumerate(chunks):
    sec   = ch.metadata.get("section", "?")
    label = ch.metadata.get("section_label", "")
    tags  = ch.metadata.get("tags", "")[:80]
    text  = ch.text[:200].replace("\n", " ")
    print(f"\n  Chunk [{i+1}/{len(chunks)}]  section={sec}  label='{label}'")
    print(f"    tags: {tags}")
    print(f"    text: {text}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 5 — Vector Ingestion only
# ═══════════════════════════════════════════════════════════════════════════
pause("5 — Vector Ingestion")
section("5 — Vector Ingestion (ChromaDB)")

try:
    n = wf.vector_ingestor.ingest_chunks(chunks)
    state["vector_ingested"] = True
    ok(f"Ingested {n} chunks into ChromaDB")
    total = wf.vector_ingestor.collection.count()
    ok(f"ChromaDB total chunks now: {total}")
except Exception as e:
    fail(f"Vector ingestion error: {e}")
    logger.exception(e)
    state["vector_ingested"] = False

# ═══════════════════════════════════════════════════════════════════════════
# STEP 6 — Graph Ingestion only
# ═══════════════════════════════════════════════════════════════════════════
pause("6 — Graph Ingestion")
section("6 — Graph Ingestion (NetworkX)")

try:
    wf.graph_ingestor.ingest_candidate(c)
    state["graph_ingested"] = True
    G = wf.graph_ingestor.graph
    ok(f"Graph now has {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    from collections import Counter
    node_labels = Counter(d.get("label","?") for _, d in G.nodes(data=True))
    edge_types  = Counter(d.get("type","?")  for _, _, d in G.edges(data=True))
    info(f"Node breakdown: {dict(node_labels)}")
    info(f"Edge breakdown: {dict(edge_types)}")

    # Show this candidate's neighbourhood
    cid = c.id
    neighbours = wf.graph_ingestor.get_candidate_neighbours(cid)
    info(f"\n  Neighbours for {c.name}:")
    for rel, items in neighbours.items():
        names = [it.get("name","?") for it in items[:5]]
        print(f"    {rel:20s} ({len(items)}): {names}")

except Exception as e:
    fail(f"Graph ingestion error: {e}")
    logger.exception(e)
    state["graph_ingested"] = False

# ═══════════════════════════════════════════════════════════════════════════
# STEP 7 — Retrieval smoke test
# ═══════════════════════════════════════════════════════════════════════════
pause("7 — Retrieval smoke test")
section("7 — Retrieval Smoke Test")

# Vector
print("  [Vector] semantic search: candidate name …")
from langchain_chroma import Chroma
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(
    model_name=s.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vs = Chroma(persist_directory=str(s.chroma_db_path), embedding_function=emb, collection_name="resumes")
docs = vs.similarity_search(c.name, k=3, filter={"candidate_name": c.name})
if docs:
    ok(f"Vector: found {len(docs)} chunks for '{c.name}'")
    for d in docs:
        print(f"    section={d.metadata.get('section')}  text={d.page_content[:100]}")
else:
    warn("Vector: no chunks found for this candidate (re-ingest may be needed)")

# Graph
print("\n  [Graph] skill lookup …")
from src.retrieval.graph_retriever import GraphRetriever
gr = GraphRetriever()
if c.skills:
    skill_name = getattr(c.skills[0], 'name', str(c.skills[0]))
    res = gr.find_candidates_with_skill(skill_name)
    names = [r.candidate_name for r in res]
    ok(f"Graph: candidates with '{skill_name}': {names}")
else:
    warn("No skills to test graph lookup")

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*65}")
print("PIPELINE SUMMARY")
print(f"{'='*65}")
ok(f"PDF parsed:       {state['candidate_name']}")
ok(f"Entities:         {len(ent.get('skills',[]))} skills, {len(ent.get('work_experience',[]))} jobs")
ok(f"Chunks created:   {len(chunks)}")
ok(f"Vector ingested:  {state['vector_ingested']}")
ok(f"Graph ingested:   {state['graph_ingested']}")
if state.get("error"):
    warn(f"Errors: {state['error']}")
print(f"{'='*65}")
