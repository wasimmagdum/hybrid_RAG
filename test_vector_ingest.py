"""
Detailed vector-DB ingestion test — inspects every sub-step.

Steps:
  1. PDF Parsing   → full raw text + all sections + section labels
  2. LLM Extraction→ all entities
  3. Candidate build
  4. Chunking      → every chunk, every metadata key
  5. Embedding     → dimension check, normalization check
  6. ChromaDB write→ delete-before-add, upsert count
  7. Verification  → read back from ChromaDB, confirm metadata & text

Usage:
    python test_vector_ingest.py                     # pick resume interactively
    python test_vector_ingest.py --resume "Alfiya"   # partial name match
    python test_vector_ingest.py --auto              # no pause prompts
"""

import sys, os, argparse, json, pprint
sys.path.insert(0, ".")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from pathlib import Path

# ── CLI ─────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--resume", default=None)
ap.add_argument("--auto",   action="store_true")
args = ap.parse_args()

RAW_DIR = Path("data/raw_resumes")
pdfs    = sorted(RAW_DIR.glob("*.pdf"))
if not pdfs:
    print("❌  No PDFs found in data/raw_resumes/"); sys.exit(1)

if args.resume:
    matches = [p for p in pdfs if args.resume.lower() in p.name.lower()]
    pdf_path = matches[0] if matches else pdfs[0]
else:
    print("\nAvailable resumes:")
    for i, p in enumerate(pdfs):
        print(f"  [{i}] {p.name}")
    choice = input("\nEnter index (default 0): ").strip()
    pdf_path = pdfs[int(choice)] if choice.isdigit() else pdfs[0]

print(f"\n{'='*70}")
print(f"  VECTOR INGESTION DEEP DIVE: {pdf_path.name}")
print(f"{'='*70}")

# ── Helpers ──────────────────────────────────────────────────────────────────
SEP  = "─" * 70
SEP2 = "═" * 70

def pause(label):
    if not args.auto:
        a = input(f"\n  ▶  Continue to [{label}]? (y/n): ").strip().lower()
        if a == "n": print("Stopped."); sys.exit(0)

def hdr(title): print(f"\n{SEP}\n  {title}\n{SEP}")
def ok(m):   print(f"  ✅  {m}")
def info(m): print(f"  ℹ️   {m}")
def warn(m): print(f"  ⚠️   {m}")
def fail(m): print(f"  ❌  {m}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 0 — Settings
# ════════════════════════════════════════════════════════════════════════════
hdr("STEP 0 — Settings")
from config.settings import get_settings
S = get_settings()
info(f"PDF parser:      {S.pdf_parser}")
info(f"Embedding model: {S.embedding_model}")
info(f"ChromaDB path:   {S.chroma_db_path}")
info(f"LLM:             {S.llm_provider} / {S.model_name}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1 — PDF Parsing (full output)
# ════════════════════════════════════════════════════════════════════════════
pause("STEP 1 — PDF Parsing")
hdr("STEP 1 — PDF Parsing")

from src.ingestion.langgraph_workflow import IngestionWorkflow
import hashlib

wf = IngestionWorkflow()

state = {
    "pdf_path": str(pdf_path), "candidate_id": "", "raw_text": "",
    "sections": {}, "section_labels": {}, "extra_sections": {},
    "candidate_name": "", "contact_info": {}, "extracted_entities": {},
    "candidate": None, "chunks": [], "vector_ingested": False,
    "graph_ingested": False, "error": "",
}
state = wf._parse_pdf_node(state)

if state.get("error"): fail(f"Parse error: {state['error']}"); sys.exit(1)

ok(f"Candidate name : {state['candidate_name']}")
ok(f"Candidate ID   : {state['candidate_id']}")
ok(f"Contact info   : {state['contact_info']}")
ok(f"Parser used    : {state.get('sections',{})}")  # metadata comes via sections

print(f"\n  Sections detected ({len(state['sections'])}):")
for k, v in state['sections'].items():
    preview = v[:80].replace("\n"," ") if v else "(empty)"
    print(f"    [{k:20s}] → \"{preview}\"")

print(f"\n  Section labels (docling headings mapped to canonical types):")
for k, v in state['section_labels'].items():
    print(f"    [{k:20s}] → \"{v}\"")

print(f"\n  Extra sections (passthrough, not mapped to a model):")
for k, v in state['extra_sections'].items():
    preview = v[:120].replace("\n"," ") if v else "(empty)"
    print(f"    [{k:20s}] → \"{preview}\"")

print(f"\n  {'─'*66}")
print(f"  FULL RAW TEXT ({len(state['raw_text'])} chars)")
print(f"  {'─'*66}")
# Print in blocks of 120 chars per line
for i in range(0, len(state['raw_text']), 120):
    print("  " + state['raw_text'][i:i+120].replace("\n", "↵"))

# ════════════════════════════════════════════════════════════════════════════
# STEP 2 — Entity Extraction
# ════════════════════════════════════════════════════════════════════════════
pause("STEP 2 — LLM Entity Extraction")
hdr("STEP 2 — LLM Entity Extraction")
print("  Calling Gemini (may take 10-15s)…\n")

state = wf._extract_entities_node(state)
ent   = state.get("extracted_entities", {})

ok(f"Name:     {ent.get('name')}")
ok(f"Title:    {ent.get('title')}")
ok(f"Email:    {ent.get('email')}")
ok(f"Phone:    {ent.get('phone')}")
ok(f"Location: {ent.get('location')}")
ok(f"LinkedIn: {ent.get('linkedin')}")
ok(f"Stated exp: {ent.get('stated_years_experience')}")

print(f"\n  Skills ({len(ent.get('skills',[]))}):")
for s in ent.get("skills", []):
    name = getattr(s,'name',s)
    cat  = getattr(s,'category',None)
    cat  = cat.value if cat else "?"
    prof = getattr(s,'proficiency',None)
    prof = prof.value if prof else "-"
    yrs  = getattr(s,'years_experience',None) or "-"
    print(f"    {name:35s} cat={cat:12s} proficiency={prof:14s} years={yrs}")

print(f"\n  Work Experience ({len(ent.get('work_experience',[]))}):")
for j in ent.get("work_experience", []):
    company  = getattr(j,'company','?')
    role     = getattr(j,'role','?')
    start    = getattr(j,'start_date','?')
    end      = getattr(j,'end_date','Present')
    duration = getattr(j,'duration_months',None) or '?'
    current  = getattr(j,'is_current',False)
    intern_  = getattr(j,'is_internship',False)
    seniority= getattr(j,'seniority',None)
    seniority= seniority.value if seniority else '-'
    techs    = getattr(j,'technologies',[]) or []
    print(f"    • {role} @ {company}")
    print(f"      {start} → {end}  ({duration}m)  current={current}  intern={intern_}  seniority={seniority}")
    if techs: print(f"      technologies: {', '.join(techs[:8])}")

print(f"\n  Education ({len(ent.get('education',[]))}):")
for e in ent.get("education", []):
    degree  = getattr(e,'degree','?')
    field   = getattr(e,'field','')
    uni     = getattr(e,'university','?') or getattr(e,'institution','?')
    yr      = getattr(e,'graduation_year',None) or '?'
    print(f"    • {degree} in {field} @ {uni} ({yr})")

print(f"\n  Certifications ({len(ent.get('certifications',[]))}):")
for c in ent.get("certifications", []):
    name   = getattr(c,'name','?')
    issuer = getattr(c,'issuer','?')
    print(f"    • {name} — {issuer}")

print(f"\n  Languages ({len(ent.get('languages',[]))}):")
for l in ent.get("languages", []):
    name = getattr(l,'name','?')
    prof = getattr(l,'proficiency','?')
    print(f"    • {name} ({prof})")

# ════════════════════════════════════════════════════════════════════════════
# STEP 3 — Build Candidate
# ════════════════════════════════════════════════════════════════════════════
pause("STEP 3 — Build Candidate Object")
hdr("STEP 3 — Build Candidate Object")

state = wf._build_candidate_node(state)
if state.get("error"): fail(f"Build error: {state['error']}"); sys.exit(1)

c = state["candidate"]
stated = f"{c.total_years_experience_stated}y" if c.total_years_experience_stated else "None"
ok(f"name:                    {c.name}")
ok(f"total_years_experience:  {c.total_years_experience}y  (stated: {stated})")
ok(f"current_role:            {c.current_role}")
ok(f"current_company:         {c.current_company}")
ok(f"location:                {c.location}")
ok(f"skills:                  {len(c.skills)}")
ok(f"work_experience:         {len(c.work_experience)} jobs")
ok(f"education:               {len(c.education)} entries")
ok(f"certifications:          {len(c.certifications)}")
ok(f"languages:               {len(c.languages)}")
ok(f"projects:                {len(c.projects)}")
ok(f"ingestion_date:          {c.ingestion_date}")
ok(f"resume_id:               {c.id}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 4 — Chunking (full detail per chunk)
# ════════════════════════════════════════════════════════════════════════════
pause("STEP 4 — Chunking (full detail)")
hdr("STEP 4 — Chunking")

state = wf._create_chunks_node(state)
chunks = state.get("chunks", [])
if not chunks: fail("No chunks created"); sys.exit(1)

from collections import Counter
by_section = Counter(ch.metadata.get("section","?") for ch in chunks)

ok(f"Total chunks: {len(chunks)}")
print(f"\n  Chunks per section:")
for sec, cnt in sorted(by_section.items(), key=lambda x:-x[1]):
    print(f"    {cnt:3d}  {sec}")

ALL_META_KEYS = sorted(chunks[0].metadata.keys()) if chunks else []
print(f"\n  Metadata schema ({len(ALL_META_KEYS)} keys):")
print(f"    {ALL_META_KEYS}")

print(f"\n{'─'*70}")
print(f"  ALL CHUNKS — FULL DETAIL")
print(f"{'─'*70}")

for i, ch in enumerate(chunks):
    m = ch.metadata
    print(f"\n  {'─'*66}")
    print(f"  CHUNK {i+1}/{len(chunks)}   id={ch.chunk_id}")
    print(f"  {'─'*66}")

    # Core identity
    print(f"  section       : {m.get('section')}")
    print(f"  section_label : {m.get('section_label')}")
    print(f"  chunk_index   : {m.get('chunk_index')}")
    print(f"  resume_id     : {m.get('resume_id') or ch.resume_id}")
    print(f"  candidate_name: {m.get('candidate_name')}")
    print(f"  ingestion_date: {m.get('ingestion_date')}")

    # Profile fields (always present)
    print(f"\n  --- Profile (always-present) ---")
    print(f"  total_years_experience : {m.get('total_years_experience')}")
    print(f"  seniority              : {m.get('seniority')}")
    print(f"  location               : {m.get('location')}")
    print(f"  current_company        : {m.get('current_company')}")
    print(f"  current_role           : {m.get('current_role')}")
    print(f"  top_skills             : {m.get('top_skills','')[:100]}")

    # Section-specific fields
    print(f"\n  --- Section-specific ---")
    print(f"  company        : {m.get('company')}")
    print(f"  role           : {m.get('role')}")
    print(f"  is_current     : {m.get('is_current')}")
    print(f"  is_internship  : {m.get('is_internship')}")
    print(f"  duration_months: {m.get('duration_months')}")
    print(f"  technologies   : {m.get('technologies')}")
    print(f"  university     : {m.get('university')}")
    print(f"  degree         : {m.get('degree')}")
    print(f"  graduation_year: {m.get('graduation_year')}")

    # Extra numeric/bool fields (skills chunk)
    if m.get("skills_count"):
        print(f"  skills_count   : {m.get('skills_count')}")

    # Tags
    print(f"\n  --- Tags (used for metadata pre-filter) ---")
    tags = m.get("tags","")
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    print(f"  total tags: {len(tag_list)}")
    for row_start in range(0, len(tag_list), 5):
        print(f"    {', '.join(tag_list[row_start:row_start+5])}")

    # Full chunk text
    print(f"\n  --- Full chunk text ({len(ch.text)} chars) ---")
    for line in ch.text.split("\n"):
        print(f"    {line}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 5 — Embedding generation
# ════════════════════════════════════════════════════════════════════════════
pause("STEP 5 — Embedding Generation")
hdr("STEP 5 — Embedding Generation")

import numpy as np
from src.utils.embeddings import EmbeddingGenerator

eg = EmbeddingGenerator(model_name=S.embedding_model)
info(f"Model:     {eg.model_name}")
info(f"Dimension: {eg.embedding_dim}d")

# Spot-check normalization on each chunk text
print(f"\n  Normalization check (‖v‖ should be 1.000 for cosine):")
for i, ch in enumerate(chunks):
    v    = eg.generate_embedding(ch.text)
    norm = float(np.linalg.norm(v))
    flag = "✅" if abs(norm - 1.0) < 0.005 else "❌"
    print(f"    chunk {i+1:2d} ({ch.metadata.get('section'):16s})  ‖v‖={norm:.6f}  {flag}")

# Show cosine similarity matrix between chunks
print(f"\n  Cosine similarity matrix (higher = more similar content):")
vecs = np.array([eg.generate_embedding(ch.text) for ch in chunks])
# normalise
norms = np.linalg.norm(vecs, axis=1, keepdims=True)
vecs_n = vecs / norms
sim = vecs_n @ vecs_n.T

header = "         " + "".join(f"  c{i+1:02d}" for i in range(len(chunks)))
print(f"  {header}")
for i in range(len(chunks)):
    row = f"  c{i+1:02d} ({chunks[i].metadata.get('section','?')[:8]:8s})"
    for j in range(len(chunks)):
        val = sim[i,j]
        bar = "▓" if i == j else ("░" if val > 0.7 else " ")
        row += f"  {val:.2f}"
    print(row)

# ════════════════════════════════════════════════════════════════════════════
# STEP 6 — ChromaDB write
# ════════════════════════════════════════════════════════════════════════════
pause("STEP 6 — ChromaDB Write")
hdr("STEP 6 — ChromaDB Write")

before_count = wf.vector_ingestor.collection.count()
info(f"Collection count BEFORE: {before_count}")

try:
    ingested = wf.vector_ingestor.ingest_chunks(chunks)
    after_count = wf.vector_ingestor.collection.count()
    ok(f"Ingested {ingested} chunks (delete-before-add applied)")
    ok(f"Collection count AFTER : {after_count}")
    ok(f"Net change: {after_count - before_count:+d}  (should be 0 for pure re-ingest)")
except Exception as e:
    fail(f"Ingest error: {e}"); import traceback; traceback.print_exc()

# ════════════════════════════════════════════════════════════════════════════
# STEP 7 — Verification (read back from ChromaDB)
# ════════════════════════════════════════════════════════════════════════════
pause("STEP 7 — ChromaDB Verification (read back)")
hdr("STEP 7 — ChromaDB Verification")

raw = wf.vector_ingestor.collection.get(
    where={"candidate_name": c.name},
    include=["metadatas", "documents", "embeddings"],
)

stored_ids   = raw.get("ids", [])
stored_docs  = raw.get("documents", [])
stored_metas = raw.get("metadatas", [])
stored_embs  = raw.get("embeddings", [])

ok(f"Chunks stored for '{c.name}': {len(stored_ids)}  (ingested: {len(chunks)})")

if len(stored_ids) != len(chunks):
    warn(f"Count mismatch! Expected {len(chunks)}, got {len(stored_ids)}")

print(f"\n  Verifying each stored chunk:")
for i, (doc_id, doc_text, meta, emb) in enumerate(
    zip(stored_ids, stored_docs, stored_metas, stored_embs)
):
    dim    = len(emb)
    norm   = float(np.linalg.norm(emb))
    ok_emb = "✅" if (dim == eg.embedding_dim and abs(norm-1.0) < 0.01) else "❌"

    print(f"\n  [{i+1}] id={doc_id}")
    print(f"       section       : {meta.get('section')}")
    print(f"       section_label : {meta.get('section_label')}")
    print(f"       candidate_name: {meta.get('candidate_name')}")
    print(f"       company       : {meta.get('company') or '—'}")
    print(f"       role          : {meta.get('role') or '—'}")
    print(f"       is_current    : {meta.get('is_current')}")
    print(f"       university    : {meta.get('university') or '—'}")
    print(f"       degree        : {meta.get('degree') or '—'}")
    print(f"       embedding     : dim={dim}  ‖v‖={norm:.5f}  {ok_emb}")
    print(f"       text preview  : {doc_text[:120].replace(chr(10),' ')}")

# Semantic search test
print(f"\n{'─'*70}")
print(f"  SEMANTIC SEARCH TEST (top 5, filter to this candidate)")
print(f"{'─'*70}")

try:
    from langchain_chroma import Chroma
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    lc_emb = HuggingFaceEmbeddings(
        model_name=S.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = Chroma(
        persist_directory=str(S.chroma_db_path),
        embedding_function=lc_emb,
        collection_name="resumes",
    )

    test_queries = [
        f"skills and experience of {c.name}",
        f"where did {c.name} work",
        f"education degree university of {c.name}",
    ]
    for q in test_queries:
        results = vs.similarity_search_with_relevance_scores(
            q, k=3, filter={"candidate_name": c.name}
        )
        print(f"\n  Query: \"{q}\"")
        for doc, score in results:
            sec = doc.metadata.get("section","?")
            print(f"    score={score:.4f}  section={sec:18s}  text={doc.page_content[:80].replace(chr(10),' ')}")
except Exception as e:
    warn(f"Semantic search test failed: {e}")

# ════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP2}")
print(f"  SUMMARY")
print(f"{SEP2}")
ok(f"PDF parsed:         {state['candidate_name']}")
ok(f"Sections:           {list(state['sections'].keys())}")
ok(f"Skills extracted:   {len(ent.get('skills',[]))}")
ok(f"Jobs extracted:     {len(ent.get('work_experience',[]))}")
ok(f"Chunks created:     {len(chunks)}  →  {dict(by_section)}")
ok(f"Embedding dim:      {eg.embedding_dim}d  (BGE-large)")
ok(f"ChromaDB chunks:    {after_count} total in collection")
ok(f"Verified stored:    {len(stored_ids)} chunks for {c.name}")
print(f"{SEP2}")
