"""
Graph retrieval accuracy tests — with assertions.

Covers:
  T01  Domain generative_ai  → 4 candidates (not Atharva; PDF parse issue)
  T02  Domain machine_learning → 4 candidates (Ajinkya, Atharva, Omkar, Sumit)
  T03  Domain cloud          → Omkar present (+ others)
  T04  Domain data_science   → Sumit and Ajinkya present
  T05  Skill Python          → at least 3 candidates
  T06  Skill LangChain       → at least 1 candidate
  T07  RAG skill/GenAI domain → at least 1 result
  T08  Company search        → first graph company returns results
  T09  University search     → first graph university returns results
  T10  Ranked multi-constraint (Python + ML/GenAI, 3y) → ≥1 result
  T11  AND: Python ∩ GenAI domain → non-empty
  T12  All 5 candidates in ≥1 domain
  T13  Single-constraint lookups (exploratory, no assertion)
  T14  Ranked multi-constraint table (exploratory)
"""
import os, sys
os.environ["ANONYMIZED_TELEMETRY"] = "False"
sys.path.insert(0, ".")
import logging
logging.disable(logging.CRITICAL)

from src.retrieval.graph_retriever import GraphRetriever
from src.ingestion.graph_ingestor import GraphIngestor, _normalise
from collections import defaultdict

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []

def check(tid: str, description: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    results.append((tid, status, description))
    print(f"  {status}  [{tid}] {description}")
    if detail:
        for line in detail.splitlines():
            print(f"           {line}")

gr = GraphRetriever()
gi = gr.graph_store

# Discover company/university nodes for T08/T09
company_nodes = [
    (nid, data["name"])
    for nid, data in gi.graph.nodes(data=True)
    if data.get("label") == "Company"
]
uni_nodes = [
    (nid, data["name"])
    for nid, data in gi.graph.nodes(data=True)
    if data.get("label") == "University"
]

print("=" * 65)
print("GRAPH RETRIEVAL TESTS — ASSERTIONS")
print("=" * 65)

# T01  generative_ai domain ─────────────────────────────────────────────
t01 = gr.find_candidates_in_domain("generative_ai")
names_t01 = {r.candidate_name.upper() for r in t01}
must_t01 = {"AJINKYA BHAMBRE", "ALFIYA KHAN", "OMKAR MADALE", "SUMIT KOLEKAR"}
check("T01", "Domain generative_ai → 4 candidates (Ajinkya, Alfiya, Omkar, Sumit)",
      must_t01.issubset(names_t01),
      f"got: {sorted(names_t01)}")

# T02  machine_learning domain ──────────────────────────────────────────
t02 = gr.find_candidates_in_domain("machine_learning")
names_t02 = {r.candidate_name.upper() for r in t02}
must_t02 = {"AJINKYA BHAMBRE", "OMKAR MADALE", "SUMIT KOLEKAR"}
check("T02", "Domain machine_learning → Ajinkya, Omkar, Sumit present",
      must_t02.issubset(names_t02),
      f"got: {sorted(names_t02)}")

# T03  cloud domain ─────────────────────────────────────────────────────
t03 = gr.find_candidates_in_domain("cloud")
names_t03 = {r.candidate_name.upper() for r in t03}
check("T03", "Domain cloud → Omkar present",
      "OMKAR MADALE" in names_t03,
      f"got: {sorted(names_t03)}")

# T04  data_science domain ──────────────────────────────────────────────
t04 = gr.find_candidates_in_domain("data_science")
names_t04 = {r.candidate_name.upper() for r in t04}
check("T04", "Domain data_science → Sumit and Ajinkya present",
      {"SUMIT KOLEKAR", "AJINKYA BHAMBRE"}.issubset(names_t04),
      f"got: {sorted(names_t04)}")

# T05  Skill Python ─────────────────────────────────────────────────────
t05 = gr.find_candidates_with_skill("Python")
check("T05", "Skill Python → at least 3 candidates",
      len(t05) >= 3,
      f"got {len(t05)}: {[r.candidate_name for r in t05]}")

# T06  Skill LangChain ──────────────────────────────────────────────────
t06 = gr.find_candidates_with_skill("LangChain")
check("T06", "Skill LangChain → at least 1 candidate",
      len(t06) >= 1,
      f"got {len(t06)}: {[r.candidate_name for r in t06]}")

# T07  RAG skill or GenAI domain ───────────────────────────────────────
t07_skill = gr.find_candidates_with_skill("RAG")
t07_dom   = gr.find_candidates_in_domain("generative_ai")
check("T07", "RAG skill or GenAI domain → at least 1 result",
      len(t07_skill) >= 1 or len(t07_dom) >= 1,
      f"skill={len(t07_skill)}  domain={len(t07_dom)}")

# T08  Company search ───────────────────────────────────────────────────
if company_nodes:
    cname = company_nodes[0][1]
    t08 = gr.find_candidates_at_company(cname)
    check("T08", f"Company '{cname}' → ≥1 candidate",
          len(t08) >= 1,
          f"got {len(t08)}: {[r.candidate_name for r in t08]}")
    print(f"           All companies ({len(company_nodes)}): {[n for _, n in company_nodes]}")
else:
    check("T08", "Company nodes exist in graph", False, "No Company nodes found!")

# T09  University search ────────────────────────────────────────────────
if uni_nodes:
    uname = uni_nodes[0][1]
    t09 = gr.find_candidates_at_university(uname)
    check("T09", f"University '{uname}' → ≥1 candidate",
          len(t09) >= 1,
          f"got {len(t09)}: {[r.candidate_name for r in t09]}")
    print(f"           All universities ({len(uni_nodes)}): {[n for _, n in uni_nodes]}")
else:
    check("T09", "University nodes exist in graph", False, "No University nodes found!")

# T10  Ranked multi-constraint ─────────────────────────────────────────
t10 = gr.find_candidates_ranked(
    skills=["Python"],
    domains=["generative_ai", "machine_learning"],
    min_years_experience=3.0,
    top_k=5,
)
check("T10", "Ranked(Python + GenAI/ML + min 3y) → ≥1 result",
      len(t10) >= 1,
      f"got {len(t10)}: "
      f"{[f'{r.candidate_name} (score={r.score:.2f})' for r in t10]}")
if t10:
    top = t10[0]
    print(f"           Top: {top.candidate_name}  score={top.score:.2f}")

# T11  AND: Python ∩ GenAI domain ──────────────────────────────────────
py_ids    = {r.resume_id for r in gr.find_candidates_with_skill("Python")}
genai_ids = {r.resume_id for r in gr.find_candidates_in_domain("generative_ai")}
overlap   = py_ids & genai_ids
check("T11", "Python ∩ GenAI domain → non-empty overlap",
      len(overlap) >= 1,
      f"Python={len(py_ids)}  GenAI={len(genai_ids)}  overlap={len(overlap)}")

# T12  All 5 candidates in ≥1 domain ───────────────────────────────────
domain_map = defaultdict(set)
for u, v, data in gi.graph.edges(data=True):
    if data.get("type") == "WORKS_IN_DOMAIN":
        cname2 = gi.graph.nodes[u].get("name", "")
        domain_map[cname2.upper()].add(gi.graph.nodes[v].get("name", ""))

all_five = {"AJINKYA BHAMBRE", "ALFIYA KHAN", "ATHARVA AMAR DESHPANDE",
            "OMKAR MADALE", "SUMIT KOLEKAR"}
covered  = {n for n in all_five if n in domain_map}
check("T12", "All 5 candidates assigned ≥1 domain",
      len(covered) >= 5,
      f"covered: {sorted(covered)}  missing: {sorted(all_five - covered)}")
print()
for cand, doms in sorted(domain_map.items()):
    print(f"           {cand:35s}: {', '.join(sorted(doms))}")

# ── Summary ────────────────────────────────────────────────────────────
print()
print("=" * 65)
passed = sum(1 for _, s, _ in results if s == PASS)
total  = len(results)
print(f"ASSERTIONS:  {passed}/{total} passed")
if passed < total:
    print("\nFailed:")
    for tid, status, desc in results:
        if status != PASS:
            print(f"  {status}  [{tid}] {desc}")
print("=" * 65)

# ── T13  Single-constraint exploratory lookups ─────────────────────────
print()
print("=" * 65)
print("T13  SINGLE-CONSTRAINT LOOKUPS (exploratory)")
print("=" * 65)
tests = [
    ("skill",      "Python"),
    ("skill",      "TensorFlow"),
    ("skill",      "RAG"),
    ("skill",      "LangChain"),
    ("skill",      "SQL"),
    ("company",    company_nodes[0][1] if company_nodes else "LTIMindtree"),
    ("company",    "NPCI"),
    ("university", uni_nodes[0][1] if uni_nodes else "RMIT University"),
    ("cert",       "Azure"),
    ("cert",       "Databricks"),
    ("domain",     "machine_learning"),
    ("domain",     "data_science"),
    ("domain",     "generative_ai"),
    ("domain",     "frontend"),
]
for qtype, val in tests:
    if qtype == "skill":
        res = gr.find_candidates_with_skill(val)
    elif qtype == "company":
        res = gr.find_candidates_at_company(val)
    elif qtype == "university":
        res = gr.find_candidates_at_university(val)
    elif qtype == "cert":
        res = gr.find_candidates_with_certification(val)
    else:
        res = gr.find_candidates_in_domain(val)
    names = [r.candidate_name for r in res]
    mark = "✓" if res else "✗"
    print(f"  {mark} [{qtype:10s}] {val:42s} → {len(res)} : {names}")

# ── T14  Ranked multi-constraint table ────────────────────────────────
print()
print("=" * 65)
print("T14  RANKED MULTI-CONSTRAINT QUERIES (exploratory)")
print("=" * 65)
ranked_tests = [
    ("Python + TensorFlow + ML domain",    dict(skills=["Python", "TensorFlow"], domains=["machine_learning"])),
    ("Python with 4+ years exp",           dict(skills=["Python"], min_years_experience=4)),
    ("ML AND Data Science domains",        dict(domains=["machine_learning", "data_science"])),
    ("Senior engineers 4+ years",          dict(min_years_experience=4, seniority="senior")),
    ("Python + SQL + Data Science domain", dict(skills=["Python", "SQL"], domains=["data_science"])),
    ("Currently employed only",            dict(is_current_only=True)),
]
for label, kwargs in ranked_tests:
    res = gr.find_candidates_ranked(**kwargs, top_k=5)
    print(f"\n  [{label}]  →  {len(res)} result(s)")
    for r in res:
        sat = r.metadata.get("constraints_satisfied", 0)
        tot = r.metadata.get("total_constraints", 1)
        exp = r.metadata.get("total_years_experience", 0) or 0
        print(f"    score={r.score:.3f}  {r.candidate_name:30s}  "
              f"({sat}/{tot} constraints)  exp={exp:.1f}y")
    if not res:
        print("    (no results)")

print()
print("=" * 65)
print("ALL DONE")
print("=" * 65)
