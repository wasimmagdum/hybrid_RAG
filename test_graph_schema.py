"""Verify graph domain nodes and skill normalisation after schema fixes."""
import os, sys
os.environ["ANONYMIZED_TELEMETRY"] = "False"
sys.path.insert(0, ".")

from src.ingestion.graph_ingestor import GraphIngestor, _normalise

# ── Test normaliser fixes ──────────────────────────────────────────────────
print("=" * 60)
print("NORMALISER TESTS")
print("=" * 60)
cases = [
    ("C++",     "cpp"),
    ("C#",      "csharp"),
    ("F#",      "fsharp"),
    (".NET",    "dotnet"),
    ("Node.js", "nodejs"),
    ("Next.js", "nextjs"),
    ("scikit-learn", "scikitlearn"),
    ("Python",  "python"),
    ("AWS",     "aws"),
    ("LangChain", "langchain"),
]
all_ok = True
for name, expected in cases:
    got = _normalise(name)
    ok = "✅" if got == expected else "❌"
    if got != expected:
        all_ok = False
    print(f"  {ok}  _normalise({name!r:20s}) = {got!r:20s}  (expected {expected!r})")

# ── Inspect graph ──────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("GRAPH STATS")
print("=" * 60)

g = GraphIngestor()
stats = g.get_stats()
nodes = stats["nodes"]
edges = stats["edges"]

print("\nNode counts:")
for label, cnt in sorted(nodes.items(), key=lambda x: -x[1]):
    print(f"  {cnt:4d}  {label}")

print("\nEdge counts:")
for rel, cnt in sorted(edges.items(), key=lambda x: -x[1]):
    print(f"  {cnt:4d}  {rel}")

# ── Domain assignments per candidate ──────────────────────────────────────
print(f"\n{'='*60}")
print("DOMAIN ASSIGNMENTS PER CANDIDATE")
print("=" * 60)

from collections import defaultdict
domain_map: dict = defaultdict(list)
for u, v, data in g.graph.edges(data=True):
    if data.get("type") == "WORKS_IN_DOMAIN":
        cand = g.graph.nodes[u].get("name", u)
        dom  = g.graph.nodes[v].get("name", v)
        conf = data.get("confidence", "?")
        hits = data.get("matched_skills", 0)
        domain_map[cand].append((dom, conf, hits))

for cand in sorted(domain_map):
    domains = sorted(domain_map[cand], key=lambda x: -x[2])
    print(f"\n  {cand}")
    for dom, conf, hits in domains:
        print(f"    → {dom:30s} [{conf}, {hits} matched skill(s)]")

if not domain_map:
    print("  (no WORKS_IN_DOMAIN edges found)")

# ── Skill node sample ──────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("SAMPLE SKILL NODES (first 20)")
print("=" * 60)
skill_nodes = [
    (nid, data["name"])
    for nid, data in g.graph.nodes(data=True)
    if data.get("label") == "Skill"
]
for nid, name in sorted(skill_nodes, key=lambda x: x[1])[:20]:
    print(f"  key={nid:40s}  name={name}")
