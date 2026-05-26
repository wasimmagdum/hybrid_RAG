"""Knowledge graph ingestion using NetworkX.

Design:
  Mandatory nodes : Candidate, Company, Skill, University
  Optional nodes  : Certification, Domain, Language
  Edges           : WORKED_AT, HAS_SKILL, STUDIED_AT,
                    EARNED, WORKS_IN_DOMAIN, SPEAKS

Domain nodes are auto-derived from a skill→domain map so queries like
"candidates with ML expertise" work without exact skill matching.
"""

import logging
import pickle
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import networkx as nx
except ImportError:
    raise ImportError("Please install: pip install networkx")

from src.models.entities import Candidate
from config.settings import get_settings

logger = logging.getLogger(__name__)

# ── Domain auto-derivation map ─────────────────────────────────────────────────
# If a candidate has ≥ 2 skills from a bucket, add WORKS_IN_DOMAIN edge.
DOMAIN_SKILL_MAP: Dict[str, List[str]] = {
    # ── Generative AI / LLM (new domain — covers modern AI engineers) ──────
    "generative_ai":    ["llm", "rag", "retrieval augmented generation",
                          "langchain", "langgraph", "llamaindex", "llama index",
                          "prompt engineering", "prompt", "agentic", "agents",
                          "openai", "gpt", "gpt-4", "gemini", "claude", "anthropic",
                          "chatgpt", "generative ai", "genai",
                          "embeddings", "vector database", "vector db",
                          "chromadb", "pinecone", "faiss", "weaviate", "qdrant",
                          "semantic search", "hybrid search", "reranking",
                          "fine-tuning", "finetuning", "lora", "rlhf",
                          "guardrails", "hallucination", "context window",
                          "multi-agent", "tool use", "function calling"],
    # ── Traditional ML / AI ─────────────────────────────────────────────
    "machine_learning":  ["tensorflow", "pytorch", "scikit-learn", "scikitlearn",
                           "keras", "xgboost", "lightgbm", "catboost",
                           "hugging face", "transformers", "bert", "t5", "gpt",
                           "deep learning", "neural network", "cnn", "rnn", "lstm",
                           "nlp", "natural language processing",
                           "computer vision", "object detection",
                           "ml", "ai", "machine learning",
                           "feature engineering", "model training", "inference",
                           "mlflow", "weights & biases", "wandb", "ray"],
    # ── Cloud ────────────────────────────────────────────────────────────
    "cloud":             ["aws", "gcp", "azure", "google cloud", "terraform",
                           "kubernetes", "k8s", "serverless", "lambda", "ec2", "s3",
                           "cloudformation", "pulumi", "heroku", "vercel", "railway"],
    # ── Data engineering ─────────────────────────────────────────────────
    "data_engineering":  ["spark", "kafka", "airflow", "dbt", "hadoop", "flink",
                           "databricks", "snowflake", "data pipeline", "etl",
                           "hdfs", "hive", "presto", "trino", "bigquery"],
    # ── Frontend ─────────────────────────────────────────────────────────
    "frontend":          ["react", "vue", "angular", "svelte", "typescript",
                           "javascript", "next.js", "nextjs", "css", "html", "tailwind",
                           "webpack", "vite", "storybook", "figma"],
    # ── Backend ──────────────────────────────────────────────────────────
    "backend":           ["django", "fastapi", "flask", "spring", "node", "rails",
                           "express", "graphql", "rest api", "microservices",
                           "grpc", "websocket", "celery", "rabbitmq", "redis"],
    # ── DevOps ───────────────────────────────────────────────────────────
    "devops":            ["docker", "kubernetes", "ci/cd", "jenkins", "github actions",
                           "ansible", "terraform", "helm", "prometheus", "grafana",
                           "gitlab ci", "circleci", "datadog", "splunk", "elk"],
    # ── Mobile ───────────────────────────────────────────────────────────
    "mobile":            ["android", "ios", "flutter", "react native", "swift",
                           "kotlin", "xamarin", "expo"],
    # ── Data science ─────────────────────────────────────────────────────
    "data_science":      ["pandas", "numpy", "matplotlib", "seaborn", "jupyter",
                           "statistics", "data analysis", "visualization",
                           "plotly", "tableau", "power bi", "eda"],
    # ── Security ─────────────────────────────────────────────────────────
    "security":          ["cybersecurity", "penetration testing", "siem", "owasp",
                           "ssl", "oauth", "cryptography", "vulnerability",
                           "soc", "zero trust", "devsecops"],
    # ── Blockchain ───────────────────────────────────────────────────────
    "blockchain":        ["solidity", "ethereum", "web3", "smart contract",
                           "defi", "nft", "polygon", "hyperledger"],
}


# --------------------------------------------------------------------------- #
#  Name normalisation
# --------------------------------------------------------------------------- #

_STRIP_SUFFIXES = re.compile(
    r"\b(pvt|ltd|llc|inc|corp|limited|private|the|technologies|tech|solutions|"
    r"services|systems|india|global|group)\b",
    re.IGNORECASE,
)
_PUNCTUATION = re.compile(r"[^\w\s]")
_SPACES      = re.compile(r"\s+")

# Pre-normalisation aliases for language/tool names with special characters.
# Must be applied BEFORE punctuation stripping so C++ doesn't collapse to "c".
_LANG_ALIASES: dict = {
    "c++":    "cpp",
    "c#":     "csharp",
    "f#":     "fsharp",
    ".net":   "dotnet",
    "asp.net": "aspnet",
    "node.js": "nodejs",
    "next.js": "nextjs",
    "vue.js":  "vuejs",
    "react.js": "reactjs",
    "express.js": "expressjs",
    "scikit-learn": "scikitlearn",
    "sci-kit learn": "scikitlearn",
    "langchain": "langchain",
    "langgraph": "langgraph",
}


def _normalise(name: str) -> str:
    """Lowercase, strip common suffixes, collapse spaces → stable node key.

    Special-cases language/tool names with punctuation (C++, C#, .NET, etc.)
    so they get distinct keys instead of all collapsing to the same token.
    """
    if not name:
        return ""
    lowered = name.lower().strip()
    # Apply alias map first (preserves meaningful punctuation differences)
    if lowered in _LANG_ALIASES:
        return _LANG_ALIASES[lowered]
    lowered = _STRIP_SUFFIXES.sub("", lowered)
    lowered = _PUNCTUATION.sub("", lowered)
    lowered = _SPACES.sub("_", lowered).strip("_")
    return lowered


# --------------------------------------------------------------------------- #
#  GraphIngestor
# --------------------------------------------------------------------------- #

class GraphIngestor:
    """Ingest structured resume data into a NetworkX knowledge graph."""

    def __init__(self, persist_path: Optional[Path] = None):
        settings = get_settings()
        if persist_path is None:
            persist_path = settings.graph_db_path / "resume_graph.pkl"

        self.persist_path = Path(persist_path)
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)

        self.graph: nx.MultiDiGraph = (
            self._load() if self.persist_path.exists() else nx.MultiDiGraph()
        )
        logger.info(
            f"Graph ready — nodes: {self.graph.number_of_nodes()}, "
            f"edges: {self.graph.number_of_edges()}"
        )

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def ingest_candidate(self, candidate: Candidate) -> str:
        """
        Add (or update) a candidate and all related nodes/edges.
        Returns the candidate node id.
        """
        logger.info(f"Ingesting candidate into graph: {candidate.name}")

        # ── Candidate node ──────────────────────────────────────────────
        cid = candidate.id
        self._upsert_node(cid, "Candidate", {
            "name":                    candidate.name,
            "email":                   candidate.email,
            "phone":                   candidate.phone,
            "location":                candidate.location,
            "linkedin":                candidate.linkedin,
            "github":                  candidate.github,
            "title":                   candidate.title,
            "age":                     candidate.age,
            "total_years_experience":  candidate.total_years_experience,
            "total_years_stated":      candidate.total_years_experience_stated,
            "current_company":         candidate.current_company,
            "current_role":            candidate.current_role,
            "resume_file":             candidate.resume_file,
            "ingestion_date":          candidate.ingestion_date,
        })

        # ── Clear existing out-edges so re-ingestion is idempotent ────────
        for u, v, k in list(self.graph.out_edges(cid, keys=True)):
            self.graph.remove_edge(u, v, k)

        # ── Skill nodes  ─────────────────────────────────────────────────
        for skill in (candidate.skills or []):
            if not skill.name:
                continue
            sid = self._skill_node(skill.name, skill.category.value if skill.category else "technical")
            self._add_edge(cid, sid, "HAS_SKILL", {
                "proficiency":      skill.proficiency.value if skill.proficiency else None,
                "years_experience": skill.years_experience,
            })

        # ── Company nodes (via work experience) ─────────────────────────
        for exp in (candidate.work_experience or []):
            if not exp.company:
                continue
            co_id = self._company_node(exp.company)
            self._add_edge(cid, co_id, "WORKED_AT", {
                "role":              exp.role,
                "start_date":        exp.start_date,
                "end_date":          exp.end_date,
                "duration_months":   exp.duration_months,
                "is_current":        exp.is_current,
                "is_internship":     exp.is_internship,
                "is_volunteer":      exp.is_volunteer,
                "employment_type":   exp.employment_type,
                "seniority":         exp.seniority.value if exp.seniority else None,
                "technologies":      ", ".join(exp.technologies) if exp.technologies else None,
                "location":          exp.location,
            })

        # ── University nodes (via education) ────────────────────────────
        for edu in (candidate.education or []):
            if not edu.university:
                continue
            uni_id = self._university_node(edu.university)
            self._add_edge(cid, uni_id, "STUDIED_AT", {
                "degree":           edu.degree,
                "field":            edu.field,
                "graduation_year":  edu.graduation_year,
                "gpa":              edu.gpa,
                "honors":           edu.honors,
                "is_current":       edu.is_current,
            })

        # ── Certification nodes ──────────────────────────────────────────
        for cert in (candidate.certifications or []):
            if not cert.name:
                continue
            cert_id = self._certification_node(cert.name, cert.issuer or "")
            self._add_edge(cid, cert_id, "EARNED", {
                "issue_date":    cert.issue_date,
                "expiry_date":   cert.expiry_date,
                "credential_id": cert.credential_id,
            })

        # ── Language nodes ───────────────────────────────────────────────
        for lang in (candidate.languages or []):
            if not lang.name:
                continue
            lang_id = self._language_node(lang.name)
            self._add_edge(cid, lang_id, "SPEAKS", {
                "proficiency": lang.proficiency,
            })

        # ── Domain nodes (auto-derived from skills) ──────────────────────
        skill_names_lower = {
            s.name.lower() for s in (candidate.skills or []) if s.name
        }
        for domain_name, keywords in DOMAIN_SKILL_MAP.items():
            matches = sum(1 for kw in keywords if kw in skill_names_lower)
            if matches >= 1:
                dom_id = self._domain_node(domain_name)
                self._add_edge(cid, dom_id, "WORKS_IN_DOMAIN", {
                    "confidence":     "high" if matches >= 4 else "medium",
                    "matched_skills": matches,
                })

        self._save()
        logger.info(
            f"  ✓ Graph updated — nodes: {self.graph.number_of_nodes()}, "
            f"edges: {self.graph.number_of_edges()}"
        )
        return cid

    def get_stats(self) -> Dict[str, int]:
        """Return node/edge counts by type."""
        node_counts: Dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            label = data.get("label", "Unknown")
            node_counts[label] = node_counts.get(label, 0) + 1

        edge_counts: Dict[str, int] = {}
        for _, _, data in self.graph.edges(data=True):
            rel = data.get("type", "Unknown")
            edge_counts[rel] = edge_counts.get(rel, 0) + 1

        return {"nodes": node_counts, "edges": edge_counts}

    # ------------------------------------------------------------------ #
    #  Node factories (idempotent — normalised key prevents duplicates)
    # ------------------------------------------------------------------ #

    def _skill_node(self, name: str, category: str = "technical") -> str:
        """Return node id for a skill, creating it if needed."""
        key = f"skill::{_normalise(name)}"
        if key not in self.graph:
            self._upsert_node(key, "Skill", {"name": name, "category": category})
        return key

    def _company_node(self, name: str) -> str:
        """Return node id for a company, creating it if needed."""
        key = f"company::{_normalise(name)}"
        if key not in self.graph:
            self._upsert_node(key, "Company", {"name": name, "normalized_name": _normalise(name)})
        return key

    def _university_node(self, name: str) -> str:
        """Return node id for a university, creating it if needed."""
        key = f"university::{_normalise(name)}"
        if key not in self.graph:
            self._upsert_node(key, "University", {"name": name, "normalized_name": _normalise(name)})
        return key

    def _certification_node(self, name: str, issuer: str = "") -> str:
        """Return node id for a certification. Deduplicates by issuer+name."""
        key = f"cert::{_normalise(issuer)}::{_normalise(name)}" if issuer else f"cert::{_normalise(name)}"
        if key not in self.graph:
            self._upsert_node(key, "Certification", {"name": name, "issuer": issuer or None})
        return key

    def _language_node(self, name: str) -> str:
        """Return node id for a spoken language."""
        key = f"language::{_normalise(name)}"
        if key not in self.graph:
            self._upsert_node(key, "Language", {"name": name})
        return key

    def _domain_node(self, domain_name: str) -> str:
        """Return node id for a domain (auto-derived from skills)."""
        key = f"domain::{domain_name}"
        if key not in self.graph:
            self._upsert_node(key, "Domain", {
                "name": domain_name.replace("_", " ").title(),
                "slug": domain_name,
            })
        return key

    # ------------------------------------------------------------------ #
    #  Low-level graph helpers
    # ------------------------------------------------------------------ #

    def _upsert_node(self, node_id: str, label: str, properties: Dict[str, Any]):
        """Add or update a node, skipping None values."""
        props = {k: v for k, v in properties.items() if v is not None}
        props["label"] = label
        props["id"]    = node_id
        self.graph.add_node(node_id, **props)

    def _add_edge(self, from_id: str, to_id: str, rel_type: str, properties: Dict[str, Any]):
        """Add a directed edge with filtered properties."""
        props = {k: v for k, v in properties.items() if v is not None}
        props["type"] = rel_type
        self.graph.add_edge(from_id, to_id, **props)

    # ------------------------------------------------------------------ #
    #  Persistence
    # ------------------------------------------------------------------ #

    def _load(self) -> nx.MultiDiGraph:
        try:
            with open(self.persist_path, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.error(f"Could not load graph, starting fresh: {e}")
            return nx.MultiDiGraph()

    def _save(self):
        try:
            with open(self.persist_path, "wb") as f:
                pickle.dump(self.graph, f)
        except Exception as e:
            logger.error(f"Could not save graph: {e}")
            raise

    # Public alias so external callers (workflow --reset) work
    def save_graph(self):
        self._save()

    # ------------------------------------------------------------------ #
    #  Query helpers (used by retrieval layer)
    # ------------------------------------------------------------------ #

    def find_nodes(self, label: str, **filters) -> List[Dict]:
        """Return all nodes of a given label matching all filter k/v pairs."""
        results = []
        for nid, data in self.graph.nodes(data=True):
            if data.get("label") != label:
                continue
            if all(data.get(k) == v for k, v in filters.items()):
                results.append({"id": nid, **data})
        return results

    def get_candidate_neighbours(self, candidate_id: str) -> Dict[str, List[Dict]]:
        """Return all neighbours of a candidate grouped by relationship type."""
        result: Dict[str, List[Dict]] = {}
        for _, to_id, edge_data in self.graph.out_edges(candidate_id, data=True):
            rel = edge_data.get("type", "UNKNOWN")
            node_data = dict(self.graph.nodes[to_id])
            result.setdefault(rel, []).append({**node_data, **edge_data})
        return result

    def get_candidates_with_skill(self, skill_name: str) -> List[str]:
        """Return candidate ids that have a given skill."""
        sid = f"skill::{_normalise(skill_name)}"
        if sid not in self.graph:
            return []
        return [
            u for u, v, d in self.graph.in_edges(sid, data=True)
            if d.get("type") == "HAS_SKILL"
        ]

    def get_candidates_at_company(self, company_name: str) -> List[Dict]:
        """Return candidates + role details for a given company."""
        coid = f"company::{_normalise(company_name)}"
        if coid not in self.graph:
            return []
        results = []
        for u, v, d in self.graph.in_edges(coid, data=True):
            if d.get("type") == "WORKED_AT":
                cand = dict(self.graph.nodes.get(u, {}))
                results.append({**cand, **d})
        return results

    def get_candidates_at_university(self, university_name: str) -> List[Dict]:
        """Return candidates + education details for a given university."""
        uid = f"university::{_normalise(university_name)}"
        if uid not in self.graph:
            return []
        results = []
        for u, v, d in self.graph.in_edges(uid, data=True):
            if d.get("type") == "STUDIED_AT":
                cand = dict(self.graph.nodes.get(u, {}))
                results.append({**cand, **d})
        return results

    def get_candidates_with_certification(self, cert_name: str) -> List[Dict]:
        """Return candidates who have earned a given certification."""
        norm = _normalise(cert_name)
        # Search all cert nodes whose key contains the normalised name
        matching_ids = [
            nid for nid, data in self.graph.nodes(data=True)
            if data.get("label") == "Certification" and norm in nid
        ]
        results = []
        for cert_id in matching_ids:
            for u, v, d in self.graph.in_edges(cert_id, data=True):
                if d.get("type") == "EARNED":
                    cand = dict(self.graph.nodes.get(u, {}))
                    cert_node = dict(self.graph.nodes.get(cert_id, {}))
                    results.append({**cand, **d, "cert_name": cert_node.get("name", cert_name)})
        return results

    def get_candidates_in_domain(self, domain_name: str) -> List[Dict]:
        """Return candidates who work in a given domain."""
        norm = domain_name.lower().replace(" ", "_").replace("-", "_")
        dom_id = f"domain::{norm}"
        if dom_id not in self.graph:
            # Try partial match
            for nid, data in self.graph.nodes(data=True):
                if data.get("label") == "Domain" and norm in nid:
                    dom_id = nid
                    break
            else:
                return []
        results = []
        for u, v, d in self.graph.in_edges(dom_id, data=True):
            if d.get("type") == "WORKS_IN_DOMAIN":
                cand = dict(self.graph.nodes.get(u, {}))
                results.append({**cand, **d})
        return results

    # ------------------------------------------------------------------ #
    #  Multi-constraint ranked query
    # ------------------------------------------------------------------ #

    def query_candidates_ranked(
        self,
        skills: Optional[List[str]] = None,
        domains: Optional[List[str]] = None,
        companies: Optional[List[str]] = None,
        universities: Optional[List[str]] = None,
        certifications: Optional[List[str]] = None,
        min_years_experience: Optional[float] = None,
        seniority: Optional[str] = None,
        is_current_only: bool = False,
        min_skill_proficiency: Optional[str] = None,
        top_k: int = 10,
    ) -> List[Dict]:
        """
        Multi-constraint ranked candidate search using graph traversal.

        Strategy
        --------
        1. For each constraint bucket (skills / domains / companies / universities /
           certifications) collect the matching candidate-id sets.
        2. Try a full intersection (AND). If it returns results, use those.
           Otherwise fall back to a scored union so we always return something.
        3. Apply attribute filters (min_years, seniority, is_current) on the
           candidate node or its WORKED_AT edges.
        4. Score every surviving candidate:
              score = constraints_satisfied / total_constraints   (0‥1)
                    + 0.02 × total_years_experience               (bonus)
                    + 0.05 × is_current_bonus
        5. Return top_k sorted by score descending, with full detail dicts.

        Parameters
        ----------
        skills               : skill names to match (HAS_SKILL edges)
        domains              : domain slugs to match (WORKS_IN_DOMAIN edges)
        companies            : company names (WORKED_AT edges)
        universities         : university names (STUDIED_AT edges)
        certifications       : certification names (EARNED edges)
        min_years_experience : minimum total_years_experience on Candidate node
        seniority            : required seniority level on any WORKED_AT edge
        is_current_only      : only include candidates currently employed
        min_skill_proficiency: 'beginner'|'intermediate'|'advanced'|'expert'
                               filter on HAS_SKILL edge proficiency
        top_k                : max results to return
        """
        _PROF_RANK = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}

        skills        = [s for s in (skills or [])        if s]
        domains       = [d for d in (domains or [])       if d]
        companies     = [c for c in (companies or [])     if c]
        universities  = [u for u in (universities or [])  if u]
        certifications = [c for c in (certifications or []) if c]

        all_candidate_ids = {
            nid for nid, d in self.graph.nodes(data=True)
            if d.get("label") == "Candidate"
        }
        if not all_candidate_ids:
            return []

        # ── Per-constraint candidate sets ──────────────────────────────────
        constraint_sets: List[set] = []

        # Skills — optional proficiency filter on edge
        min_prof_rank = _PROF_RANK.get((min_skill_proficiency or "").lower(), 0)
        for skill in skills:
            sid = f"skill::{_normalise(skill)}"
            matched: set = set()
            if sid in self.graph:
                for u, _, ed in self.graph.in_edges(sid, data=True):
                    if ed.get("type") != "HAS_SKILL":
                        continue
                    if min_prof_rank:
                        prof = _PROF_RANK.get((ed.get("proficiency") or "").lower(), 0)
                        if prof < min_prof_rank:
                            continue
                    matched.add(u)
            constraint_sets.append(matched)

        # Domains
        for domain in domains:
            norm = domain.lower().replace(" ", "_").replace("-", "_")
            dom_id = f"domain::{norm}"
            if dom_id not in self.graph:
                # partial match
                dom_id = next(
                    (nid for nid, d in self.graph.nodes(data=True)
                     if d.get("label") == "Domain" and norm in nid),
                    None,
                )
            matched = set()
            if dom_id:
                matched = {
                    u for u, _, ed in self.graph.in_edges(dom_id, data=True)
                    if ed.get("type") == "WORKS_IN_DOMAIN"
                }
            constraint_sets.append(matched)

        # Companies — optional seniority + is_current filter on WORKED_AT edge
        for company in companies:
            coid = f"company::{_normalise(company)}"
            matched = set()
            if coid in self.graph:
                for u, _, ed in self.graph.in_edges(coid, data=True):
                    if ed.get("type") != "WORKED_AT":
                        continue
                    if seniority and ed.get("seniority", "").lower() != seniority.lower():
                        continue
                    if is_current_only and not ed.get("is_current"):
                        continue
                    matched.add(u)
            constraint_sets.append(matched)

        # Universities
        for university in universities:
            uid = f"university::{_normalise(university)}"
            matched = set()
            if uid in self.graph:
                matched = {
                    u for u, _, ed in self.graph.in_edges(uid, data=True)
                    if ed.get("type") == "STUDIED_AT"
                }
            constraint_sets.append(matched)

        # Certifications — partial name match
        for cert in certifications:
            norm_cert = _normalise(cert)
            cert_ids = [
                nid for nid, d in self.graph.nodes(data=True)
                if d.get("label") == "Certification" and norm_cert in nid
            ]
            matched = set()
            for cid in cert_ids:
                for u, _, ed in self.graph.in_edges(cid, data=True):
                    if ed.get("type") == "EARNED":
                        matched.add(u)
            constraint_sets.append(matched)

        total_constraints = len(constraint_sets)

        # Hard attribute filters: min_years and is_current are quantitative thresholds.
        # Seniority is kept soft (scored per-candidate) so it never empties the pool.
        filter_constraints = sum([
            1 if min_years_experience is not None else 0,
            1 if is_current_only else 0,
        ])
        seniority_constraint = 1 if seniority else 0  # counted in total but not as hard exclude

        # ── Intersection → fall back to union ─────────────────────────────
        if constraint_sets:
            intersected = constraint_sets[0].copy()
            for s in constraint_sets[1:]:
                intersected &= s

            if intersected:
                candidate_pool = intersected
            else:
                # Scored union — keep everyone, score by how many sets they appear in
                candidate_pool = set().union(*constraint_sets)
        else:
            candidate_pool = all_candidate_ids

        # ── Attribute filters on candidate node ────────────────────────────
        filtered_pool = set()
        for cid in candidate_pool:
            node = self.graph.nodes.get(cid, {})
            if node.get("label") != "Candidate":
                continue
            # min years — prefer the candidate-stated value; fall back to calculated
            if min_years_experience is not None:
                stated = node.get("total_years_stated")
                exp = float(stated) if stated else (node.get("total_years_experience") or 0)
                if exp < min_years_experience:
                    continue
            # NOTE: seniority is a soft constraint — not a hard exclude.
            # It contributes to the score below but never empties the candidate pool.
            # is_current filter (when company not specified)
            if is_current_only and not companies:
                is_cur = any(
                    ed.get("is_current")
                    for _, _, ed in self.graph.out_edges(cid, data=True)
                    if ed.get("type") == "WORKED_AT"
                )
                if not is_cur:
                    continue
            filtered_pool.add(cid)

        # ── Score each candidate ───────────────────────────────────────────
        scored: List[Dict] = []
        for cid in filtered_pool:
            node = dict(self.graph.nodes.get(cid, {}))

            # How many constraint sets contain this candidate?
            satisfied = sum(1 for s in constraint_sets if cid in s)

            # Seniority soft check: does this candidate have a matching WORKED_AT seniority?
            seniority_ok = 0
            if seniority:
                edge_seniorities = [
                    ed.get("seniority", "").lower()
                    for _, _, ed in self.graph.out_edges(cid, data=True)
                    if ed.get("type") == "WORKED_AT"
                ]
                seniority_ok = 1 if seniority.lower() in edge_seniorities else 0

            # Candidates in filtered_pool have passed all hard attribute filters.
            # Seniority adds to both total and satisfied only if matched (soft).
            total = total_constraints + filter_constraints + seniority_constraint
            satisfied_total = satisfied + filter_constraints + seniority_ok
            constraint_score = (satisfied_total / total) if total else 1.0

            exp   = float(node.get("total_years_experience") or 0)
            is_cur = any(
                ed.get("is_current")
                for _, _, ed in self.graph.out_edges(cid, data=True)
                if ed.get("type") == "WORKED_AT"
            )
            score = round(
                constraint_score
                + min(exp * 0.02, 0.2)   # up to +0.2 for experience
                + (0.05 if is_cur else 0),
                4,
            )

            # Gather matched skill names with proficiency/years info
            matched_skills = []
            for _, v, ed in self.graph.out_edges(cid, data=True):
                if ed.get("type") != "HAS_SKILL":
                    continue
                sname = self.graph.nodes[v].get("name", "")
                if any(_normalise(s) == _normalise(sname) for s in skills):
                    prof = ed.get("proficiency") or ""
                    yrs  = ed.get("years_experience")
                    matched_skills.append(
                        f"{sname}" + (f" ({prof})" if prof else "")
                        + (f" {yrs}y" if yrs else "")
                    )

            scored.append({
                **node,
                "id":                   cid,
                "score":                score,
                "constraints_satisfied": satisfied_total,
                "total_constraints":    total,
                "matched_skills":       matched_skills,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        logger.info(
            f"query_candidates_ranked: pool={len(filtered_pool)}  "
            f"constraints={total_constraints}+{filter_constraints}filters  "
            f"returning={min(top_k, len(scored))}"
        )
        return scored[:top_k]
