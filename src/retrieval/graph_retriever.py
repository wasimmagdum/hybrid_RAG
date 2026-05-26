"""Graph retrieval from knowledge graph."""

import logging
from typing import List, Optional, Dict, Any
import networkx as nx
from src.ingestion.graph_ingestor import GraphIngestor
from src.models.entities import RetrievalResult
from config.settings import get_settings

logger = logging.getLogger(__name__)


class GraphRetriever:
    """Retrieve information from knowledge graph using structured queries."""
    
    def __init__(self):
        """Initialize graph retriever."""
        self.settings = get_settings()
        self.graph_store = GraphIngestor()
        self.graph = self.graph_store.graph
        logger.info("Graph retriever initialized")
    
    def find_candidates_with_skill(self, skill_name: str) -> List[RetrievalResult]:
        """Find all candidates with a specific skill."""
        logger.info(f"Graph query: candidates with skill '{skill_name}'")
        
        candidate_ids = self.graph_store.get_candidates_with_skill(skill_name)
        
        results = []
        for cid in candidate_ids:
            node_data = dict(self.graph.nodes.get(cid, {}))
            # Also pull edge data for proficiency / years
            edge_attrs = {}
            skill_id = f"skill::{skill_name.lower().strip()}"
            edge_map = self.graph.get_edge_data(cid, skill_id) or {}
            if edge_map:
                edge_attrs = list(edge_map.values())[0]

            content = f"Candidate: {node_data.get('name', 'Unknown')}\n"
            if edge_attrs.get('years_experience'):
                content += f"Years of {skill_name} experience: {edge_attrs['years_experience']}\n"
            if edge_attrs.get('proficiency'):
                content += f"Proficiency: {edge_attrs['proficiency']}\n"
            if node_data.get('current_role'):
                content += f"Current role: {node_data['current_role']}\n"
            if node_data.get('current_company'):
                content += f"Current company: {node_data['current_company']}\n"

            result = RetrievalResult(
                resume_id=cid,
                candidate_name=node_data.get('name', 'Unknown'),
                content=content,
                score=0.9,
                source="graph",
                metadata={
                    "query_type": "skill_match",
                    "skill": skill_name,
                    **node_data,
                    **edge_attrs,
                }
            )
            results.append(result)
        
        logger.info(f"Found {len(results)} candidates with skill '{skill_name}'")
        return results
    
    def find_candidates_at_company(self, company_name: str) -> List[RetrievalResult]:
        """Find all candidates who worked at a specific company."""
        logger.info(f"Graph query: candidates at company '{company_name}'")
        rows = self.graph_store.get_candidates_at_company(company_name)
        # Deduplicate: a candidate may have multiple WORKED_AT edges to the same company
        seen: Dict[str, Dict] = {}
        for row in rows:
            cid = row.get("id", "")
            if cid not in seen:
                seen[cid] = {"row": row, "roles": []}
            if row.get("role"):
                seen[cid]["roles"].append(
                    row["role"]
                    + (f" ({row['start_date']}–{row.get('end_date','Present')})" if row.get("start_date") else "")
                )

        results = []
        for cid, entry in seen.items():
            row  = entry["row"]
            name = row.get("name", "Unknown")
            roles = entry["roles"]
            content = f"Candidate: {name}\nWorked at: {company_name}\n"
            if roles:
                content += f"Role(s): {' | '.join(roles)}\n"
            elif row.get("start_date"):
                content += f"Period: {row['start_date']} - {row.get('end_date', 'Present')}\n"
            if row.get("current_role"):
                content += f"Current role: {row['current_role']}\n"
            results.append(RetrievalResult(
                resume_id=cid,
                candidate_name=name,
                content=content,
                score=0.9,
                source="graph",
                metadata={"query_type": "company_match", "company": company_name, **row},
            ))
        logger.info(f"Found {len(results)} candidates at '{company_name}'")
        return results

    def find_candidates_at_university(self, university_name: str) -> List[RetrievalResult]:
        """Find all candidates who studied at a specific university."""
        logger.info(f"Graph query: candidates at university '{university_name}'")
        rows = self.graph_store.get_candidates_at_university(university_name)
        results = []
        for row in rows:
            name = row.get("name", "Unknown")
            cid  = row.get("id", "")
            content = f"Candidate: {name}\n"
            content += f"Studied at: {university_name}\n"
            if row.get("degree"):
                content += f"Degree: {row['degree']}"
                if row.get("field"):
                    content += f" in {row['field']}"
                content += "\n"
            if row.get("graduation_year"):
                content += f"Graduated: {row['graduation_year']}\n"
            if row.get("current_role"):
                content += f"Current role: {row['current_role']}\n"
            results.append(RetrievalResult(
                resume_id=cid,
                candidate_name=name,
                content=content,
                score=0.9,
                source="graph",
                metadata={"query_type": "university_match", "university": university_name, **row},
            ))
        logger.info(f"Found {len(results)} candidates at university '{university_name}'")
        return results

    def find_candidates_with_certification(self, cert_name: str) -> List[RetrievalResult]:
        """Find all candidates who have earned a given certification."""
        logger.info(f"Graph query: candidates with certification '{cert_name}'")
        rows = self.graph_store.get_candidates_with_certification(cert_name)
        results = []
        for row in rows:
            name = row.get("name", "Unknown")
            cid  = row.get("id", "")
            content = f"Candidate: {name}\nCertification: {row.get('cert_name', cert_name)}\n"
            if row.get("issuer"):
                content += f"Issued by: {row['issuer']}\n"
            if row.get("current_role"):
                content += f"Current role: {row['current_role']}\n"
            results.append(RetrievalResult(
                resume_id=cid,
                candidate_name=name,
                content=content,
                score=0.9,
                source="graph",
                metadata={"query_type": "certification_match", "certification": cert_name, **row},
            ))
        logger.info(f"Found {len(results)} candidates with certification '{cert_name}'")
        return results

    def find_candidates_in_domain(self, domain_name: str) -> List[RetrievalResult]:
        """Find all candidates who work in a given technology domain."""
        logger.info(f"Graph query: candidates in domain '{domain_name}'")
        rows = self.graph_store.get_candidates_in_domain(domain_name)
        results = []
        for row in rows:
            name = row.get("name", "Unknown")
            cid  = row.get("id", "")
            content = f"Candidate: {name}\nDomain: {domain_name.replace('_', ' ').title()}\n"
            if row.get("current_role"):
                content += f"Current role: {row['current_role']}\n"
            if row.get("total_years_experience"):
                content += f"Experience: {row['total_years_experience']} years\n"
            results.append(RetrievalResult(
                resume_id=cid,
                candidate_name=name,
                content=content,
                score=0.85,
                source="graph",
                metadata={"query_type": "domain_match", "domain": domain_name, **row},
            ))
        logger.info(f"Found {len(results)} candidates in domain '{domain_name}'")
        return results

    def find_candidates_ranked(
        self,
        skills: List[str] = None,
        domains: List[str] = None,
        companies: List[str] = None,
        universities: List[str] = None,
        certifications: List[str] = None,
        min_years_experience: float = None,
        seniority: str = None,
        is_current_only: bool = False,
        min_skill_proficiency: str = None,
        top_k: int = 8,
    ) -> List[RetrievalResult]:
        """
        Multi-constraint ranked graph query. Uses AND intersection, falls back
        to scored union. Filters on edge attributes (seniority, is_current,
        proficiency) and candidate node attributes (total_years_experience).
        """
        logger.info(
            f"Ranked graph query — skills={skills}  domains={domains}  "
            f"companies={companies}  unis={universities}  certs={certifications}  "
            f"min_years={min_years_experience}  seniority={seniority}  "
            f"current_only={is_current_only}"
        )

        rows = self.graph_store.query_candidates_ranked(
            skills=skills,
            domains=domains,
            companies=companies,
            universities=universities,
            certifications=certifications,
            min_years_experience=min_years_experience,
            seniority=seniority,
            is_current_only=is_current_only,
            min_skill_proficiency=min_skill_proficiency,
            top_k=top_k,
        )

        results = []
        for row in rows:
            name  = row.get("name", "Unknown")
            cid   = row.get("id", "")
            score = row.get("score", 0.5)
            sat   = row.get("constraints_satisfied", 0)
            total = row.get("total_constraints", 1)
            exp   = row.get("total_years_stated") or row.get("total_years_experience")
            curr_role    = row.get("current_role", "")
            curr_company = row.get("current_company", "")
            loc          = row.get("location", "")

            # ── Build rich summary line ───────────────────────────────────
            lines = [f"Candidate: {name}"]
            lines.append(f"Match score: {score:.2f}  ({sat}/{total} constraints satisfied)")
            if exp:
                lines.append(f"Experience: {exp:.1f} years")
            if curr_role or curr_company:
                lines.append(
                    f"Current position: {curr_role}"
                    + (f" @ {curr_company}" if curr_company else "")
                )
            if loc:
                lines.append(f"Location: {loc}")
            if row.get("matched_skills"):
                lines.append(f"Matched skills: {', '.join(row['matched_skills'])}")

            # Neighbours summary from graph
            neighbours = self.graph_store.get_candidate_neighbours(cid)
            all_skills = [
                d.get("name", "") for d in neighbours.get("HAS_SKILL", [])
                if d.get("name")
            ]
            if all_skills:
                lines.append(f"All skills ({len(all_skills)}): {', '.join(all_skills[:15])}")

            worked_at = [
                f"{d.get('role', '?')} @ {d.get('name', '?')}"
                + (" [current]" if d.get("is_current") else "")
                + (f" {d.get('duration_months', 0)//12}y" if d.get("duration_months") else "")
                for d in neighbours.get("WORKED_AT", [])
                if d.get("name")
            ]
            if worked_at:
                lines.append(f"Work history: {' | '.join(worked_at)}")

            studied_at = [
                f"{d.get('degree', '')} from {d.get('name', '')}"
                for d in neighbours.get("STUDIED_AT", [])
                if d.get("name")
            ]
            if studied_at:
                lines.append(f"Education: {'; '.join(studied_at)}")

            certs = [d.get("name", "") for d in neighbours.get("EARNED", []) if d.get("name")]
            if certs:
                lines.append(f"Certifications: {', '.join(certs)}")

            results.append(RetrievalResult(
                resume_id=cid,
                candidate_name=name,
                content="\n".join(lines),
                score=score,
                source="graph",
                metadata={
                    "query_type":             "ranked_multi_constraint",
                    "constraints_satisfied":  sat,
                    "total_constraints":      total,
                    **{k: v for k, v in row.items()
                       if isinstance(v, (str, int, float, bool)) and k != "id"},
                },
            ))

        logger.info(f"Ranked query returned {len(results)} candidates")
        return results

    def find_candidates_with_skills_and_company(
        self,
        skills: List[str],
        company: str
    ) -> List[RetrievalResult]:
        """Find candidates with specific skills who worked at a company (AND query)."""
        logger.info(f"Graph query: skills {skills} AND company '{company}'")
        
        # Get candidates with skills — returns List[str] (candidate IDs)
        skill_candidates = set()
        for skill in skills:
            candidate_ids = self.graph_store.get_candidates_with_skill(skill)
            if not skill_candidates:
                skill_candidates = set(candidate_ids)
            else:
                skill_candidates &= set(candidate_ids)
        
        # Get candidates at company
        company_candidates = self.find_candidates_at_company(company)
        company_ids = {c.resume_id for c in company_candidates}
        
        # Intersection
        matching_ids = skill_candidates & company_ids
        
        results = []
        for candidate_id in matching_ids:
            node_data = self.graph.nodes[candidate_id]
            
            content = f"Candidate: {node_data.get('name', 'Unknown')}\n"
            content += f"Skills: {', '.join(skills)}\n"
            content += f"Company: {company}\n"
            
            result = RetrievalResult(
                resume_id=candidate_id,
                candidate_name=node_data.get('name', 'Unknown'),
                content=content,
                score=0.95,  # Very high confidence for complex match
                source="graph",
                metadata={
                    "query_type": "complex_match",
                    "skills": skills,
                    "company": company,
                    **node_data
                }
            )
            results.append(result)
        
        logger.info(f"Found {len(results)} matching candidates")
        return results
    
    def get_candidate_profile(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """Get complete profile for a candidate from the graph."""
        if candidate_id not in self.graph.nodes:
            return None
        
        candidate_data = self.graph.nodes[candidate_id]
        
        # Get connected entities
        profile = {
            **candidate_data,
            "skills": [],
            "companies": [],
            "education": [],
            "projects": []
        }
        
        # Get skills
        for succ in self.graph.successors(candidate_id):
            node_data = self.graph.nodes[succ]
            edge_data = list(self.graph.get_edge_data(candidate_id, succ).values())[0]
            
            if node_data.get('label') == 'Skill':
                profile['skills'].append({
                    "name": node_data.get('name'),
                    "years_experience": edge_data.get('years_experience'),
                    "proficiency": edge_data.get('proficiency')
                })
            elif node_data.get('label') == 'Company':
                profile['companies'].append({
                    "name": node_data.get('name'),
                    "start_date": edge_data.get('start_date'),
                    "end_date": edge_data.get('end_date')
                })
            elif node_data.get('label') == 'Education':
                profile['education'].append({
                    "degree": node_data.get('degree'),
                    "university": node_data.get('university'),
                    "year": node_data.get('graduation_year')
                })
            elif node_data.get('label') == 'Project':
                profile['projects'].append({
                    "name": node_data.get('name'),
                    "description": node_data.get('description')
                })
        
        return profile
    
    def search_by_query(self, query_params: Dict[str, Any]) -> List[RetrievalResult]:
        """
        Generic search based on query parameters.
        
        Args:
            query_params: Dictionary with search parameters
                - skill: Skill name
                - company: Company name
                - skills_and_company: Dict with 'skills' and 'company'
                
        Returns:
            List of RetrievalResult objects
        """
        if 'skill' in query_params:
            return self.find_candidates_with_skill(query_params['skill'])
        elif 'company' in query_params:
            return self.find_candidates_at_company(query_params['company'])
        elif 'skills_and_company' in query_params:
            params = query_params['skills_and_company']
            return self.find_candidates_with_skills_and_company(
                skills=params['skills'],
                company=params['company']
            )
        else:
            logger.warning("No valid query parameters provided")
            return []
