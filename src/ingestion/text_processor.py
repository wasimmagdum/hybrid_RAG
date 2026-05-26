"""Section-aware resume chunker — builds chunks from a structured Candidate object.

Metadata schema (12 fields — filterable only)
──────────────────────────────────────────────
Only fields actually used in ChromaDB where={} filters or recruiter display
are stored as metadata. All other content (role, university, skills, tags, etc.)
lives in the chunk text and is handled by the BGE embedding.

  candidate_id, candidate_name, ingestion_date  — identity / dedup
  email, phone                                  — recruiter contact
  total_years_experience, seniority, location   — profile filters
  section                                       — chunk type filter
  company, is_current, is_internship            — work filters
"""

import logging
import uuid
from typing import List, Optional

from src.models.entities import Candidate, WorkExperience, ResumeChunk

logger = logging.getLogger(__name__)


class TextProcessor:
    """
    Produces semantically rich, section-based chunks from a Candidate object.

    Chunk types:
      overview      — synthesised profile paragraph (best for role-fit queries)
      work_N        — one per role (best for "who worked at X / used Y" queries)
      education     — all degrees combined
      skills        — categorised skill list
      projects      — combined if ≤3, else one per project
      certifications — if any certs exist
      other_<label> — any unrecognised sections (passed through from docling)
    """

    # ── Public API ─────────────────────────────────────────────────────────

    def chunk_candidate(
        self,
        candidate: Candidate,
        extra_sections: Optional[dict] = None,
        section_labels: Optional[dict] = None,
    ) -> List[ResumeChunk]:
        """
        Create all chunks for a candidate.

        Args:
            candidate:      Fully populated Candidate object.
            extra_sections: {canonical_type: text} dict of sections that
                            didn't map to a structured model (e.g. "other").
            section_labels: {canonical_type: original_heading} mapping from parser.
        """
        extra_sections = extra_sections or {}
        section_labels = section_labels or {}
        chunks: List[ResumeChunk] = []
        idx = 0

        chunk = self._overview_chunk(candidate, idx, section_labels.get("summary", ""))
        if chunk:
            chunks.append(chunk)
            idx += 1

        for exp in (candidate.work_experience or []):
            chunk = self._work_chunk(candidate, exp, idx, section_labels.get("work_experience", ""))
            if chunk:
                chunks.append(chunk)
                idx += 1

        chunk = self._education_chunk(candidate, idx, section_labels.get("education", ""))
        if chunk:
            chunks.append(chunk)
            idx += 1

        chunk = self._skills_chunk(candidate, idx, section_labels.get("skills", ""))
        if chunk:
            chunks.append(chunk)
            idx += 1

        project_chunks = self._project_chunks(
            candidate, idx, section_labels.get("projects", "")
        )
        chunks.extend(project_chunks)
        idx += len(project_chunks)

        cert_chunk = self._certifications_chunk(
            candidate, idx, section_labels.get("certifications", "")
        )
        if cert_chunk:
            chunks.append(cert_chunk)
            idx += 1

        # Passthrough "other" sections (publications, volunteer, etc.)
        for sec_type, text in extra_sections.items():
            if not text or not text.strip():
                continue
            label = section_labels.get(sec_type, sec_type.replace("_", " ").title())
            chunk = self._other_chunk(candidate, sec_type, label, text, idx)
            if chunk:
                chunks.append(chunk)
                idx += 1

        logger.debug(f"Created {len(chunks)} chunks for {candidate.name}")
        return chunks

    # Backward-compat shim
    def chunk_by_sections(self, sections, resume_id, candidate_name):
        logger.warning("chunk_by_sections() called — use chunk_candidate() instead.")
        return []

    # ── Universal metadata builder ─────────────────────────────────────────

    def _get_seniority(self, candidate: Candidate) -> str:
        for exp in (candidate.work_experience or []):
            if exp.seniority and not exp.is_internship:
                return exp.seniority.value
        return ""

    def _base_meta(
        self,
        candidate: Candidate,
        section_type: str,
    ) -> dict:
        """
        Lean metadata — only fields that are actually used in ChromaDB
        where={} filters or needed for recruiter display.
        Everything else (role, university, tags, skills, etc.) lives in
        the chunk text and is handled by the embedding.
        """
        return {
            # Identity
            "candidate_id":           candidate.id,
            "candidate_name":         candidate.name or "",
            "ingestion_date":         candidate.ingestion_date or "",
            # Contact — shown to recruiter after a match
            "email":                  getattr(candidate, 'email', None) or "",
            "phone":                  getattr(candidate, 'phone', None) or "",
            # Profile filters
            "total_years_experience": float(candidate.total_years_experience or 0),
            "seniority":              self._get_seniority(candidate),
            "location":               candidate.location or "",
            "section":                section_type,
            # Work-specific filters (empty for non-work chunks)
            "company":                "",
            "is_current":             False,
            "is_internship":          False,
        }

    # ── Chunk builders ─────────────────────────────────────────────────────

    def _overview_chunk(
        self, candidate: Candidate, idx: int, label: str
    ) -> Optional[ResumeChunk]:
        name = candidate.name or "This candidate"
        parts = [name]

        headline = candidate.title or candidate.current_role
        if headline:
            parts.append(f"is a {headline}")

        exp = candidate.total_years_experience or candidate.total_years_experience_stated
        if exp:
            parts.append(f"with {exp} years of professional experience")

        if candidate.location:
            parts.append(f"based in {candidate.location}")

        parts[-1] = parts[-1].rstrip(".") + "."

        if candidate.current_company:
            parts.append(f"Currently working at {candidate.current_company}.")

        if candidate.summary:
            parts.append(candidate.summary.strip())

        skills = candidate.skills or []

        def _cat(c):
            return [s.name for s in skills if s.name and s.category and s.category.value == c]

        langs      = _cat("language")
        frameworks = _cat("framework")
        tools      = _cat("tool")
        domains    = [s.name for s in skills if s.name and s.category
                      and s.category.value in ("technical", "domain")]
        if langs:      parts.append(f"Languages: {', '.join(langs[:8])}.")
        if frameworks: parts.append(f"Frameworks: {', '.join(frameworks[:8])}.")
        if tools:      parts.append(f"Tools: {', '.join(tools[:8])}.")
        if domains:    parts.append(f"Domains: {', '.join(domains[:8])}.")

        edu_summaries = []
        for edu in (candidate.education or []):
            deg = f"{edu.degree or ''} {edu.field or ''}".strip()
            uni = edu.university or ""
            yr  = f"({edu.graduation_year})" if edu.graduation_year else ""
            if deg or uni:
                edu_summaries.append(f"{deg} from {uni} {yr}".strip())
        if edu_summaries:
            parts.append(f"Education: {'; '.join(edu_summaries)}.")

        if candidate.certifications:
            cert_names = [c.name for c in candidate.certifications if c.name][:5]
            if cert_names:
                parts.append(f"Certifications: {', '.join(cert_names)}.")

        if candidate.languages:
            lang_names = [l.name for l in candidate.languages if l.name][:5]
            if lang_names:
                parts.append(f"Spoken languages: {', '.join(lang_names)}.")

        text = " ".join(parts)
        if len(text) < 60:
            return None

        return ResumeChunk(
            chunk_id=str(uuid.uuid4()),
            resume_id=candidate.id,
            candidate_name=candidate.name,
            text=text,
            section="overview",
            chunk_index=idx,
            metadata=self._base_meta(candidate, "overview"),
        )

    def _work_chunk(
        self,
        candidate: Candidate,
        exp: WorkExperience,
        idx: int,
        label: str,
    ) -> Optional[ResumeChunk]:
        company = exp.company or "Unknown Company"
        role    = exp.role    or "Unknown Role"
        start   = exp.start_date or ""
        end     = exp.end_date   or ("Present" if exp.is_current else "")
        date_range = f"{start} – {end}".strip(" –")

        duration_str = ""
        if exp.duration_months:
            yrs, mos = divmod(exp.duration_months, 12)
            duration_str = (f"{yrs}y {mos}m" if yrs else f"{mos}m").strip()

        flags = []
        if exp.is_internship: flags.append("Internship")
        if exp.is_volunteer:  flags.append("Volunteer")
        if exp.is_current:    flags.append("Current")
        flag_str = f" [{', '.join(flags)}]" if flags else ""

        parts = [f"{candidate.name or 'Candidate'} worked at {company} as {role}{flag_str}."]
        if date_range:
            dur = f" ({duration_str})" if duration_str else ""
            parts.append(f"Period: {date_range}{dur}.")
        if exp.location:
            parts.append(f"Location: {exp.location}.")
        if exp.responsibilities:
            parts.append("Responsibilities: " + " ".join(exp.responsibilities[:5]))
        if exp.achievements:
            parts.append("Achievements: " + " ".join(exp.achievements[:4]))
        if exp.technologies:
            parts.append(f"Technologies: {', '.join(exp.technologies[:15])}.")

        text = " ".join(parts)
        if len(text) < 40:
            return None

        meta = self._base_meta(candidate, "work_experience")
        meta.update({
            "company":       company,
            "is_current":    bool(exp.is_current),
            "is_internship": bool(exp.is_internship),
        })

        return ResumeChunk(
            chunk_id=str(uuid.uuid4()),
            resume_id=candidate.id,
            candidate_name=candidate.name,
            text=text,
            section="work_experience",
            chunk_index=idx,
            metadata=meta,
        )

    def _education_chunk(
        self, candidate: Candidate, idx: int, label: str
    ) -> Optional[ResumeChunk]:
        if not candidate.education:
            return None

        parts = [f"{candidate.name or 'Candidate'}'s education:"]
        degree_names, university_names, grad_years = [], [], []

        for edu in candidate.education:
            deg = (f"{edu.degree} in {edu.field}" if edu.field else edu.degree) or ""
            uni = edu.university or ""
            yr  = edu.graduation_year
            honors_str = f" — {edu.honors}" if edu.honors else ""
            gpa_str    = f", GPA {edu.gpa}" if edu.gpa else ""
            if deg or uni:
                parts.append(f"{deg} from {uni}{f' ({yr})' if yr else ''}{honors_str}{gpa_str}.")
            if edu.degree:   degree_names.append(edu.degree)
            if uni:          university_names.append(uni)
            if yr:           grad_years.append(str(yr))

        text = " ".join(parts)
        if len(text) < 40:
            return None

        meta = self._base_meta(candidate, "education")

        return ResumeChunk(
            chunk_id=str(uuid.uuid4()),
            resume_id=candidate.id,
            candidate_name=candidate.name,
            text=text,
            section="education",
            chunk_index=idx,
            metadata=meta,
        )

    def _skills_chunk(
        self, candidate: Candidate, idx: int, label: str
    ) -> Optional[ResumeChunk]:
        if not candidate.skills:
            return None

        groups: dict = {}
        for skill in candidate.skills:
            if not skill.name:
                continue
            cat = skill.category.value if skill.category else "technical"
            groups.setdefault(cat, []).append(skill.name)

        if not groups:
            return None

        label_map = {
            "language":  "Programming Languages",
            "framework": "Frameworks & Libraries",
            "tool":      "Tools & Platforms",
            "cloud":     "Cloud Platforms",
            "technical": "Technical Skills",
            "domain":    "Domain Knowledge",
            "soft":      "Soft Skills",
        }

        parts = [f"{candidate.name or 'Candidate'}'s skills:"]
        for cat, names in groups.items():
            parts.append(f"{label_map.get(cat, cat.title())}: {', '.join(names[:15])}.")

        text = " ".join(parts)
        all_skills = [s.name for s in candidate.skills if s.name]

        meta = self._base_meta(candidate, "skills")

        return ResumeChunk(
            chunk_id=str(uuid.uuid4()),
            resume_id=candidate.id,
            candidate_name=candidate.name,
            text=text,
            section="skills",
            chunk_index=idx,
            metadata=meta,
        )

    def _certifications_chunk(
        self, candidate: Candidate, idx: int, label: str
    ) -> Optional[ResumeChunk]:
        certs = [c for c in (candidate.certifications or []) if c.name]
        if not certs:
            return None

        parts = [f"{candidate.name or 'Candidate'}'s certifications:"]
        for cert in certs:
            line = cert.name
            if cert.issuer:
                line += f" by {cert.issuer}"
            if cert.issue_date:
                line += f" ({cert.issue_date})"
            parts.append(line + ".")

        text = " ".join(parts)

        meta = self._base_meta(candidate, "certifications")

        return ResumeChunk(
            chunk_id=str(uuid.uuid4()),
            resume_id=candidate.id,
            candidate_name=candidate.name,
            text=text,
            section="certifications",
            chunk_index=idx,
            metadata=meta,
        )

    def _project_chunks(
        self, candidate: Candidate, start_idx: int, label: str
    ) -> List[ResumeChunk]:
        projects = [p for p in (candidate.projects or []) if p.name]
        if not projects:
            return []

        def _make(text: str, idx: int, extra: dict) -> ResumeChunk:
            meta = self._base_meta(candidate, "projects")
            return ResumeChunk(
                chunk_id=str(uuid.uuid4()),
                resume_id=candidate.id,
                candidate_name=candidate.name,
                text=text,
                section="projects",
                chunk_index=idx,
                metadata=meta,
            )

        if len(projects) <= 3:
            parts = [f"{candidate.name or 'Candidate'}'s projects:"]
            for p in projects:
                tech = f" Technologies: {', '.join(p.technologies)}." if p.technologies else ""
                parts.append(f"{p.name}: {p.description or ''}{tech}")
            return [_make(" ".join(parts), start_idx, {})]

        return [
            _make(
                f"{candidate.name or 'Candidate'} — Project: {p.name}. "
                f"{p.description or ''} "
                f"{'Technologies: ' + ', '.join(p.technologies) + '.' if p.technologies else ''}",
                start_idx + i,
                {},
            )
            for i, p in enumerate(projects)
        ]

    def _other_chunk(
        self,
        candidate: Candidate,
        sec_type: str,
        label: str,
        text: str,
        idx: int,
    ) -> Optional[ResumeChunk]:
        """Passthrough chunk for unrecognised sections (publications, volunteer, etc.)."""
        if not text.strip():
            return None

        full_text = f"{candidate.name or 'Candidate'} — {label}:\n{text.strip()}"
        meta = self._base_meta(candidate, sec_type)

        return ResumeChunk(
            chunk_id=str(uuid.uuid4()),
            resume_id=candidate.id,
            candidate_name=candidate.name,
            text=full_text,
            section=sec_type,
            chunk_index=idx,
            metadata=meta,
        )
