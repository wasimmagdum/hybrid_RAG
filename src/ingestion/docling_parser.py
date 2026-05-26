"""Docling-based PDF parser with LLM heading classifier.

Design:
  1. Docling converts the PDF using layout-aware ML models → structured markdown.
  2. Section headings are detected from the markdown structure (## / ### lines).
  3. A single, cheap LLM call maps all heading text → canonical section types.
  4. Returns the same interface as PDFParser so the workflow is drop-in compatible.

Canonical section types:
  summary | work_experience | education | skills | projects |
  certifications | awards | languages | other
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from config.settings import get_settings

logger = logging.getLogger(__name__)

# ── Docling import (graceful — fall back to pdfplumber if unavailable) ────────
try:
    from docling.document_converter import DocumentConverter as _DocConverter
    _DOCLING_AVAILABLE = True
except ImportError:
    _DOCLING_AVAILABLE = False
    logger.warning("docling not available — DoclingParser will fall back to pdfplumber")

# ── pdfplumber fallback ───────────────────────────────────────────────────────
try:
    import pdfplumber as _pdfplumber
    _PDFPLUMBER_AVAILABLE = True
except ImportError:
    _PDFPLUMBER_AVAILABLE = False

CANONICAL_TYPES = [
    "summary", "work_experience", "education", "skills",
    "projects", "certifications", "awards", "languages", "other",
]

# Single prompt to classify ALL headings in one LLM call
_CLASSIFY_TEMPLATE = """You are an HR document analyst. Map each resume section heading to one
of these canonical types:
  summary | work_experience | education | skills | projects |
  certifications | awards | languages | other

Headings: {headings_json}

Return ONLY a JSON object — no markdown, no explanation:
{{"<heading>": "<canonical_type>", ...}}

Rules:
- "About Me", "Profile", "Objective", "Career Summary" → summary
- "Experience", "Career History", "Employment", "Work History" → work_experience
- "Education", "Academic", "Qualifications", "Degrees" → education
- "Skills", "Technical Skills", "Competencies", "Tech Stack" → skills
- "Projects", "Portfolio", "Notable Work" → projects
- "Certifications", "Licenses", "Credentials" → certifications
- "Awards", "Achievements", "Honors", "Recognition" → awards
- "Languages" (spoken languages) → languages
- Anything else → other
"""

_CLASSIFY_PROMPT = ChatPromptTemplate.from_template(_CLASSIFY_TEMPLATE)


class DoclingParser:
    """
    PDF parser that uses Docling for layout-aware extraction and an LLM
    to classify section headings to canonical types.

    Falls back to pdfplumber text extraction if Docling fails on a file.
    """

    def __init__(self):
        self.settings = get_settings()
        self._classifier_llm = self._build_classifier_llm()
        if _DOCLING_AVAILABLE:
            self._converter = _DocConverter()
            logger.info("DoclingParser initialised (docling + LLM heading classifier)")
        else:
            self._converter = None
            logger.warning("DoclingParser: docling unavailable, using pdfplumber fallback")

    # ── Public API (same interface as PDFParser) ──────────────────────────────

    def parse_pdf(self, pdf_path: Path) -> Dict:
        """
        Parse a PDF and return structured section content.

        Returns:
            {
              "raw_text":       str,                   # full markdown text
              "sections":       {canonical_type: str}, # keyed by canonical type
              "section_labels": {canonical_type: str}, # original heading per type
              "metadata":       {filename, parser, ...}
            }
        """
        logger.info(f"Parsing with DoclingParser: {pdf_path.name}")

        if _DOCLING_AVAILABLE and self._converter is not None:
            try:
                return self._parse_with_docling(pdf_path)
            except Exception as e:
                logger.warning(f"Docling failed ({e}), falling back to pdfplumber")

        return self._parse_with_pdfplumber(pdf_path)

    def extract_name(self, text: str) -> Optional[str]:
        """
        Best-effort name extraction: first non-empty line that looks like a name.
        The LLM entity extractor will override this anyway.
        """
        for line in text.splitlines():
            line = line.strip().lstrip("#").strip()
            # A name is typically 2-4 words, all non-numeric
            words = line.split()
            if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w.isalpha()):
                return line
        return None

    def extract_contact_info(self, text: str) -> Dict[str, Optional[str]]:
        """Extract contact fields via simple regex patterns (email is deterministic)."""
        info: Dict[str, Optional[str]] = {
            "email": None, "phone": None,
            "linkedin": None, "github": None, "location": None,
        }

        email_m = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
        if email_m:
            info["email"] = email_m.group()

        phone_m = re.search(
            r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}", text
        )
        if phone_m:
            info["phone"] = phone_m.group().strip()

        li_m = re.search(r"linkedin\.com/in/([A-Za-z0-9\-]+)", text, re.IGNORECASE)
        if li_m:
            info["linkedin"] = li_m.group()

        gh_m = re.search(r"github\.com/([A-Za-z0-9\-]+)", text, re.IGNORECASE)
        if gh_m:
            info["github"] = gh_m.group()

        return info

    # ── Docling path ──────────────────────────────────────────────────────────

    def _parse_with_docling(self, pdf_path: Path) -> Dict:
        result = self._converter.convert(str(pdf_path))
        doc = result.document

        # Export to markdown — preserves heading hierarchy (#, ##, ###)
        md_text = doc.export_to_markdown()

        # Split markdown into {heading: body_text} pairs
        raw_sections = self._split_markdown_sections(md_text)

        # Classify headings with LLM (one call for all headings)
        heading_map = self._classify_headings(list(raw_sections.keys()))

        # Merge into canonical buckets
        sections: Dict[str, str] = {}
        section_labels: Dict[str, str] = {}
        for heading, body in raw_sections.items():
            canonical = heading_map.get(heading, "other")
            if canonical in sections:
                sections[canonical] += "\n\n" + body
            else:
                sections[canonical] = body
                section_labels[canonical] = heading  # keep first original label

        logger.info(
            f"Docling sections: {list(sections.keys())} "
            f"({sum(len(v) for v in sections.values())} chars)"
        )

        return {
            "raw_text":       md_text,
            "sections":       sections,
            "section_labels": section_labels,
            "metadata": {
                "filename": pdf_path.name,
                "parser":   "docling",
            },
        }

    def _split_markdown_sections(self, md_text: str) -> Dict[str, str]:
        """
        Split markdown into ordered {heading: body} mapping.
        Headings are lines starting with one or more # characters.
        Content before the first heading is stored under 'header'.
        """
        sections: Dict[str, str] = {}
        current_heading = "header"
        current_lines: List[str] = []

        for line in md_text.splitlines():
            if line.startswith("#"):
                # Save previous section
                body = "\n".join(current_lines).strip()
                if body:
                    sections[current_heading] = body
                current_heading = line.lstrip("#").strip()
                current_lines = []
            else:
                current_lines.append(line)

        # Save last section
        body = "\n".join(current_lines).strip()
        if body:
            sections[current_heading] = body

        # Remove empty sections
        return {k: v for k, v in sections.items() if v.strip()}

    # ── pdfplumber fallback ───────────────────────────────────────────────────

    def _parse_with_pdfplumber(self, pdf_path: Path) -> Dict:
        if not _PDFPLUMBER_AVAILABLE:
            raise RuntimeError("Neither docling nor pdfplumber is available")

        pages = []
        with _pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages.append(t)

        raw_text = "\n\n".join(pages)

        # Keyword-based section detection as last-resort fallback
        sections = self._keyword_section_split(raw_text)
        section_labels = {k: k.replace("_", " ").title() for k in sections}

        logger.info(f"pdfplumber fallback sections: {list(sections.keys())}")

        return {
            "raw_text":       raw_text,
            "sections":       sections,
            "section_labels": section_labels,
            "metadata": {
                "filename": pdf_path.name,
                "parser":   "pdfplumber-fallback",
            },
        }

    def _keyword_section_split(self, text: str) -> Dict[str, str]:
        """
        Minimal keyword-based fallback splitter.
        Returns sections keyed by canonical type.
        """
        KEYWORDS = {
            "summary":         r"(professional\s+summary|summary|objective|about\s+me|profile)",
            "work_experience": r"(work\s+experience|experience|career\s+history|employment)",
            "education":       r"(education|academic|qualifications)",
            "skills":          r"(skills|technical\s+skills|competencies|tech\s+stack)",
            "projects":        r"(projects|portfolio|notable\s+work)",
            "certifications":  r"(certifications?|licenses?|credentials)",
            "awards":          r"(awards?|achievements?|honors?|recognition)",
        }
        patterns = {k: re.compile(v, re.IGNORECASE) for k, v in KEYWORDS.items()}

        sections: Dict[str, str] = {}
        lines = text.splitlines()
        current = "other"
        buf: List[str] = []

        for line in lines:
            stripped = line.strip()
            matched = None
            for sec, pat in patterns.items():
                if pat.fullmatch(stripped) or pat.search(stripped[:50]):
                    matched = sec
                    break
            if matched:
                if buf:
                    sections.setdefault(current, "")
                    sections[current] += "\n".join(buf) + "\n"
                current = matched
                buf = []
            else:
                buf.append(line)
        if buf:
            sections.setdefault(current, "")
            sections[current] += "\n".join(buf)

        return {k: v.strip() for k, v in sections.items() if v.strip()}

    # ── LLM heading classifier ────────────────────────────────────────────────

    def _build_classifier_llm(self):
        provider = self.settings.llm_provider
        if provider == "openai":
            return ChatOpenAI(
                model=self.settings.model_name,
                temperature=0,
                api_key=self.settings.openai_api_key,
            )
        elif provider == "gemini":
            return ChatGoogleGenerativeAI(
                model=self.settings.model_name,
                temperature=0,
                google_api_key=self.settings.google_api_key,
            )
        else:
            return ChatOllama(
                model=self.settings.model_name,
                temperature=0,
                base_url="http://localhost:11434",
            )

    def _classify_headings(self, headings: List[str]) -> Dict[str, str]:
        """One LLM call to classify all headings → canonical types."""
        # Skip trivial / empty headings
        headings = [h for h in headings if h and h.lower() not in ("header", "")]
        if not headings:
            return {}

        try:
            chain = _CLASSIFY_PROMPT | self._classifier_llm
            response = chain.invoke({"headings_json": json.dumps(headings)})
            raw = response.content.strip()
            # Strip markdown code fences if present
            raw = re.sub(r"^```[a-z]*\n?", "", raw, flags=re.MULTILINE)
            raw = re.sub(r"```$", "", raw, flags=re.MULTILINE).strip()
            mapping = json.loads(raw)
            # Validate values
            return {
                h: (t if t in CANONICAL_TYPES else "other")
                for h, t in mapping.items()
            }
        except Exception as e:
            logger.warning(f"Heading classification failed ({e}), marking all as 'other'")
            return {h: "other" for h in headings}
