"""PDF parser for extracting text from resume PDFs."""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
import re

try:
    import PyPDF2
    import pdfplumber
except ImportError:
    raise ImportError("Please install: pip install PyPDF2 pdfplumber")

logger = logging.getLogger(__name__)


class PDFParser:
    """Parse PDF resumes and extract structured text."""
    
    def __init__(self):
        """Initialize PDF parser."""
        self.section_patterns = self._compile_section_patterns()
    
    def _compile_section_patterns(self) -> Dict[str, re.Pattern]:
        """Compile regex patterns for identifying resume sections."""
        return {
            "summary": re.compile(
                r"(professional\s+summary|summary|objective|profile|about\s+me)",
                re.IGNORECASE
            ),
            "experience": re.compile(
                r"(work\s+experience|experience|professional\s+experience|employment|work\s+history)",
                re.IGNORECASE
            ),
            "education": re.compile(
                r"(education|academic|qualifications|degrees)",
                re.IGNORECASE
            ),
            "skills": re.compile(
                r"(skills|technical\s+skills|core\s+competencies|expertise|technologies)",
                re.IGNORECASE
            ),
            "projects": re.compile(
                r"(projects|key\s+projects|notable\s+projects)",
                re.IGNORECASE
            ),
            "certifications": re.compile(
                r"(certifications|certificates|licenses)",
                re.IGNORECASE
            ),
            "contact": re.compile(
                r"(contact|personal\s+information|details)",
                re.IGNORECASE
            ),
        }
    
    def parse_pdf(self, pdf_path: Path) -> Dict[str, any]:
        """
        Parse a PDF resume and extract text with metadata.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary containing:
                - raw_text: Full text content
                - sections: Dictionary of identified sections
                - metadata: File metadata
        """
        logger.info(f"Parsing PDF: {pdf_path}")
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        # Try pdfplumber first (better text extraction)
        try:
            result = self._parse_with_pdfplumber(pdf_path)
            if result["raw_text"].strip():
                return result
        except Exception as e:
            logger.warning(f"pdfplumber failed: {e}, trying PyPDF2")
        
        # Fallback to PyPDF2
        try:
            return self._parse_with_pypdf2(pdf_path)
        except Exception as e:
            logger.error(f"Both parsers failed for {pdf_path}: {e}")
            raise
    
    def _parse_with_pdfplumber(self, pdf_path: Path) -> Dict[str, any]:
        """Parse PDF using pdfplumber."""
        text_pages = []
        
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_pages.append(text)
        
        raw_text = "\n\n".join(text_pages)
        sections = self._identify_sections(raw_text)
        
        return {
            "raw_text": raw_text,
            "sections": sections,
            "metadata": {
                "filename": pdf_path.name,
                "num_pages": len(text_pages),
                "parser": "pdfplumber"
            }
        }
    
    def _parse_with_pypdf2(self, pdf_path: Path) -> Dict[str, any]:
        """Parse PDF using PyPDF2."""
        text_pages = []
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    text_pages.append(text)
        
        raw_text = "\n\n".join(text_pages)
        sections = self._identify_sections(raw_text)
        
        return {
            "raw_text": raw_text,
            "sections": sections,
            "metadata": {
                "filename": pdf_path.name,
                "num_pages": len(text_pages),
                "parser": "PyPDF2"
            }
        }
    
    def _identify_sections(self, text: str) -> Dict[str, str]:
        """
        Identify and extract sections from resume text.
        
        Args:
            text: Full resume text
            
        Returns:
            Dictionary mapping section names to their content
        """
        sections = {}
        lines = text.split('\n')
        
        current_section = "header"
        current_content = []
        
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue
            
            # Check if line is a section header
            section_found = None
            for section_name, pattern in self.section_patterns.items():
                if pattern.search(line_stripped):
                    # Save previous section
                    if current_content:
                        sections[current_section] = "\n".join(current_content)
                    
                    # Start new section
                    current_section = section_name
                    current_content = []
                    section_found = True
                    break
            
            if not section_found:
                current_content.append(line)
        
        # Save last section
        if current_content:
            sections[current_section] = "\n".join(current_content)
        
        return sections
    
    def extract_contact_info(self, text: str) -> Dict[str, Optional[str]]:
        """
        Extract contact information from resume text.
        
        Args:
            text: Resume text (usually header section)
            
        Returns:
            Dictionary with email, phone, linkedin, github
        """
        contact_info = {
            "email": None,
            "phone": None,
            "linkedin": None,
            "github": None,
            "location": None,
        }
        
        # Email pattern
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        email_match = re.search(email_pattern, text)
        if email_match:
            contact_info["email"] = email_match.group(0)
        
        # Phone pattern (various formats)
        phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        phone_match = re.search(phone_pattern, text)
        if phone_match:
            contact_info["phone"] = phone_match.group(0)
        
        # LinkedIn
        linkedin_pattern = r'linkedin\.com/in/[\w-]+'
        linkedin_match = re.search(linkedin_pattern, text, re.IGNORECASE)
        if linkedin_match:
            contact_info["linkedin"] = linkedin_match.group(0)
        
        # GitHub
        github_pattern = r'github\.com/[\w-]+'
        github_match = re.search(github_pattern, text, re.IGNORECASE)
        if github_match:
            contact_info["github"] = github_match.group(0)
        
        return contact_info
    
    def extract_name(self, text: str) -> Optional[str]:
        """
        Extract candidate name from resume text (heuristic-based).
        Usually the name is in the first few lines.
        
        Args:
            text: Resume text
            
        Returns:
            Candidate name or None
        """
        lines = text.split('\n')
        
        # Look in first 5 lines
        for line in lines[:5]:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Skip lines with emails, phones, or common headers
            if any(pattern in line.lower() for pattern in [
                '@', 'phone', 'email', 'linkedin', 'github',
                'resume', 'curriculum vitae', 'cv'
            ]):
                continue
            
            # If line is 2-4 words and title case, likely a name
            words = line.split()
            if 2 <= len(words) <= 4 and line.istitle():
                return line
        
        return None
