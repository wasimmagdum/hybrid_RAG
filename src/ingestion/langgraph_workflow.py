"""LangGraph-based ingestion workflow.

Changes vs previous version:
  • DoclingParser used when settings.pdf_parser == "docling"
  • section_labels and extra_sections passed through state → TextProcessor
  • Vector + Graph ingestion run in PARALLEL via ThreadPoolExecutor
  • languages field in Candidate supported throughout
"""

import hashlib
import logging
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TypedDict, List, Optional
from datetime import datetime

from langgraph.graph import StateGraph, END

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.text_processor import TextProcessor
from src.ingestion.vector_ingestor import VectorIngestor
from src.ingestion.graph_ingestor import GraphIngestor
from src.utils.llm_entity_extractor import LLMEntityExtractor
from src.models.entities import Candidate
from config.settings import get_settings

# Configure logging to console when run as a script
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


class IngestionState(TypedDict):
    """State for the ingestion workflow."""
    pdf_path:         str
    candidate_id:     str
    raw_text:         str
    sections:         dict   # {canonical_type: text}
    section_labels:   dict   # {canonical_type: original_heading}
    extra_sections:   dict   # {canonical_type: text} for "other" sections
    candidate_name:   str
    contact_info:     dict
    extracted_entities: dict
    candidate:        Optional[Candidate]
    chunks:           list
    vector_ingested:  bool
    graph_ingested:   bool
    error:            str


class IngestionWorkflow:
    """LangGraph workflow for resume ingestion."""

    def __init__(self):
        logger.info("Initializing LangGraph ingestion workflow")
        self.settings = get_settings()

        # Choose parser based on settings
        if self.settings.pdf_parser == "docling":
            try:
                from src.ingestion.docling_parser import DoclingParser
                self.pdf_parser = DoclingParser()
                logger.info("Using DoclingParser")
            except Exception as e:
                logger.warning(f"DoclingParser unavailable ({e}), falling back to PDFParser")
                self.pdf_parser = PDFParser()
        else:
            self.pdf_parser = PDFParser()
            logger.info("Using PDFParser (pdfplumber)")

        self.text_processor    = TextProcessor()
        self.entity_extractor  = LLMEntityExtractor()
        self.vector_ingestor   = VectorIngestor()
        self.graph_ingestor    = GraphIngestor()
        self.workflow          = self._build_workflow()
        logger.info("Workflow initialized successfully")

    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(IngestionState)
        workflow.add_node("parse_pdf",         self._parse_pdf_node)
        workflow.add_node("extract_entities",  self._extract_entities_node)
        workflow.add_node("build_candidate",   self._build_candidate_node)
        workflow.add_node("create_chunks",     self._create_chunks_node)
        workflow.add_node("parallel_ingest",   self._parallel_ingest_node)  # ← runs vector+graph concurrently
        workflow.add_node("finalize",          self._finalize_node)

        workflow.set_entry_point("parse_pdf")
        workflow.add_edge("parse_pdf",        "extract_entities")
        workflow.add_edge("extract_entities", "build_candidate")
        workflow.add_edge("build_candidate",  "create_chunks")
        workflow.add_edge("create_chunks",    "parallel_ingest")
        workflow.add_edge("parallel_ingest",  "finalize")
        workflow.add_edge("finalize",         END)
        return workflow.compile()
    
    def _parse_pdf_node(self, state: IngestionState) -> IngestionState:
        """Parse PDF → raw_text, sections, section_labels, extra_sections."""
        logger.info(f"Parsing PDF: {state['pdf_path']}")
        try:
            pdf_path  = Path(state['pdf_path'])
            parsed    = self.pdf_parser.parse_pdf(pdf_path)

            state['raw_text']  = parsed['raw_text']
            state['sections']  = parsed.get('sections', {})
            state['section_labels'] = parsed.get('section_labels', {})

            # Sections that don't map to any structured model → pass to chunker as-is
            STRUCTURED = {"summary", "work_experience", "education", "skills",
                          "projects", "certifications", "awards", "languages"}
            state['extra_sections'] = {
                k: v for k, v in state['sections'].items() if k not in STRUCTURED
            }

            candidate_name = self.pdf_parser.extract_name(parsed['raw_text'])
            if not candidate_name:
                candidate_name = pdf_path.stem.replace('_', ' ').title()

            state['candidate_name'] = candidate_name
            state['contact_info']   = self.pdf_parser.extract_contact_info(parsed['raw_text'])

            file_bytes = pdf_path.read_bytes()
            state['candidate_id'] = hashlib.md5(file_bytes).hexdigest()

            parser_used = parsed.get('metadata', {}).get('parser', 'unknown')
            logger.info(f"✓ Parsed PDF ({parser_used}) for: {candidate_name}  "
                        f"sections={list(state['sections'].keys())}")
        except Exception as e:
            logger.error(f"Error parsing PDF: {e}", exc_info=True)
            state['error'] = str(e)
        return state
    
    def _extract_entities_node(self, state: IngestionState) -> IngestionState:
        """Extract entities using LLM structured output."""
        logger.info("Extracting entities with LLM …")
        try:
            entities = self.entity_extractor.extract_entities(state['raw_text'])
            converted = self.entity_extractor.convert_to_models(entities)

            state['extracted_entities'] = {
                'name':    entities.name,
                'title':   entities.title,
                'email':   entities.email or state.get('contact_info', {}).get('email'),
                'phone':   entities.phone or state.get('contact_info', {}).get('phone'),
                'location': entities.location or state.get('contact_info', {}).get('location'),
                'linkedin': entities.linkedin or state.get('contact_info', {}).get('linkedin'),
                'github':  entities.github or state.get('contact_info', {}).get('github'),
                'date_of_birth':          entities.date_of_birth,
                'stated_years_experience': entities.stated_years_experience,
                **converted,
            }
            logger.info(f"✓ Extracted: {len(converted.get('skills', []))} skills, "
                        f"{len(converted.get('work_experience', []))} jobs, "
                        f"{len(converted.get('certifications', []))} certs, "
                        f"{len(converted.get('languages', []))} languages")
        except Exception as e:
            logger.error(f"Error extracting entities: {e}", exc_info=True)
            state['error'] = str(e)
            state['extracted_entities'] = {
                'name': state.get('candidate_name', 'Unknown'),
                'email': state.get('contact_info', {}).get('email'),
                'skills': [], 'education': [], 'work_experience': [],
                'projects': [], 'certifications': [], 'awards': [], 'languages': [],
            }
        return state
    
    def _build_candidate_node(self, state: IngestionState) -> IngestionState:
        """Build Candidate object with all derived fields."""
        logger.info("Building candidate profile …")
        try:
            if not state.get('extracted_entities'):
                state['error'] = "Entity extraction failed"
                return state

            ent = state['extracted_entities']

            candidate = Candidate(
                id=state['candidate_id'],
                name=ent.get('name', state['candidate_name']),
                title=ent.get('title'),
                email=ent.get('email'),
                phone=ent.get('phone'),
                location=ent.get('location'),
                linkedin=ent.get('linkedin'),
                linkedin_url=ent.get('linkedin'),
                github=ent.get('github'),
                github_url=ent.get('github'),
                date_of_birth=ent.get('date_of_birth'),
                summary=ent.get('summary'),
                education=ent.get('education', []),
                work_experience=ent.get('work_experience', []),
                skills=ent.get('skills', []),
                projects=ent.get('projects', []),
                certifications=ent.get('certifications', []),
                awards=ent.get('awards', []),
                languages=ent.get('languages', []),
                total_years_experience_stated=self._parse_stated_experience(
                    ent.get('stated_years_experience')
                ),
                resume_file=Path(state['pdf_path']).name,
                raw_text=state['raw_text'],
                ingestion_date=datetime.now().isoformat(),
            )
            candidate.enrich_derived_fields()

            if candidate.total_years_experience_stated and candidate.total_years_experience:
                if abs(candidate.total_years_experience_stated - candidate.total_years_experience) > 0.5:
                    logger.warning(
                        f"Experience mismatch for {candidate.name}: "
                        f"stated={candidate.total_years_experience_stated}y  "
                        f"calculated={candidate.total_years_experience}y"
                    )

            state['candidate'] = candidate
            logger.info(
                f"✓ Built profile: {candidate.name}  "
                f"exp={candidate.total_years_experience}y  "
                f"skills={len(candidate.skills)}  "
                f"certs={len(candidate.certifications)}  "
                f"langs={len(candidate.languages)}"
            )
        except Exception as e:
            logger.error(f"Error building candidate: {e}", exc_info=True)
            state['error'] = str(e)
        return state
    
    def _parse_stated_experience(self, stated_exp: Optional[str]) -> Optional[float]:
        """Parse stated experience like '4+ years', '5 years' to float."""
        if not stated_exp:
            return None
        
        try:
            import re
            # Extract first number found
            match = re.search(r'(\d+\.?\d*)', stated_exp)
            if match:
                return float(match.group(1))
        except Exception as e:
            logger.debug(f"Could not parse stated experience '{stated_exp}': {e}")
        
        return None
    
    def _create_chunks_node(self, state: IngestionState) -> IngestionState:
        """Create section-aware chunks from the structured Candidate object."""
        logger.info("Creating text chunks …")
        try:
            candidate = state.get('candidate')
            if not candidate:
                state['chunks'] = []
                state['error'] = "Candidate not built"
                return state

            chunks = self.text_processor.chunk_candidate(
                candidate,
                extra_sections=state.get('extra_sections', {}),
                section_labels=state.get('section_labels', {}),
            )
            state['chunks'] = chunks
            logger.info(f"✓ Created {len(chunks)} chunks")
        except Exception as e:
            logger.error(f"Error creating chunks: {e}", exc_info=True)
            state['error'] = str(e)
            state['chunks'] = []
        return state

    def _parallel_ingest_node(self, state: IngestionState) -> IngestionState:
        """Run vector and graph ingestion in parallel using ThreadPoolExecutor."""
        logger.info("Parallel ingest: vector + graph …")
        candidate = state.get('candidate')
        chunks    = state.get('chunks', [])

        def _do_vector():
            if not chunks:
                logger.warning("No chunks to ingest into vector store")
                return False
            self.vector_ingestor.ingest_chunks(chunks)
            logger.info(f"✓ Vector store: ingested {len(chunks)} chunks")
            return True

        def _do_graph():
            if not candidate:
                logger.warning("No candidate to ingest into graph")
                return False
            self.graph_ingestor.ingest_candidate(candidate)
            logger.info(f"✓ Graph store: ingested candidate {candidate.name}")
            return True

        vector_ok = graph_ok = False
        errors = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {
                pool.submit(_do_vector): "vector",
                pool.submit(_do_graph): "graph",
            }
            for fut in as_completed(futures):
                label = futures[fut]
                try:
                    result = fut.result()
                    if label == "vector":
                        vector_ok = result
                    else:
                        graph_ok = result
                except Exception as e:
                    logger.error(f"{label} ingestion failed: {type(e).__name__}: {e}", exc_info=True)
                    errors.append(f"{label}: {type(e).__name__}: {e}")

        state['vector_ingested'] = vector_ok
        state['graph_ingested']  = graph_ok
        if errors:
            state['error'] = "; ".join(errors)
        return state

    def _finalize_node(self, state: IngestionState) -> IngestionState:
        """Finalize ingestion."""
        if state.get('vector_ingested') and state.get('graph_ingested'):
            logger.info(f"✅ Successfully ingested resume for: {state['candidate_name']}")
        else:
            logger.warning(f"⚠ Partial ingestion for: {state['candidate_name']}")
        
        return state
    
    def ingest_resume(self, pdf_path: Path) -> Candidate:
        """
        Ingest a single resume using the LangGraph workflow.
        
        Args:
            pdf_path: Path to PDF resume
            
        Returns:
            Candidate object
        """
        logger.info(f"Starting ingestion workflow for: {pdf_path.name}")

        # Stable candidate ID based on file content hash
        file_bytes = pdf_path.read_bytes()
        candidate_id = hashlib.md5(file_bytes).hexdigest()

        # Duplicate detection: delete existing data for this file before re-ingesting
        existing = self.vector_ingestor.collection.get(where={"candidate_id": candidate_id})
        if existing and existing.get("ids"):
            logger.info(f"Duplicate detected ({candidate_id[:8]}…) — removing old data before re-ingestion")
            self.vector_ingestor.delete_by_resume_id(candidate_id)
            # Remove old candidate node from graph
            if candidate_id in self.graph_ingestor.graph:
                self.graph_ingestor.graph.remove_node(candidate_id)
                self.graph_ingestor._save()

        # Initial state
        initial_state: IngestionState = {
            'pdf_path': str(pdf_path),
            'candidate_id': '',
            'raw_text': '',
            'sections': {},
            'section_labels': {},
            'extra_sections': {},
            'candidate_name': '',
            'contact_info': {},
            'extracted_entities': {},
            'candidate': None,
            'chunks': [],
            'vector_ingested': False,
            'graph_ingested': False,
            'error': ''
        }
        
        # Run the workflow
        final_state = self.workflow.invoke(initial_state)
        
        if final_state.get('error'):
            raise Exception(f"Ingestion failed: {final_state['error']}")
        
        return final_state['candidate']

    def ingest_pdf_bytes(self, pdf_bytes: bytes, filename: str) -> Candidate:
        """
        Ingest a resume from raw bytes (e.g. a Streamlit UploadedFile).
        Saves to a temp file, then runs the normal workflow.
        """
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = Path(tmp.name)
        try:
            # Rename temp file so the parser sees the original filename
            named_path = tmp_path.parent / filename
            tmp_path.rename(named_path)
            return self.ingest_resume(named_path)
        finally:
            if named_path.exists():
                named_path.unlink(missing_ok=True)

    def ingest_directory(self, directory: Path) -> List[Candidate]:
        """
        Ingest all PDFs from a directory.
        
        Args:
            directory: Directory containing PDFs
            
        Returns:
            List of Candidate objects
        """
        directory = Path(directory)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        pdf_files = list(directory.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in: {directory}")
            return []
        
        logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        candidates = []
        successful = 0
        failed = 0
        
        for pdf_file in pdf_files:
            try:
                candidate = self.ingest_resume(pdf_file)
                candidates.append(candidate)
                successful += 1
            except Exception as e:
                logger.error(f"Failed to process {pdf_file.name}: {e}")
                failed += 1
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Ingestion Complete!")
        logger.info(f"Successful: {successful}")
        logger.info(f"Failed: {failed}")
        logger.info(f"Total: {len(pdf_files)}")
        logger.info(f"{'='*60}\n")
        
        # Print statistics
        self._print_statistics()
        
        return candidates
    
    def _print_statistics(self):
        """Print ingestion statistics."""
        logger.info("\n" + "="*60)
        logger.info("INGESTION STATISTICS")
        logger.info("="*60)
        
        # Vector store stats
        vector_stats = self.vector_ingestor.get_collection_stats()
        logger.info(f"\nVector Store:")
        logger.info(f"  Total Chunks: {vector_stats['total_chunks']}")
        logger.info(f"  Embedding Dimension: {vector_stats['embedding_dimension']}")
        
        # Knowledge graph stats
        graph_stats = self.graph_ingestor.get_stats()
        node_counts = graph_stats.get('nodes', {})
        edge_counts = graph_stats.get('edges', {})
        logger.info(f"\nKnowledge Graph:")
        logger.info(f"  Total Nodes: {sum(node_counts.values())}")
        logger.info(f"  Total Edges: {sum(edge_counts.values())}")
        logger.info(f"  Nodes by Type:")
        for node_type, count in node_counts.items():
            logger.info(f"    {node_type}: {count}")
        logger.info(f"  Edges by Type:")
        for edge_type, count in edge_counts.items():
            logger.info(f"    {edge_type}: {count}")
        
        logger.info("="*60 + "\n")


def main():
    """Main entry point for ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Ingest resumes using LangGraph workflow"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to PDF file or directory containing PDF resumes"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset vector and graph stores before ingestion"
    )
    
    args = parser.parse_args()
    
    # Initialize workflow
    workflow = IngestionWorkflow()
    
    # Reset if requested
    if args.reset:
        logger.warning("Resetting all stores...")
        workflow.vector_ingestor.reset_collection()
        workflow.graph_ingestor.graph.clear()
        workflow.graph_ingestor.save_graph()
    
    # Process input
    input_path = Path(args.input)
    
    if input_path.is_file():
        if input_path.suffix.lower() == '.pdf':
            workflow.ingest_resume(input_path)
        else:
            logger.error("Input file must be a PDF")
    elif input_path.is_dir():
        workflow.ingest_directory(input_path)
    else:
        logger.error(f"Invalid input path: {input_path}")


if __name__ == "__main__":
    main()
