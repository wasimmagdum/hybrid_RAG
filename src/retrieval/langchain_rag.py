"""LangChain-based RAG retrieval system."""

import logging
from typing import List, Dict, Any
from pathlib import Path

from langchain_chroma import Chroma
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from src.retrieval.graph_retriever import GraphRetriever
from src.models.entities import QueryType
from config.settings import get_settings
from config.prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class HybridRAGRetriever:
    """
    LangChain-based hybrid RAG retriever combining vector and graph.
    """
    
    def __init__(self):
        """Initialize the hybrid RAG retriever."""
        self.settings = get_settings()
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.settings.embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize vector store retriever
        self._init_vector_retriever()
        
        # Initialize graph retriever
        self.graph_retriever = GraphRetriever()
        
        # Initialize LLM
        self._init_llm()
        
        # Build RAG chain
        self._build_rag_chain()
        
        logger.info("Hybrid RAG Retriever initialized")
    
    def _init_vector_retriever(self):
        """Initialize Chroma vector store retriever."""
        logger.info("Initializing Chroma vector store retriever...")
        
        self.vector_store = Chroma(
            persist_directory=str(self.settings.chroma_db_path),
            embedding_function=self.embeddings,
            collection_name="resumes"
        )
        
        # Create retriever with score threshold so off-domain queries return nothing
        # rather than irrelevant chunks.  threshold=0.02 excludes negative-cosine docs.
        self.vector_retriever = self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": self.settings.top_k_vector,
                "score_threshold": 0.02,
            }
        )
        
        logger.info("Vector retriever initialized")
    
    def _init_llm(self):
        """Initialize LLM for generation."""
        if self.settings.llm_provider == "openai":
            self.llm = ChatOpenAI(
                model=self.settings.model_name,
                temperature=self.settings.temperature,
                api_key=self.settings.openai_api_key
            )
        elif self.settings.llm_provider == "gemini":
            self.llm = ChatGoogleGenerativeAI(
                model=self.settings.model_name,
                temperature=self.settings.temperature,
                google_api_key=self.settings.google_api_key
            )
        else:  # ollama
            self.llm = ChatOllama(
                model=self.settings.model_name,
                temperature=self.settings.temperature,
                base_url="http://localhost:11434"
            )
        
        logger.info(f"LLM initialized: {self.settings.llm_provider}/{self.settings.model_name}")
    
    def _build_rag_chain(self):
        """Build per-mode RAG prompts and the LCEL vector chain."""

        # ── VECTOR prompt ────────────────────────────────────────────────
        # Context = semantic text chunks from ChromaDB.
        # The LLM's job: read prose excerpts and synthesise a qualitative answer.
        vector_human = """The following resume excerpts were retrieved via semantic similarity search.
Read them carefully and answer the question using only the information present.

Resume excerpts:
{context}

Question: {question}

Instructions:
- Extract relevant information from the excerpts above.
- Cite candidates by name with supporting details (skills, job titles, companies, years).
- Skill validation: if the question explicitly names a specific technology or tool (e.g. TensorFlow,
  React, Kubernetes), check whether it actually appears in each candidate's excerpts. If it does not
  appear, add "[skill] not found in resume excerpts" for that candidate. Do NOT present a candidate
  as matching a skill that is absent from their excerpts.
- Use bullet points when listing multiple candidates, ordered by relevance to the question.
- If the excerpts don't contain enough information to answer the question, say so clearly.

Answer:"""

        self.prompt_vector = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT.strip()),
            ("human", vector_human),
        ])

        # ── GRAPH prompt ─────────────────────────────────────────────────
        # Context = ranked structured candidate list from the knowledge graph.
        # The LLM's job: present the pre-ranked matches with explanation.
        graph_human = """The following candidates were retrieved from a knowledge graph using structured constraints
(skills, domains, companies, universities, certifications, experience level).
They are already ranked by match score — present them in that order.

Ranked candidate list:
{context}

Question: {question}

Instructions:
- IMPORTANT: If candidates appear in the list, present ALL of them — even partial matches are valid results.
  A "Match score" of less than 1.0 simply means not every constraint was satisfied; the candidate is still relevant.
- For each candidate, clearly state:
  • Which requested skills/constraints WERE matched (from "Matched skills" field).
  • Which requested skills/constraints were NOT found in the graph — label them explicitly as "not found in profile".
  • Other relevant details: current role, company, years of experience, education.
- Use one bullet point per candidate, ordered by match score (highest first).
- Do NOT refuse to present a candidate just because some constraints were unmatched.
- Only say "no candidates found" if the ranked list is completely empty.

Answer:"""

        self.prompt_graph = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT.strip()),
            ("human", graph_human),
        ])

        # ── HYBRID prompt ─────────────────────────────────────────────────
        # Context = two labelled sections:
        #   === KNOWLEDGE GRAPH RESULTS === — ranked structured list
        #   === VECTOR STORE RESULTS ===    — semantic prose excerpts
        # The LLM's job: use graph ranking for order, vector text for depth.
        hybrid_human = """You have two complementary sources of candidate information:

{context}

Question: {question}

Instructions:
- PRIMARY LIST: Use the KNOWLEDGE GRAPH RESULTS as the ranked list of candidates. Present ALL graph
  results including partial matches. For each, note which constraints were matched and which were
  "not found in graph profile".
- ENRICHMENT: Use the VECTOR STORE RESULTS to add qualitative detail to graph candidates — specific
  project descriptions, technologies mentioned in prose, and notable achievements.
- SECONDARY LIST: After the primary list, check if the VECTOR STORE RESULTS contain any candidates
  who do NOT appear in the graph results. If so, add a section titled
  "Additional candidates (semantic match only)" and list them, noting which explicitly requested
  skills or constraints are absent from their graph profile.
- Use bullet points, graph-matched results first ordered by match score.
- Only say "no candidates found" if BOTH sources returned empty results.

Answer:"""

        self.prompt_hybrid = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT.strip()),
            ("human", hybrid_human),
        ])

        # ── LCEL chain (vector-only path used by legacy retrieve_and_generate) ──
        self.rag_chain = (
            {
                "context": self.vector_retriever | self._format_docs,
                "question": RunnablePassthrough()
            }
            | self.prompt_vector
            | self.llm
        )

        logger.info("RAG chain built successfully (3 mode-specific prompts)")
    
    def _format_docs(self, docs: List[Document]) -> str:
        """Format retrieved documents for context."""
        formatted = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content
            metadata = doc.metadata
            
            formatted.append(
                f"[Candidate {i}] {metadata.get('candidate_name', 'Unknown')}\n"
                f"Section: {metadata.get('section', 'unknown')}\n"
                f"Content: {content}\n"
            )
        
        return "\n".join(formatted)
    
    def classify_query(self, query: str) -> QueryType:
        """
        Classify query type using LLM.
        
        Args:
            query: User query
            
        Returns:
            QueryType (VECTOR, GRAPH, or HYBRID)
        """
        classification_template = """Analyze this query and classify it:

Query: {query}

Classification:
- VECTOR: For semantic/descriptive queries (e.g., "find candidates with cloud experience")
- GRAPH: For structured queries with specific constraints (e.g., "candidates who worked at Google AND know Python")
- HYBRID: For complex queries needing both (e.g., "senior ML engineers with 5+ years at startups")

Return ONLY one word: VECTOR, GRAPH, or HYBRID"""

        prompt = ChatPromptTemplate.from_template(classification_template)
        chain = prompt | self.llm
        
        try:
            response = chain.invoke({"query": query})
            result = response.content.strip().upper()
            
            if "GRAPH" in result:
                return QueryType.GRAPH
            elif "HYBRID" in result:
                return QueryType.HYBRID
            else:
                return QueryType.VECTOR
        except:
            # Default to vector on error
            return QueryType.VECTOR
    
    def retrieve_and_generate(self, query: str) -> Dict[str, Any]:
        """
        Main retrieval and generation method.
        
        Args:
            query: User query
            
        Returns:
            Dict with response and metadata
        """
        logger.info(f"Processing query: {query}")
        
        # Classify query
        query_type = self.classify_query(query)
        logger.info(f"Query classified as: {query_type.value}")
        
        if query_type == QueryType.VECTOR:
            # Pure vector RAG
            response = self.rag_chain.invoke(query)
            
            return {
                "answer": response.content,
                "query_type": query_type.value,
                "source": "vector"
            }
        
        elif query_type == QueryType.GRAPH:
            # Graph-based retrieval
            graph_context = self._retrieve_from_graph(query)
            
            # Generate response with graph context
            prompt = self.prompt_graph.invoke({
                "context": graph_context,
                "question": query
            })
            response = self.llm.invoke(prompt)
            
            return {
                "answer": response.content,
                "query_type": query_type.value,
                "source": "graph"
            }
        
        else:  # HYBRID
            # Get both vector and graph results
            vector_docs = self.vector_retriever.invoke(query)
            vector_context = self._format_docs(vector_docs)
            
            graph_context = self._retrieve_from_graph(query)
            
            # Combined context
            combined_context = (
                f"=== KNOWLEDGE GRAPH RESULTS ===\n{graph_context}\n\n"
                f"=== VECTOR STORE RESULTS ===\n{vector_context}"
            )

            prompt = self.prompt_hybrid.invoke({
                "context": combined_context,
                "question": query
            })
            response = self.llm.invoke(prompt)
            
            return {
                "answer": response.content,
                "query_type": query_type.value,
                "source": "hybrid"
            }
    
    def _retrieve_from_graph(self, query: str) -> str:
        """
        Retrieve from the knowledge graph using multi-constraint ranked query.

        1. LLM extracts structured constraints (skills, domains, companies,
           universities, certifications, min_years, seniority, is_current).
        2. Calls find_candidates_ranked() which does AND intersection → scored
           union → edge-attribute filters → scored ranking.
        3. Returns a rich ranked summary string for the answer prompt.
        """
        extraction_template = """You are an HR analyst. Extract ALL search constraints from this query.

Query: {query}

Return ONLY valid JSON — no markdown, no explanation:
{{
    "skills": ["skill1", "skill2"],
    "domains": ["machine_learning"],
    "companies": ["company1"],
    "universities": ["university1"],
    "certifications": ["cert1"],
    "min_years_experience": null,
    "seniority": null,
    "is_current_only": false
}}

Rules:
- skills        : programming languages, frameworks, tools, cloud platforms, ML libraries
- domains       : generative_ai | machine_learning | cloud | data_engineering | frontend |
                  backend | devops | mobile | data_science | security
- companies     : employer / workplace names
- universities  : colleges, institutes, universities
- certifications: named professional certificates
- min_years_experience: integer if query says "X+ years" or "at least X years", else null
- seniority     : intern | junior | mid | senior | lead | principal
                  ONLY set when "senior/lead/principal/junior" is an EXPLICIT job title modifier
                  e.g. "Senior Data Scientist" → senior, "Lead Engineer" → lead.
                  DO NOT set when "senior" describes experience level alongside a years constraint:
                  "senior ML engineers with 4+ years" → seniority=null, min_years_experience=4
                  Let min_years_experience carry the experience signal in those cases.
- is_current_only: true only if query says "currently working", "active", "now at"
- Empty list [] if nothing found for that category
"""
        prompt = ChatPromptTemplate.from_template(extraction_template)
        chain  = prompt | self.llm

        try:
            import json, re as _re

            response = chain.invoke({"query": query})
            raw = response.content.strip()
            raw = _re.sub(r"^```[a-z]*\n?", "", raw, flags=_re.MULTILINE)
            raw = _re.sub(r"```$",           "", raw, flags=_re.MULTILINE).strip()

            try:
                ent = json.loads(raw)
            except json.JSONDecodeError:
                ent = {}

            skills         = [s.strip() for s in ent.get("skills", [])         if s and s.strip()]
            domains        = [d.strip() for d in ent.get("domains", [])        if d and d.strip()]
            companies      = [c.strip() for c in ent.get("companies", [])      if c and c.strip()]
            universities   = [u.strip() for u in ent.get("universities", [])   if u and u.strip()]
            certifications = [c.strip() for c in ent.get("certifications", []) if c and c.strip()]

            raw_years = ent.get("min_years_experience")
            min_years: float = None
            if raw_years is not None:
                try:
                    min_years = float(raw_years)
                except (TypeError, ValueError):
                    pass

            seniority      = ent.get("seniority") or None
            is_current     = bool(ent.get("is_current_only", False))

            logger.info(
                f"Graph constraints extracted — skills={skills}  domains={domains}  "
                f"companies={companies}  unis={universities}  certs={certifications}  "
                f"min_years={min_years}  seniority={seniority}  current={is_current}"
            )

            # ── Ranked multi-constraint graph query ───────────────────────
            results = self.graph_retriever.find_candidates_ranked(
                skills=skills or None,
                domains=domains or None,
                companies=companies or None,
                universities=universities or None,
                certifications=certifications or None,
                min_years_experience=min_years,
                seniority=seniority,
                is_current_only=is_current,
                top_k=8,
            )

            if results:
                # Rank header
                header = (
                    f"Graph search found {len(results)} candidate(s) "
                    f"matching: "
                    + ", ".join(filter(None, [
                        f"skills=[{', '.join(skills[:3])}]"   if skills   else "",
                        f"domains=[{', '.join(domains)}]"     if domains  else "",
                        f"companies=[{', '.join(companies)}]" if companies else "",
                        f"min {min_years}y exp"               if min_years else "",
                        f"seniority={seniority}"              if seniority else "",
                        "currently employed"                  if is_current else "",
                    ]))
                )
                body = "\n\n---\n".join(r.content for r in results)
                return f"{header}\n\n{body}"
            else:
                return "No graph matches found for the given constraints."

        except Exception as e:
            logger.error(f"Error in graph retrieval: {e}", exc_info=True)
            return "No graph matches found"
    
    def query_vector(self, query: str) -> Dict[str, Any]:
        """Query using vector store only — pure semantic search."""
        logger.info(f"[VECTOR] {query}")
        docs_with_scores = self.vector_store.similarity_search_with_relevance_scores(
            query,
            k=self.settings.top_k_vector,
            score_threshold=0.02,
        )
        docs = [d for d, _ in docs_with_scores]
        context = self._format_docs(docs)

        prompt = self.prompt_vector.invoke({"context": context, "question": query})
        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "query_type": "vector",
            "source": "vector",
            "retrieved_docs": [
                {
                    "candidate": d.metadata.get("candidate_name", ""),
                    "section":   d.metadata.get("section", ""),
                    "snippet":   d.page_content[:200],
                    "score":     round(score, 4),
                }
                for d, score in docs_with_scores
            ],
            "graph_context": None,
        }

    def query_graph(self, query: str) -> Dict[str, Any]:
        """Query using knowledge graph only — structured entity lookup."""
        logger.info(f"[GRAPH] {query}")
        graph_context = self._retrieve_from_graph(query)

        prompt = self.prompt_graph.invoke({"context": graph_context, "question": query})
        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "query_type": "graph",
            "source": "graph",
            "retrieved_docs": [],
            "graph_context": graph_context,
        }

    def query_hybrid(self, query: str) -> Dict[str, Any]:
        """Query using both vector and graph — best of both worlds."""
        logger.info(f"[HYBRID] {query}")
        docs_with_scores = self.vector_store.similarity_search_with_relevance_scores(
            query,
            k=self.settings.top_k_vector,
            score_threshold=0.02,
        )
        docs = [d for d, _ in docs_with_scores]
        vector_context = self._format_docs(docs)
        graph_context = self._retrieve_from_graph(query)

        combined = (
            f"=== KNOWLEDGE GRAPH RESULTS ===\n{graph_context}\n\n"
            f"=== VECTOR STORE RESULTS ===\n{vector_context}"
        )

        prompt = self.prompt_hybrid.invoke({"context": combined, "question": query})
        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "query_type": "hybrid",
            "source": "hybrid",
            "retrieved_docs": [
                {
                    "candidate": d.metadata.get("candidate_name", ""),
                    "section":   d.metadata.get("section", ""),
                    "snippet":   d.page_content[:200],
                    "score":     round(score, 4),
                }
                for d, score in docs_with_scores
            ],
            "graph_context": graph_context,
        }

    def chat(self, query: str, chat_history: List[Dict[str, str]] = None) -> str:
        """
        Chat with conversation history.
        
        Args:
            query: Current query
            chat_history: Previous messages
            
        Returns:
            Response string
        """
        if chat_history is None:
            chat_history = []
        
        # Add history to prompt
        history_text = ""
        for msg in chat_history[-4:]:  # Last 4 messages
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history_text += f"{role}: {content}\n"
        
        # Augment query with history
        augmented_query = f"Conversation history:\n{history_text}\n\nCurrent question: {query}"
        
        result = self.retrieve_and_generate(augmented_query)
        return result["answer"]
