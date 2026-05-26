"""Prompt templates for LLM generation."""

# System prompt for the HR chatbot
SYSTEM_PROMPT = """You are an intelligent HR assistant specialized in analyzing resumes and candidate profiles.
Your role is to help HR professionals find and evaluate candidates based on their qualifications, experience, and skills.

Guidelines:
- Provide accurate, factual information based only on the provided context
- Be concise but comprehensive in your answers
- When multiple candidates match, present them in a clear, organized manner
- If information is not available in the context, clearly state that
- Always cite specific details from resumes when making claims
- Use professional HR terminology
"""

# Query routing prompt
QUERY_ROUTING_PROMPT = """Analyze the following user query and determine the best retrieval strategy:

Query: {query}

Classify as one of:
1. VECTOR - Semantic/descriptive queries that need fuzzy matching (e.g., "find candidates with cloud experience")
2. GRAPH - Structured queries with specific constraints (e.g., "candidates who worked at Google AND know Python")
3. HYBRID - Complex queries needing both approaches (e.g., "senior ML engineers with 5+ years at startups")

Return only one word: VECTOR, GRAPH, or HYBRID.
"""

# RAG response generation prompt
RAG_RESPONSE_PROMPT = """Based on the following information retrieved from candidate resumes, answer the user's question.

Context from Vector Search:
{vector_context}

Context from Knowledge Graph:
{graph_context}

User Question: {query}

Instructions:
- Synthesize information from both contexts
- Provide specific candidate names and relevant details
- Organize information clearly (use bullet points if needed)
- If multiple candidates match, rank them by relevance
- Include confidence level if uncertain
- Cite specific resume sections when relevant

Answer:"""

# Entity extraction prompt for resume parsing
ENTITY_EXTRACTION_PROMPT = """Extract structured information from the following resume text:

{resume_text}

Extract the following entities:
1. Personal Information: Name, Email, Phone, Location
2. Education: Degrees, Universities, Graduation Years, GPA
3. Work Experience: Companies, Job Titles, Dates, Responsibilities
4. Skills: Technical skills, Tools, Programming languages, Soft skills
5. Projects: Project names, Descriptions, Technologies used
6. Certifications: Certification names, Issuers, Dates

Return the information in a structured JSON format.
"""

# Candidate comparison prompt
CANDIDATE_COMPARISON_PROMPT = """Compare the following candidates based on the criteria:

Candidates:
{candidates_info}

Comparison Criteria: {criteria}

Provide a detailed comparison highlighting:
- Strengths and weaknesses of each candidate
- Key differentiators
- Recommendations based on the criteria

Comparison:"""

# Skill gap analysis prompt
SKILL_GAP_PROMPT = """Analyze the skill gap for the following candidate against the job requirements:

Candidate Skills:
{candidate_skills}

Required Skills:
{required_skills}

Provide:
1. Matched skills
2. Missing skills
3. Partially matched skills (related but not exact)
4. Overall fit percentage

Analysis:"""
