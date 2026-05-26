# Hybrid RAG for Resume Analysis

A Proof-of-Concept system combining Vector Store and Knowledge Graph for intelligent resume analysis and HR chatbot interactions.

Built with **LangChain + LangGraph** for production-ready RAG architecture.

## ✨ Key Features

- **Dual Ingestion Pipeline**: Process resumes into both vector embeddings and structured knowledge graphs
- **LLM-Driven Entity Extraction**: Automatic discovery of skills, experience, education (no hardcoded patterns!)
- **Hybrid Retrieval**: Combine semantic search with structured queries for optimal results
- **Interactive Chatbot**: Natural language interface for querying candidate information
- **Visual Workflows**: LangGraph-based orchestration with state management
- **Production-Ready**: LangChain LCEL chains with built-in optimizations
- **Local-First**: Runs entirely locally with Ollama or use OpenAI API

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed system design.

## Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your settings
# Configure LLM provider (Ollama or OpenAI)
```

**For Ollama (Local):**
```bash
# Install Ollama from https://ollama.ai
ollama pull llama3

# In .env:
# LLM_PROVIDER=ollama
# MODEL_NAME=llama3
```

**For OpenAI (Cloud):**
```bash
# In .env:
# LLM_PROVIDER=openai
# MODEL_NAME=gpt-3.5-turbo
# OPENAI_API_KEY=your-key-here
```

### 3. Prepare Data

Place resume PDFs in `data/raw_resumes/` directory.

### 4. Run Ingestion

```bash
python -m src.ingestion.langgraph_workflow --input data/raw_resumes/
```

Or for a single file:
```bash
python -m src.ingestion.main
```

### 5. Start Chatbot

```bash
streamlit run app/streamlit_app.py
```

## Project Structure

```
HybridRAG/
├── config/              # Configuration and settings
│   ├── settings.py      # Pydantic settings
│   └── prompts.py       # System prompts
├── data/                # Resume data
│   └── raw_resumes/     # Input PDF resumes
├── src/                 # Core implementation
│   ├── ingestion/       # LangGraph ingestion workflows
│   │   ├── langgraph_workflow.py  # Main workflow
│   │   ├── pdf_parser.py          # PDF parsing
│   │   ├── text_processor.py      # Text chunking
│   │   ├── vector_ingestor.py     # ChromaDB ingestion
│   │   └── graph_ingestor.py      # NetworkX ingestion
│   ├── retrieval/       # Hybrid retrieval system
│   │   ├── langchain_rag.py       # LangChain RAG chains
│   │   └── graph_retriever.py     # Graph queries
│   ├── utils/           # Utility functions
│   │   ├── llm_entity_extractor.py  # LLM-driven extraction
│   │   └── embeddings.py            # Embedding utilities
│   └── models/          # Data models
│       ├── entities.py             # Pydantic models
│       └── graph_schema.py         # Graph schema
├── storage/             # Persistent storage
│   ├── chroma_db/       # Vector database
│   └── graph_db/        # Knowledge graph (pickle)
├── app/                 # Streamlit UI
│   └── streamlit_app.py
└── tests/               # Tests
```

## Usage Examples

### Semantic Query
```
"Find candidates with cloud architecture experience"
```

### Structured Query
```
"Show candidates who have Python and worked at Google"
```

### Hybrid Query
```
"Find senior ML engineers with 5+ years experience who contributed to open source"
```

## Technology Stack

### Core Framework
- **LangChain**: RAG orchestration and retrieval chains
- **LangGraph**: Visual workflow management
- **LangChain LCEL**: Expression language for chain composition

### Data Stores
- **Vector Store**: ChromaDB (persistent local storage)
- **Graph Database**: NetworkX (in-memory with pickle persistence)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)

### LLM & Generation
- **LLM**: Ollama (local) or OpenAI (cloud)
- **Structured Output**: Pydantic models for entity extraction
- **Prompting**: ChatPromptTemplate for consistent results

### UI & Deployment
- **UI**: Streamlit
- **Configuration**: Pydantic Settings
- **Logging**: Python standard library

## Development

### Run Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/ app/ tests/
```

### Linting
```bash
pylint src/ app/
```

## License

MIT License - See LICENSE file for details
