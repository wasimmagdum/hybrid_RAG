"""
Main ingestion script using LangGraph workflow.
Simplified version - just a wrapper around LangGraph workflow.
"""

import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.ingestion.langgraph_workflow import IngestionWorkflow

# Just import and use the workflow
if __name__ == "__main__":
    from src.ingestion.langgraph_workflow import main
    main()
