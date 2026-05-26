"""Setup script for Hybrid RAG project."""

import subprocess
import sys
from pathlib import Path


def run_command(command, description):
    """Run a shell command and handle errors."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        print(result.stdout)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error: {e}")
        print(e.stderr)
        return False


def main():
    """Main setup function."""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║         Hybrid RAG - Resume Analysis System              ║
    ║                    Setup Script                          ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    project_root = Path(__file__).parent
    
    # Check Python version
    print(f"\nPython version: {sys.version}")
    if sys.version_info < (3, 10):
        print("⚠ Warning: Python 3.10+ recommended")
    
    # Create directories
    print("\n[1/5] Creating directories...")
    directories = [
        "data/raw_resumes",
        "data/processed",
        "storage/chroma_db",
        "storage/graph_db",
        "logs"
    ]
    
    for dir_path in directories:
        full_path = project_root / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ Created: {dir_path}")
    
    # Install dependencies
    print("\n[2/5] Installing dependencies...")
    if not run_command(
        f"{sys.executable} -m pip install --upgrade pip",
        "Upgrading pip"
    ):
        print("⚠ Warning: Could not upgrade pip")
    
    if not run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing Python packages"
    ):
        print("✗ Failed to install dependencies")
        return
    
    # Download spaCy model
    print("\n[3/5] Downloading spaCy model...")
    run_command(
        f"{sys.executable} -m spacy download en_core_web_sm",
        "Downloading spaCy English model"
    )
    
    # Create .env file if it doesn't exist
    print("\n[4/5] Setting up environment...")
    env_file = project_root / ".env"
    env_example = project_root / ".env.example"
    
    if not env_file.exists() and env_example.exists():
        import shutil
        shutil.copy(env_example, env_file)
        print(f"  ✓ Created .env file from template")
        print(f"  ℹ Edit .env file to configure your settings")
    else:
        print(f"  ℹ .env file already exists")
    
    # Verify installation
    print("\n[5/5] Verifying installation...")
    try:
        import chromadb
        import spacy
        import streamlit
        import networkx
        from sentence_transformers import SentenceTransformer
        
        print("  ✓ All required packages installed")
        
        # Try loading spaCy model
        try:
            nlp = spacy.load("en_core_web_sm")
            print("  ✓ spaCy model loaded successfully")
        except:
            print("  ⚠ spaCy model not found. Run: python -m spacy download en_core_web_sm")
        
    except ImportError as e:
        print(f"  ✗ Missing package: {e}")
        return
    
    # Summary
    print(f"\n{'='*60}")
    print("SETUP COMPLETE!")
    print(f"{'='*60}")
    print("\nNext steps:")
    print("  1. Place resume PDFs in: data/raw_resumes/")
    print("  2. Run ingestion: python -m src.ingestion.main --input data/raw_resumes")
    print("  3. Start chatbot: streamlit run app/streamlit_app.py")
    print("\nFor detailed instructions, see: QUICKSTART.md")
    print()


if __name__ == "__main__":
    main()
