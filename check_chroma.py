"""Quick ChromaDB state check."""
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import sys
sys.path.insert(0, ".")

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from collections import Counter
from config.settings import get_settings

s = get_settings()
emb = HuggingFaceEmbeddings(
    model_name=s.embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vs = Chroma(
    persist_directory=str(s.chroma_db_path),
    embedding_function=emb,
    collection_name="resumes",
)
raw = vs._collection.get(include=["metadatas"])
metas = raw["metadatas"]

by_cand    = Counter(m.get("candidate_name", "?") for m in metas)
by_section = Counter(m.get("section", "?")        for m in metas)

print(f"Total chunks: {len(metas)}\n")
print("Per candidate:")
for name, cnt in sorted(by_cand.items(), key=lambda x: -x[1]):
    print(f"  {cnt:3d}  {name}")

print("\nPer section:")
for sec, cnt in sorted(by_section.items(), key=lambda x: -x[1]):
    print(f"  {cnt:3d}  {sec}")
