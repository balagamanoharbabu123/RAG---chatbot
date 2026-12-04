"""
Shared settings for the whole project.
Change the models, chunk size or folders here and every file follows.
"""
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

# Paths are built from this file's location, so scripts work from any folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_PATH = os.path.join(BASE_DIR, "docs")
PERSIST_DIR = os.path.join(BASE_DIR, "db", "chroma_db")

# Chunking settings (used by ingestion_pipeline.py)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# The SAME embedding model must be used for storing chunks and for searching
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings():
    """Free local embeddings (HuggingFace). No API key needed."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def get_llm(temperature=0):
    """Groq chat model. Reads GROQ_API_KEY from .env automatically."""
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=temperature,
    )


def get_db():
    """Open (or create) the Chroma vector database."""
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
    )
