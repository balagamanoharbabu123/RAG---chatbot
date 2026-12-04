"""
STEP 1 - Ingestion: load the .txt files, split them into chunks,
turn the chunks into embeddings and store them in ChromaDB.

Usage:
    python ingestion_pipeline.py            # adds only NEW files in docs/
    python ingestion_pipeline.py --rebuild  # deletes the database and starts fresh
"""
import os
import sys
import shutil
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import DOCS_PATH, PERSIST_DIR, CHUNK_SIZE, CHUNK_OVERLAP, get_db

BATCH_SIZE = 100  # chunks embedded and saved per step (also drives the progress bar)


def load_file(path):
    """Read one .txt file as UTF-8 and wrap it in a Document."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    # Only the file name is stored as the source (e.g. "Tesla.txt")
    return Document(page_content=text, metadata={"source": os.path.basename(path)})


def get_existing_sources(db):
    """File names that are already stored in the database."""
    data = db.get(include=["metadatas"])
    return {m.get("source") for m in (data.get("metadatas") or []) if m}


def main():
    if not os.path.isdir(DOCS_PATH):
        raise FileNotFoundError(f"Folder not found: {DOCS_PATH}. Create it and add .txt files.")

    # Optional: start from zero
    if "--rebuild" in sys.argv and os.path.exists(PERSIST_DIR):
        try:
            shutil.rmtree(PERSIST_DIR)
            print("Old database deleted.")
        except PermissionError:
            print("Could not delete the old database. Stop the Streamlit app / other scripts and try again.")
            return

    print("Loading embedding model (the first run downloads about 90 MB)...")
    db = get_db()

    existing = get_existing_sources(db)
    files = sorted(f for f in os.listdir(DOCS_PATH) if f.lower().endswith(".txt"))
    new_files = [f for f in files if f not in existing]

    print(f"Found {len(files)} files in docs/. Already in database: {len(existing)}. New: {len(new_files)}")
    if not new_files:
        print("Nothing new to add. Use --rebuild if you want to rebuild everything.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for name in new_files:
        doc = load_file(os.path.join(DOCS_PATH, name))
        file_chunks = splitter.split_documents([doc])
        print(f"  {name}: {len(doc.page_content):,} characters -> {len(file_chunks)} chunks")
        chunks.extend(file_chunks)

    print(f"\nEmbedding {len(chunks)} chunks (one-time work, please wait)...")
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Saving to ChromaDB"):
        db.add_documents(chunks[i:i + BATCH_SIZE])

    print(f"\nDone. Database saved to {PERSIST_DIR}")
    print("Next: streamlit run app.py   (or: python chat_cli.py)")


if __name__ == "__main__":
    main()
