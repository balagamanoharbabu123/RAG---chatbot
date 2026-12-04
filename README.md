# RAG Chatbot with HuggingFace Embeddings and Groq

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your own documents. It finds the most relevant parts of the documents first, then lets a large language model write the answer using only that information, and shows which files the answer came from.

The project uses **free, local HuggingFace embeddings** to search the documents and the **Groq API** (`openai/gpt-oss-120b`) to generate answers, with a **Streamlit** chat interface.

## Features

- Chat interface built with Streamlit, with answers streamed word by word
- **Source files and retrieved chunks** shown under every answer
- **Conversation memory**: follow-up questions like "What about its revenue?" are rewritten into complete questions before searching
- **Smart search (optional)**: multi-query retrieval with Reciprocal Rank Fusion (RRF) for better coverage
- **Incremental ingestion**: adding a new document only processes the new file
- Terminal chat version and small scripts for learning each RAG concept

## How it works

```
Documents (.txt)
      |
      v
Split into chunks  ->  HuggingFace embeddings  ->  ChromaDB (vector database)
                                                          |
User question -> rewrite using chat history -> search ----+
                                                          |
                                          most similar chunks
                                                          |
                                                          v
                                          Groq LLM writes the answer
                                          using only those chunks
```

1. **Ingestion (run once):** each document is split into chunks of about 1000 characters (150 overlap) with `RecursiveCharacterTextSplitter`. Every chunk is converted to numbers (an embedding) with `all-MiniLM-L6-v2` and stored in ChromaDB.
2. **Rewrite:** a follow-up question is turned into a standalone question using the last few messages of the chat.
3. **Retrieve:** the question is embedded and the most similar chunks are found. With Smart search on, Groq writes 3 variations of the question, each is searched, and RRF merges the results (score = sum of `1 / (60 + position)`).
4. **Generate:** Groq answers using only the retrieved chunks. If the answer is not in the documents, it says so.

## Tech stack

| Part | Tool |
|---|---|
| Language | Python 3.12 |
| Framework | LangChain |
| Vector database | ChromaDB |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (runs locally, free) |
| LLM | Groq `openai/gpt-oss-120b` |
| Interface | Streamlit |

Groq provides chat models but not embedding models, so HuggingFace creates the embeddings and Groq writes the answers.

## Project structure

```
RAG_chatbot/
├── docs/                                  Source documents (Google, Microsoft, Nvidia, SpaceX, Tesla)
├── config.py                              Settings: models, paths, chunk size
├── ingestion_pipeline.py                  Load -> chunk -> embed -> store in ChromaDB
├── rag_engine.py                          Rewrite, retrieve (multi-query + RRF), prompt, answer
├── app.py                                 Streamlit chat app
├── chat_cli.py                            Chatbot in the terminal
├── retrieval_pipeline.py                  Simple retrieval test
├── answer_generation.py                   Simple retrieve + answer
├── 4_history_aware_generation.py          Learning files for each RAG concept
├── 5_recursive_character_text_splitter.py
├── 6_semantic_chunking.py
├── 7_agentic_chunking.py
├── 9_retrieval_methods.py
├── 10_multi_query_retrieval.py
├── 11_reciprocal_rank_fusion.py
├── requirements.txt
└── .env.example
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/balagamanoharbabu123/RAG---chatbot.git
cd RAG---chatbot
```

### 2. Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install the dependencies

```powershell
pip install -r requirements.txt
```

### 4. Add your Groq API key

Get a free key at https://console.groq.com/keys. Copy `.env.example` to `.env` and edit it:

```
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit your `.env` file. It is already listed in `.gitignore`.

### 5. Build the vector database (once)

```powershell
python ingestion_pipeline.py --rebuild
```

The first run downloads the embedding model (about 90 MB) and takes a few minutes.

### 6. Start the chatbot

```powershell
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`. To chat in the terminal instead, run `python chat_cli.py`.

## Usage

Example questions:

- How much did Microsoft pay to acquire GitHub?
- What does SpaceX lease in the Pacific for launches?
- How does Google make money?
- Then a follow-up: *When did that happen?*

Sidebar settings:

| Setting | Purpose |
|---|---|
| Chunks to retrieve (k) | How many chunks are sent to the LLM |
| Smart search | Multi-query + RRF for better coverage (one extra AI call) |
| Show retrieved chunks | Display the exact text used for the answer |
| Clear chat | Reset the conversation |

## Add your own documents

1. Save a UTF-8 `.txt` file in the `docs/` folder.
2. Run `python ingestion_pipeline.py`. Only new files are processed. Use `--rebuild` to start from scratch.
3. Restart the app.

## Learning files

Run the numbered scripts one by one to see each concept on its own:

| File | Concept |
|---|---|
| `4_history_aware_generation.py` | Chat that remembers the conversation |
| `5_recursive_character_text_splitter.py` | Better chunk splitting |
| `6_semantic_chunking.py` | Splitting by meaning |
| `7_agentic_chunking.py` | LLM decides where to split |
| `9_retrieval_methods.py` | Similarity, score threshold, MMR |
| `10_multi_query_retrieval.py` | LLM rewrites the question several ways |
| `11_reciprocal_rank_fusion.py` | Merging result lists with RRF |

## Limitations

- Answers only from the documents in `docs/`. Questions outside them return "I don't have enough information."
- Supports `.txt` files only.
- If an answer misses something, increase **k** or turn on **Smart search**.

## Future improvements

- PDF and web page loading
- Hybrid search (keyword + vector) and re-ranking
- Deployment on Streamlit Community Cloud

## Author

Balaga Manohar Babu
