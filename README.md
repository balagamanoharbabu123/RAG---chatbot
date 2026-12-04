# RAG Chatbot (ChromaDB + HuggingFace embeddings + Groq)

Everything is in ONE folder. Keep all files together (they import each other by name).

## Main project files
| File | Job |
|---|---|
| config.py | Settings: HuggingFace model, Groq model, paths, chunk size |
| ingestion_pipeline.py | Load docs -> chunk -> embed -> store in ChromaDB |
| rag_engine.py | Rewrite question -> retrieve (multi-query + RRF) -> prompt -> answer |
| app.py | Streamlit chat app |
| chat_cli.py | Same chatbot in the terminal |
| retrieval_pipeline.py | Simple retrieval test |
| answer_generation.py | Simple retrieve + answer |

## Course learning files (run one by one to understand each concept)
| File | Concept |
|---|---|
| 4_history_aware_generation.py | Chat that remembers the conversation |
| 5_recursive_character_text_splitter.py | Better chunk splitting |
| 6_semantic_chunking.py | Split by meaning (needs langchain-experimental) |
| 7_agentic_chunking.py | LLM decides the splits |
| 9_retrieval_methods.py | Similarity, threshold, MMR |
| 10_multi_query_retrieval.py | LLM writes 3 versions of the question |
| 11_reciprocal_rank_fusion.py | Merge result lists with RRF |

## Setup (once)
1. Create `.env` in this folder (copy `.env.example`) and add your Groq key.
2. `pip install -r requirements.txt`
3. `python ingestion_pipeline.py --rebuild`

## Run
    streamlit run app.py        # chat in the browser
    python chat_cli.py          # chat in the terminal

## Add a document later
Put a new .txt in docs/ and run `python ingestion_pipeline.py` (only the new file is processed).

## How it works (interview summary)
1. Ingestion: split text into ~1000 character chunks, turn each into numbers with
   HuggingFace all-MiniLM-L6-v2, store in ChromaDB.
2. Rewrite: a follow-up question becomes a standalone question using chat history.
3. Retrieve: embed the question and find the most similar chunks. Optional multi-query:
   Groq writes 3 versions of the question and Reciprocal Rank Fusion merges the results
   (score = sum of 1 / (60 + position)).
4. Generate: Groq answers using only those chunks and shows the source files.
Groq has no embedding models, so HuggingFace (free, local) makes embeddings and Groq writes answers.
