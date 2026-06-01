"""Central configuration. Every tunable knob lives here so the rest of the
code never hardcodes a model name, a path, or a chunk size.

This project uses FREE infrastructure:
  - LLM: Groq (OpenAI-compatible API, free tier, no credit card). Groq runs
    open-source models on fast LPU hardware. We use a Llama model that
    supports function calling.
  - Embeddings: a local sentence-transformers model. Runs on your machine,
    no API and no cost. The first run downloads the model weights (~90 MB).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env into os.environ if the file exists

# --- LLM (Groq, OpenAI-compatible) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Llama 3.3 70B supports function calling and is on Groq's free tier.
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

# --- Embeddings (local, free) ---
# all-MiniLM-L6-v2: 384-dim, fast, downloads once, runs on CPU.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# --- Paths ---
ROOT = Path(__file__).resolve().parent.parent  # rag_intern_task/
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
CORPUS_FILE = DATA_DIR / "corpus.json"  # raw downloaded articles

# --- Chunking ---
# Chunks are measured in tokens, not characters, because that is the unit
# the embedding model and the LLM context window actually count in.
CHUNK_SIZE_TOKENS = 400      # ~300 words; big enough for a coherent idea
CHUNK_OVERLAP_TOKENS = 80    # 20% overlap so ideas spanning a boundary survive

# --- Retrieval ---
DEFAULT_TOP_K = 5            # how many chunks search_documents returns by default
COLLECTION_NAME = "wiki_rag"

# --- Conversation ---
MAX_HISTORY_TURNS = 6        # how many prior messages to keep in the LLM context
