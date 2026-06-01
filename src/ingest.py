"""Ingestion pipeline.

Loads the raw corpus, cleans it, splits each article into overlapping
token-based chunks, embeds the chunks with a local sentence-transformers
model, and persists everything to a Chroma collection on disk.

Run once (or whenever the corpus changes):
    python src/ingest.py

Because the index is persisted, the Chainlit app never re-embeds on startup.
"""
import json
import re
import sys

import chromadb
import tiktoken

from config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_SIZE_TOKENS,
    COLLECTION_NAME,
    CORPUS_FILE,
    INDEX_DIR,
)
from embeddings import embed_texts

# tiktoken gives a stable, well-tested tokenizer for measuring chunk size in
# tokens. We use it purely for counting/splitting; the embedding model is a
# separate local model. cl100k_base is a good general-purpose tokenizer.
ENCODER = tiktoken.get_encoding("cl100k_base")


def clean_text(text: str) -> str:
    """Strip wiki boilerplate and normalize whitespace.

    Kept deliberately light: collapse runs of whitespace, drop the trailing
    'See also' / 'References' sections that add noise but no answerable facts.
    """
    for marker in ("\nSee also\n", "\nReferences\n", "\nExternal links\n",
                   "\nNotes\n", "\nFurther reading\n"):
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse blank lines
    text = re.sub(r"[ \t]{2,}", " ", text)    # collapse runs of spaces
    return text.strip()


def chunk_text(text: str):
    """Split text into overlapping chunks measured in tokens.

    Strategy: fixed-size sliding window over the token stream, with overlap.

    Why fixed-size token windows (not sentences, not whole sections)?
      - Embedding quality is best when each chunk is a single coherent span
        of a few hundred tokens. Too small -> no context; too big -> the
        embedding averages over many topics and retrieval gets fuzzy.
      - Overlap (here 80 of 400 tokens, 20%) means a fact that straddles a
        chunk boundary still appears whole in at least one chunk, so we don't
        lose it to an unlucky cut.
      - Fixed-size is simple, predictable, and language-agnostic. The main
        downside is that it can cut mid-sentence; the overlap mitigates that,
        and for a Wikipedia corpus it works well in practice.
    """
    tokens = ENCODER.encode(text)
    step = CHUNK_SIZE_TOKENS - CHUNK_OVERLAP_TOKENS
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start:start + CHUNK_SIZE_TOKENS]
        if not window:
            break
        chunks.append(ENCODER.decode(window))
        if start + CHUNK_SIZE_TOKENS >= len(tokens):
            break  # last window already covered the tail
    return chunks


def build_chunks(corpus):
    """Turn a list of articles into a flat list of chunk records with metadata.

    Article titles are normally unique, but a corpus can contain the same
    title twice (e.g. two seeds redirecting to one page). To keep chunk ids
    globally unique, we disambiguate any repeated title with a suffix.
    """
    records = []
    seen_titles = {}
    for doc in corpus:
        title = doc["title"]
        # Disambiguate duplicate titles: "Astronaut", "Astronaut#2", ...
        seen_titles[title] = seen_titles.get(title, 0) + 1
        if seen_titles[title] > 1:
            source = f"{title}#{seen_titles[title]}"
        else:
            source = title

        cleaned = clean_text(doc["text"])
        for position, chunk in enumerate(chunk_text(cleaned)):
            chunk_id = f"{source}::{position}"  # globally unique, readable
            records.append({
                "id": chunk_id,
                "text": chunk,
                "metadata": {
                    "source": source,
                    "url": doc.get("url", ""),
                    "position": position,
                },
            })
    return records


def main():
    if not CORPUS_FILE.exists():
        sys.exit(f"Corpus not found at {CORPUS_FILE}. Run download_corpus.py "
                 f"(or make_mock_corpus.py) first.")

    with open(CORPUS_FILE, encoding="utf-8") as f:
        corpus = json.load(f)
    print(f"Loaded {len(corpus)} articles.")

    records = build_chunks(corpus)
    print(f"Produced {len(records)} chunks "
          f"({CHUNK_SIZE_TOKENS} tokens, {CHUNK_OVERLAP_TOKENS} overlap).")

    # Persistent Chroma client writes the index to disk under index/.
    chroma = chromadb.PersistentClient(path=str(INDEX_DIR))
    try:
        chroma.delete_collection(COLLECTION_NAME)  # start clean on re-run
    except Exception:
        pass
    collection = chroma.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for embeddings
    )

    # Embed in batches. Local embedding is fast and free, so batch size just
    # controls memory; 100 is comfortable.
    BATCH = 100
    print("Embedding (first run downloads the model, ~90 MB)...")
    for i in range(0, len(records), BATCH):
        batch = records[i:i + BATCH]
        embeddings = embed_texts([r["text"] for r in batch])
        collection.add(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            embeddings=embeddings,
            metadatas=[r["metadata"] for r in batch],
        )
        print(f"  embedded {min(i + BATCH, len(records))}/{len(records)}")

    print(f"\nDone. Index persisted to {INDEX_DIR} "
          f"(collection '{COLLECTION_NAME}', {collection.count()} chunks).")


if __name__ == "__main__":
    main()
