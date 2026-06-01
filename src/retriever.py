"""Retriever: thin wrapper around the persisted Chroma collection.

Keeps all "talk to the vector store" logic in one place so tools.py and the
agent don't need to know Chroma's API. Embedding the query uses the same
local model as ingestion (this matters - query and document embeddings must
come from the same model to be comparable).
"""
import chromadb

from config import COLLECTION_NAME, DEFAULT_TOP_K, INDEX_DIR
from embeddings import embed_one


class Retriever:
    def __init__(self):
        chroma = chromadb.PersistentClient(path=str(INDEX_DIR))
        # get_collection raises if ingest.py hasn't been run yet - surface a
        # clear message rather than a cryptic Chroma error.
        try:
            self._collection = chroma.get_collection(COLLECTION_NAME)
        except Exception as e:
            raise RuntimeError(
                f"Could not open collection '{COLLECTION_NAME}'. "
                f"Did you run `python src/ingest.py`? Original error: {e}"
            )

    def search(self, query: str, k: int = DEFAULT_TOP_K, source: str = None):
        """Top-k semantic search. Optional `source` filters to one article.

        Returns a list of dicts: {id, text, source, url, position, distance}.
        Distance is cosine distance (lower = more similar).
        """
        where = {"source": source} if source else None
        res = self._collection.query(
            query_embeddings=[embed_one(query)],
            n_results=k,
            where=where,
        )
        hits = []
        for cid, doc, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        ):
            hits.append({
                "id": cid,
                "text": doc,
                "source": meta["source"],
                "url": meta.get("url", ""),
                "position": meta["position"],
                "distance": round(dist, 4),
            })
        return hits

    def get_neighbors(self, chunk_id: str, window: int = 1):
        """Return the chunk plus its `window` neighbors on each side.

        Lets the agent expand context when a single snippet is cut off
        mid-thought. chunk_id looks like "Apollo 11::3"; neighbors are
        "Apollo 11::2" and "Apollo 11::4".
        """
        try:
            source, pos_str = chunk_id.rsplit("::", 1)
            position = int(pos_str)
        except ValueError:
            return []

        wanted_ids = [
            f"{source}::{p}"
            for p in range(position - window, position + window + 1)
            if p >= 0
        ]
        res = self._collection.get(ids=wanted_ids)
        neighbors = []
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
            neighbors.append({
                "id": cid,
                "text": doc,
                "source": meta["source"],
                "url": meta.get("url", ""),
                "position": meta["position"],
            })
        neighbors.sort(key=lambda x: x["position"])
        return neighbors
