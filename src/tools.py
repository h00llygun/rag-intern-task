"""Tool definitions for the function-calling agent.

Each tool has two parts:
  1. A JSON schema (TOOL_SCHEMAS) that tells the LLM the tool's name,
     what it does, and what arguments it takes. The model reads these to
     decide when and how to call a tool.
  2. A Python implementation that actually runs.

dispatch() maps a tool name + arguments to the right implementation and
returns a JSON-serializable result that gets fed back to the model.

The three tools required by the task:
  - search_documents     : semantic retrieval (the core RAG tool)
  - get_chunk_neighbors  : expand context around a retrieved chunk
  - filter_by_source     : retrieval restricted to a single article
"""
import json

from retriever import Retriever

# One shared retriever instance (loads the Chroma collection once).
_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


# --- Schemas the LLM sees -------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search the knowledge base for chunks relevant to a query "
                "using semantic similarity. Use this whenever you need facts "
                "from the corpus to answer a question. Returns chunks with "
                "their source article, chunk id, and similarity distance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, phrased for semantic match.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "How many chunks to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_chunk_neighbors",
            "description": (
                "Given a chunk id from a previous search (e.g. 'Apollo 11::3'), "
                "return that chunk along with the chunks immediately before and "
                "after it in the same article. Use this when a retrieved "
                "snippet seems cut off and you need surrounding context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chunk_id": {
                        "type": "string",
                        "description": "The chunk id to expand, e.g. 'Apollo 11::3'.",
                    },
                    "window": {
                        "type": "integer",
                        "description": "Neighbors on each side (default 1).",
                    },
                },
                "required": ["chunk_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_by_source",
            "description": (
                "Semantic search restricted to a single source article. Use "
                "when the user asks specifically about one topic/article and "
                "you want to avoid chunks from other articles. The source must "
                "match an article title exactly, e.g. 'Saturn V'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                    "source": {
                        "type": "string",
                        "description": "Exact article title to restrict to.",
                    },
                    "k": {"type": "integer", "description": "How many chunks (default 5)."},
                },
                "required": ["query", "source"],
            },
        },
    },
]


# --- Implementations ------------------------------------------------------

def search_documents(query: str, k: int = 5):
    hits = _get_retriever().search(query, k=k)
    return {"results": hits}


def get_chunk_neighbors(chunk_id: str, window: int = 1):
    neighbors = _get_retriever().get_neighbors(chunk_id, window=window)
    return {"chunk_id": chunk_id, "neighbors": neighbors}


def filter_by_source(query: str, source: str, k: int = 5):
    hits = _get_retriever().search(query, k=k, source=source)
    return {"source": source, "results": hits}


_IMPLEMENTATIONS = {
    "search_documents": search_documents,
    "get_chunk_neighbors": get_chunk_neighbors,
    "filter_by_source": filter_by_source,
}


def dispatch(name: str, arguments: dict):
    """Run the named tool with the given arguments. Returns a JSON string
    (the format the OpenAI API expects for a tool result message)."""
    impl = _IMPLEMENTATIONS.get(name)
    if impl is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        result = impl(**arguments)
    except TypeError as e:
        return json.dumps({"error": f"Bad arguments for {name}: {e}"})
    except Exception as e:
        return json.dumps({"error": f"{name} failed: {e}"})
    return json.dumps(result, ensure_ascii=False)
