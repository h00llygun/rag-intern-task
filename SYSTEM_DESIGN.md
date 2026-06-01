# System design

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (offline, run once)"]
        A[Wikipedia articles] --> B[clean_text<br/>strip boilerplate]
        B --> C[chunk_text<br/>400-token windows, 80 overlap]
        C --> D[Local embeddings<br/>all-MiniLM-L6-v2]
        D --> E[(Chroma collection<br/>persisted to index/)]
    end

    subgraph Query["Query (online, per user turn)"]
        U[User question] --> APP[Chainlit app.py]
        APP --> AG[Agent loop<br/>agent.py]
        AG -->|LLM + function calling| LLM[Llama 3.3 70B<br/>via Groq]
        LLM -->|decides| T1[search_documents]
        LLM -->|decides| T2[get_chunk_neighbors]
        LLM -->|decides| T3[filter_by_source]
        T1 --> R[Retriever]
        T2 --> R
        T3 --> R
        R --> E
        R -->|chunks + metadata| LLM
        LLM -->|grounded answer + citations| APP
        APP -->|streamed tokens + tool Steps| U
    end
```

## Data flow for a single query

1. The user types a question in the Chainlit UI. `app.py` appends it to the
   session history and starts the agent loop.
2. `agent.py` sends the history plus the three tool schemas to Groq's
   `llama-3.3-70b-versatile` (through the OpenAI-compatible SDK) with
   `tool_choice="auto"`.
3. The model decides whether to call a tool. For a factual question it calls
   `search_documents(query, k)`.
4. `tools.dispatch` runs the call. `Retriever.search` embeds the query with
   the same local embedding model used at ingestion, queries Chroma for the top-k
   nearest chunks by cosine distance, and returns chunks with metadata
   (source title, chunk id, distance).
5. The tool result is appended to the message list and the loop repeats. The
   model may now call `get_chunk_neighbors` to expand a cut-off snippet, or
   `filter_by_source` to narrow to one article, or decide it has enough.
6. When the model stops requesting tools, `agent.py` makes a final streaming
   call. Tokens are yielded to `app.py`, which streams them into the UI.
7. Each tool call and result is shown as a Chainlit Step, and the retrieved
   chunks are attached as expandable source elements. History is saved back to
   the session for follow-up turns.

## Trade-offs

### Chunking strategy
Fixed-size token windows (400 tokens, 80 overlap, ~20%). Chosen for
simplicity, predictability, and language-agnosticism. The overlap protects
facts that straddle a boundary. The cost is occasional mid-sentence cuts;
`get_chunk_neighbors` lets the agent recover surrounding context when that
hurts. Alternatives considered: sentence-aware splitting (cleaner boundaries,
more code, variable chunk sizes that complicate the context budget) and
semantic chunking (best boundaries, but requires an extra embedding pass per
sentence at ingestion — more cost for a marginal gain on a clean Wikipedia
corpus).

### Vector store: Chroma
Chosen because it runs fully local with zero infrastructure, persists to disk
out of the box, and has a tiny API. For ~60 articles / a few hundred chunks
this is more than enough. FAISS is faster at very large scale but has no
built-in metadata filtering or persistence layer; Qdrant is excellent but
adds a server to run. At this scale the choice is dominated by developer
ergonomics, not performance.

### top-k value
Default `k = 5`. Small enough to keep the LLM context (and cost) modest, large
enough that the answer-bearing chunk is almost always in the set for this
corpus. Too high wastes tokens and can bury the relevant chunk in noise; too
low risks missing the answer. The agent can override `k` per call when a
question is broad.

### Cost vs quality (and why free)
The LLM is served by Groq's free tier (open-source Llama models on fast LPU
hardware) and embeddings run locally with sentence-transformers, so the whole
project costs $0 to run. The trade-offs of this choice: Groq's free tier is
rate-limited (around 30 requests/minute), and Llama 3.3 70B, while strong, is
not quite frontier-level on the hardest reasoning. Local embeddings
(all-MiniLM-L6-v2, 384-dim) are smaller than OpenAI's models but more than
adequate for a clean Wikipedia corpus. Because Groq is OpenAI-compatible,
switching to OpenAI's `gpt-4o-mini` and `text-embedding-3-small` is a
config-only change if higher quality is ever needed. History is trimmed to the last few turns so a
long conversation does not grow the prompt without bound. The main lever for
quality (a larger model, larger k, a reranker) trades directly against cost.

### What changes if the corpus grows 100x
- **Embedding throughput** at ingestion becomes the bottleneck — a local
  CPU model is fine for hundreds of chunks but not millions; move to a GPU
  batch job or a hosted embedding API, and only re-embed changed documents.
- **Chroma local mode** would be replaced by a managed/distributed vector DB
  (Qdrant, Pinecone, pgvector) with proper indexing (HNSW parameters tuned).
- **Retrieval precision** degrades as the corpus grows; a reranker
  (cross-encoder) on the top-k and/or hybrid search (BM25 + embeddings) become
  worth their cost.
- **Metadata filtering** becomes essential to keep search scoped.

## Three things I would do differently in production

1. **Evaluation and observability.** Replace the tiny eval set with a proper
   labeled benchmark, log every query / retrieved chunk / answer / latency /
   token cost, and track retrieval precision and answer faithfulness over time
   (e.g. with an automated faithfulness/groundedness scorer). Without this you
   cannot tell when a change made things worse.

2. **Reduce hallucinations structurally.** Add a verification step that checks
   each claim in the answer against the retrieved chunks before returning it,
   and a reranker so the chunks fed to the model are actually the most
   relevant. Make "I don't know" a first-class, rewarded outcome.

3. **Safety, PII, and access control.** Run ingestion through a PII scrubber,
   attach per-document access tags and filter retrieval by the caller's
   permissions (so the model can never retrieve a chunk the user may not see),
   and add input/output guardrails. Run the agent loop asynchronously with
   per-request rate limiting and timeouts rather than the synchronous loop
   used here.
