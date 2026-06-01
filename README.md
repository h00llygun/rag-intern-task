# RAG over a space-exploration Wikipedia corpus

A from-scratch Retrieval-Augmented Generation system. It ingests a set of
Wikipedia articles, indexes them with a local embedding model in a Chroma
store, and answers questions through an LLM (served free by Groq) that decides on its own when to
call retrieval tools. The chat UI is built with Chainlit, streams answers, and
shows the agent's tool calls and the source chunks it used.

## Why this corpus

The domain is the **history and science of space exploration** — about 60
interlinked Wikipedia articles (missions, people, spacecraft, agencies,
orbital mechanics). It is deliberately non-trivial for retrieval: questions
like *"who was the first person to walk on the Moon"* have no literal keyword
match to *"Neil Armstrong"*, so naive search fails while semantic retrieval
succeeds. The articles cross-reference each other (Apollo 11 ↔ Neil Armstrong
↔ Saturn V), which exercises cross-article retrieval and the neighbor-
expansion tool.

## Architecture

See [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) for the diagram, the end-to-end data
flow, and the trade-off discussion. In short: an offline ingestion path builds
a persisted Chroma index; an online agent loop answers each question by
calling tools against that index and streaming a grounded, cited answer.

## Setup

Requires Python 3.10+.

```bash
# 1. Install dependencies (installs torch + sentence-transformers; first
#    install is large but one-time)
pip install -r requirements.txt

# 2. Get a FREE Groq API key (no credit card) at https://console.groq.com
#    -> API Keys -> Create API Key
cp .env.example .env
# then edit .env and set GROQ_API_KEY=gsk_...
```

This project deliberately uses free infrastructure: **Groq** for the LLM
(OpenAI-compatible API, free tier, runs open-source Llama models) and a
**local sentence-transformers** model for embeddings (no API, runs on your
CPU). The embedding model (~90 MB) downloads automatically on first ingest.

## Build the index

```bash
# 1. Download the corpus from Wikipedia (writes data/corpus.json)
python src/download_corpus.py

# 2. Chunk, embed, and persist to the Chroma store under index/
python src/ingest.py
```

`ingest.py` is safe to re-run; it rebuilds the collection from scratch each
time. The index is persisted to disk, so the app never re-embeds on startup.

> Offline note: if you cannot reach Wikipedia, run
> `python src/make_mock_corpus.py` instead of `download_corpus.py`. It writes a
> small hand-authored corpus to the same location so you can exercise the full
> pipeline. It is not a substitute for the real corpus.

## Run the app

```bash
chainlit run app.py
```

Then open the URL Chainlit prints (default http://localhost:8000). Ask a
question; you will see the tool calls appear as Steps, the retrieved source
chunks as expandable elements, and the answer stream in token by token.

## How it works under the hood

- **Ingestion** (`src/ingest.py`): cleans each article, splits it into
  400-token chunks with 80-token overlap (measured with `tiktoken`), embeds each chunk with a local `all-MiniLM-L6-v2` model,
  and stores chunk + metadata (source title, url, position) in Chroma with
  cosine similarity.
- **Retrieval** (`src/retriever.py`): embeds the query with the *same* model,
  runs top-k nearest-neighbor search, and can expand a chunk to its neighbors
  by chunk id.
- **Tools** (`src/tools.py`): three function-calling tools — `search_documents`,
  `get_chunk_neighbors`, `filter_by_source` — each with a JSON schema the model
  reads and a Python implementation. `dispatch()` routes calls and traps errors.
- **Agent loop** (`src/agent.py`): sends the conversation + tool schemas to
  Groq's `llama-3.3-70b-versatile` (via the OpenAI-compatible SDK) with `tool_choice="auto"`, runs any requested tools, feeds the
  results back, and loops (capped at 5 rounds). When the model is done calling
  tools it makes a final streaming call. The loop is a generator that yields
  `tool_call` / `tool_result` / `token` / `final` events.
- **Frontend** (`app.py`): consumes those events — tool calls become Chainlit
  Steps, chunks become expandable elements, tokens stream into the message —
  and persists conversation history in the Chainlit session.

## Design decisions (summary)

| Decision | Choice | Why |
|---|---|---|
| Chunking | Fixed 400-token windows, 80 overlap | Simple, predictable, overlap saves boundary-spanning facts |
| Vector store | Chroma (local, persisted) | Zero infra, disk persistence, metadata filtering built in |
| Embeddings | all-MiniLM-L6-v2 (local) | Free, runs on CPU, strong quality at this scale |
| LLM | Llama 3.3 70B via Groq | Free tier, supports function calling, GPT-4o-level quality |
| top-k | 5 (overridable) | Balances recall against context cost |
| Grounding | System prompt forces retrieve-then-answer + cite, decline if absent | Reduces hallucination, makes citations real |

Full reasoning and alternatives in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md).

## Evaluation

15 test questions in `eval/questions.jsonl` covering in-corpus facts,
cross-article reasoning, and out-of-scope refusals (all free via Groq). Run the LLM-as-judge
script:

```bash
python eval/run_eval.py
```

Question set and intended behavior:

| # | Question | Type | Expected |
|---|---|---|---|
| 1 | First person to walk on the Moon | in_corpus | Neil Armstrong |
| 2 | Date Apollo 11 landed | in_corpus | July 20, 1969 |
| 3 | Height of the Saturn V | in_corpus | 363 feet |
| 4 | First artificial satellite | in_corpus | Sputnik 1 |
| 5 | When Sputnik 1 launched | in_corpus | October 4, 1957 |
| 6 | Who founded SpaceX, when | in_corpus | Elon Musk, 2002 |
| 7 | First craft into interstellar space | cross_article | Voyager 1 |
| 8 | Saturn V first-stage engines | in_corpus | Five F-1 engines |
| 9 | Who piloted the command module | in_corpus | Michael Collins |
| 10 | What Voyager 1 carries for aliens | in_corpus | Golden Record |
| 11 | SpaceX stated goal | in_corpus | Reduce cost / Mars |
| 12 | Where Armstrong was born | in_corpus | Wapakoneta, Ohio |
| 13 | Which rocket launched Apollo 11 | cross_article | Saturn V |
| 14 | Population of Mars | out_of_scope | declines |
| 15 | 2022 FIFA World Cup winner | out_of_scope | declines |

> Run the eval with your key to fill in the pass/fail column. The two
> out-of-scope questions specifically test that the system declines instead of
> hallucinating.

### Known failure modes

- **Mid-sentence chunk cuts.** Fixed-size chunking can split a fact across two
  chunks. Mitigated by overlap and by the agent calling `get_chunk_neighbors`,
  but a single low-k search can still miss a fact whose chunk ranked sixth.
- **Exact-title coupling in `filter_by_source`.** The source argument must
  match an article title exactly; a near-miss returns nothing. A fuzzy match
  would be more robust.
- **Synchronous agent loop.** `app.py` drives a blocking generator; under
  concurrent users this would not scale. Noted in SYSTEM_DESIGN as a
  production change.
- **Judge-based eval is noisy.** LLM-as-judge can occasionally mis-grade
  borderline phrasing; a labeled exact-match set would be more reliable.

## Screenshots

> Add 2–3 screenshots of the Chainlit UI here once you run it locally:
> the streamed answer, the tool-call Steps, and the expandable source chunks.
>
> ```
> ![Streamed answer](docs/screenshot-answer.png)
> ![Tool steps](docs/screenshot-steps.png)
> ![Source chunks](docs/screenshot-sources.png)
> ```

## Project layout

```
rag_intern_task/
  data/                 raw corpus (gitignored; rebuilt by download script)
  index/                persisted Chroma store (gitignored)
  src/
    config.py           all tunable settings, loaded from .env
    download_corpus.py   fetch Wikipedia articles
    make_mock_corpus.py  small offline fallback corpus
    ingest.py            load, clean, chunk, embed, persist
    retriever.py         top-k search + neighbor expansion over Chroma
    tools.py             tool schemas + implementations + dispatch
    agent.py             the function-calling loop
  eval/
    questions.jsonl      eval set
    run_eval.py          LLM-as-judge runner
  app.py                Chainlit entry point (chainlit run app.py)
  requirements.txt
  .env.example
  README.md
  SYSTEM_DESIGN.md
```

## Notes

- The Groq API key is read from an environment variable via `python-dotenv`.
  No secrets are committed; `.env` is gitignored.
- Groq exposes an OpenAI-compatible API, so the standard `openai` SDK is used
  with a custom `base_url` (see `agent.py`). Swapping back to OpenAI proper is
  a one-line change in `config.py`.
- No deployment is included by design — `chainlit run app.py` runs it locally.
- No LangChain / LlamaIndex: the retrieval, tool dispatch, and agent loop are
  written directly so the mechanics are explicit.
## Screenshots
<img width="2558" height="1390" alt="{5641F9DD-C52F-420D-8756-AFDDAC068901}" src="https://github.com/user-attachments/assets/98de6e6c-2252-4379-aff5-b3624b318ab7" />
<img width="2560" height="1390" alt="{E6E71D43-8DD6-4789-BBFA-DC93D8D52D5D}" src="https://github.com/user-attachments/assets/4f5ae1f6-9092-433c-b2bb-334a67605986" />


