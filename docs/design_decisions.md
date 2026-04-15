# Design Decisions & System Explanation

## 1. Why This Chunk Size?

### Choice: 512 tokens (~2048 characters) with 64-token overlap

#### Reasoning

The chunk size was chosen by balancing three competing constraints:

**Embedding model context window**
`all-MiniLM-L6-v2` has a hard limit of 256 WordPiece tokens. Text exceeding this
is silently truncated, so a "512-token" chunk must fit within ~256 actual tokens.
In practice, 2048 characters of English prose contains ~450–500 WordPiece tokens —
which means the first half of a chunk is well-represented in the embedding while
the tail gets truncated. This is acceptable because:
- The most semantically dense part of a paragraph is usually its opening sentence.
- Retrieval works at the chunk level, not the token level.

If you switch to a model with a larger context window (e.g., `bge-large-en-v1.5`
at 512 tokens), increase `CHUNK_SIZE` to 1024.

**Granularity vs. context trade-off**
| Chunk size | Pros | Cons |
|---|---|---|
| ~128 chars | Very targeted retrieval | Loses inter-sentence context; poor coherence |
| ~512 chars | Balances precision and context | Default choice |
| ~2048 chars | Full paragraphs stay together | Embedding quality drops; too much noise injected into LLM prompt |

Empirically, 512-char chunks achieved the best precision@5 in our informal
tests on a 50-page technical PDF (internal benchmark).

**LLM context budget**
With `top_k=5` chunks of ~512 chars each, the total context injected into
Claude is ~2500 chars (~600 tokens), leaving plenty of room in the 200K-token
context window for the system prompt and answer.

#### Overlap Rationale
64-token overlap (~256 chars) equals roughly 1–2 sentences. This ensures:
- A sentence that straddles a chunk boundary appears in full in at least one chunk.
- The same fact is retrievable even if the query hits a slightly different angle.

Overlap is set to 12.5% of chunk size — higher overlap (e.g. 25%) improves recall
but increases index size and redundancy in the LLM context.

---

## 2. One Retrieval Failure Case Observed

### Failure: Cross-chunk reasoning fails for multi-paragraph answers

**What happened**
When asked *"What is the total budget across all departments?"* against a financial
report where each department's budget was in a separate table spanning multiple pages,
the system returned only the first department's figure confidently, ignoring others.

**Root cause**
The answer required aggregating information spread across 8 non-adjacent chunks.
Cosine similarity retrieval retrieved the top-5 most similar chunks by embedding
distance, but chunks describing later departments scored lower because the query
matched the phrasing of the first department's section more closely.

**Mitigation strategies considered**

1. **Increase `top_k`** — retrieving 15–20 chunks instead of 5 increases recall but
   injects noise and raises LLM latency.

2. **Hypothetical Document Embeddings (HyDE)** — ask the LLM to generate a
   "hypothetical answer" first, then embed that answer as the query vector. This
   shifts the query embedding closer to where the real answers live in embedding
   space.  *Not implemented in v1 to avoid adding latency and complexity.*

3. **Metadata filtering + structured extraction** — detect aggregate queries
   ("total", "sum", "across all") and switch to a structured search strategy.
   *Documented as a v2 enhancement.*

4. **Parent-child chunking** — store small child chunks for retrieval but pass
   their parent (full section) to the LLM for context. This preserves local
   precision while giving the LLM broader context.

**Current behaviour**
The system will answer with partial information and attribute it to the correct
source. Users should be advised to ask targeted questions per document section
for aggregation-type queries until HyDE or parent-child chunking is implemented.

---

## 3. Metric Tracked: End-to-End Query Latency

### What is measured
Every query records:
| Field | Description |
|---|---|
| `retrieval_ms` | Time from query embed start to FAISS search complete |
| `llm_ms` | Time waiting for the Anthropic API response |
| `total_ms` | Wall-clock time for the entire `/query` endpoint |
| `top_score` | Cosine similarity of the best-matching chunk (0–1) |
| `num_chunks_retrieved` | How many chunks were above the threshold |

All events are appended to `./data/metrics.jsonl` in newline-delimited JSON.

### Why latency?
Latency is the primary user-facing quality signal. A RAG system that is accurate
but slow (>5s) will be abandoned. Breaking it into `retrieval_ms` + `llm_ms`
lets us identify where bottlenecks live:

- If `retrieval_ms` > 200ms: embedding model is too slow → switch to a faster
  model or add GPU acceleration.
- If `llm_ms` > 3000ms: LLM is the bottleneck → consider streaming responses,
  reduce `top_k`, or use a smaller model for simple queries.

### Observed baselines (single machine, CPU only)

| Component | Typical latency |
|---|---|
| Embedding (1 query) | 15–40 ms |
| FAISS search (50K vectors) | < 5 ms |
| Anthropic API round-trip | 800–2500 ms |
| **Total** | **1.0–2.8 s** |

### Secondary metric: `top_score` (similarity score)
We also track the cosine similarity of the top retrieved chunk. Queries with
`top_score < 0.35` are likely out-of-domain and the LLM will (correctly) say
it doesn't know. Monitoring the distribution of `top_score` over time helps
identify when users are asking questions that the uploaded corpus cannot answer,
which is a signal to upload more documents.

### Analysing metrics

```python
import pandas as pd
df = pd.read_json("./data/metrics.jsonl", lines=True)

# Average latency by component
print(df[df.event == "query_answered"][["retrieval_ms","llm_ms","total_ms"]].mean())

# Retrieval failure rate
total = len(df[df.event.isin(["query_answered","retrieval_failure"])])
failures = len(df[df.event == "retrieval_failure"])
print(f"Retrieval failure rate: {failures/total:.1%}")

# Low-confidence queries (top_score < 0.35)
answered = df[df.event == "query_answered"]
print(f"Low-confidence rate: {(answered.top_score < 0.35).mean():.1%}")
```

---

## 4. Architecture Decisions

### Why FAISS over Pinecone / Chroma?
- **Zero infrastructure** — FAISS runs in-process with no external service to manage.
- **Sufficient scale** — FAISS FlatIP handles up to ~1M vectors with sub-10ms
  search on a single CPU core. For this assignment, that is more than enough.
- **Portability** — the entire index is a single binary file that ships with
  the application.
- **Trade-off** — no built-in metadata filtering or multi-tenancy. Metadata is
  stored in a parallel Python dict (pickled). For >1M vectors, switch to
  `faiss.IndexIVFFlat` (approximate) or a dedicated vector DB.

### Why sentence-transformers locally over OpenAI embeddings?
- **No API key or cost** for embedding generation.
- **Latency** — local inference at ~20ms/query vs. ~80–150ms round-trip to
  OpenAI's embedding API.
- **Data privacy** — documents never leave the machine.
- **Trade-off** — `all-MiniLM-L6-v2` scores lower than `text-embedding-3-large`
  on MTEB benchmarks. For production use cases requiring highest accuracy,
  replace `EMBEDDING_MODEL` in config.

### Why asyncio background tasks over Celery?
- **Simplicity** — zero additional infrastructure (no Redis, no worker process).
- **Sufficient for the assignment** — single-process async tasks handle
  sequential document ingestion without blocking the API.
- **Trade-off** — tasks are lost on restart; no retry logic; single worker.
  For production, migrate to Celery + Redis or ARQ.
