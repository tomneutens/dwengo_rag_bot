# dwengo_rag_bot

A chat assistant that answers questions from teachers and students using Dwengo's own
learning content: the learning paths and objects in
[`dwengovzw/learning_content`](https://github.com/dwengovzw/learning_content) and the notebooks in
[`dwengovzw/PythonNotebooks`](https://github.com/dwengovzw/PythonNotebooks).

```
browser widget ──SSE──> rag-api (FastAPI)  ──OpenAI-compatible HTTP──> llama-server (Qwen4-35B-A3B)
                          ├─ embedder (bge-m3) + reranker (bge-reranker-v2-m3)
                          └─ index: documents, chunks, dense vectors, BM25
```

## How it answers a question

1. **Language and role.** The language is detected from the question (nl/en/fr/de); the role
   (student or teacher) comes from the widget.
2. **Search query.** A follow-up question ("and how do I read it out?") is first rewritten into a
   standalone query by the LLM.
3. **Retrieval.** BM25 and dense search run inside the question's language, results are fused and
   reranked, grouped per document, and the top 6 are kept. Students never get teacher-only
   objects. If nothing scores above `RAG_MIN_RERANK_SCORE`, the model is told there is no material,
   so it says so instead of inventing an answer.
4. **Answer.** The model receives the sources as numbered blocks and cites them as `[1]`. The API
   returns which numbers were cited; the widget shows links only for those.

## What gets indexed

| Kind | Source | Notes |
|---|---|---|
| Learning objects | `learning_objects/{nederlands,english,français,deutsch}` | Only objects that are a step in a learning path (others cannot be linked on dwengo.org; set `RAG_INCLUDE_ORPHAN_OBJECTS=true` to add them). `old/`, `Test/`, unavailable and near-empty objects are skipped. Embedded HTML is converted to Markdown; code blocks are kept intact. |
| Learning paths | `learning_paths/*` except `old/` | One card per path: description, ordered step titles, age range, total duration. |
| Notebooks | `PythonNotebooks.json` | Markdown and code cells, no outputs. Linked to the KIKS hub. |

At the time of writing this gives about 2,700 documents in 4,900 chunks.

## Development

```bash
uv venv && uv pip install -e ".[dev]"          # add ".[dense]" for embeddings + reranker
git clone --depth 1 https://github.com/dwengovzw/learning_content
git clone --depth 1 https://github.com/dwengovzw/PythonNotebooks python_notebooks

pytest                                          # no GPU, model or network needed
dwengo-rag index --no-dense                     # lexical-only index, a few seconds
dwengo-rag search "hoe werkt de sonarsensor" --mode lexical --show
dwengo-rag eval --mode lexical --retrieval-only
```

With an OpenAI-compatible LLM server reachable at `RAG_LLM_BASE_URL`:

```bash
dwengo-rag chat --role teacher
uvicorn --factory dwengo_rag.api:app --port 8064       # then open web/chat_widget.html
```

Every setting is in [`dwengo_rag/config.py`](dwengo_rag/config.py) and can be set as `RAG_<NAME>`
in the environment or in `.env`.

## Deployment (Docker Compose, one NVIDIA GPU)

Needs Docker with the NVIDIA container toolkit and about 70 GB of disk for the model.

```bash
pip install -U "huggingface_hub[cli]"
deploy/download_model.sh                        # IQ3_XXS build + BF16 n-gram table into ./models
cp deploy/.env.example deploy/.env              # set RAG_ADMIN_API_KEY
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build
curl localhost:8064/health
```

On first start the API clones the content and builds the index. The API listens on
`127.0.0.1:8064`; nginx should proxy to it with buffering off for `/v1/chat`
(`proxy_buffering off;`), and handle CORS as before.

Check these on the first deployment; none could be verified without the server:

- **GPU memory.** Run `nvidia-smi` before and after starting. Weights are about 14 GB for
  `IQ3_XXS`; the context cache comes on top and is not documented for this model. Lower
  `LLM_CTX`/`LLM_PARALLEL`, set `RAG_DEVICE=cpu`, or use `LLM_QUANT=Q2_K_XL` if the other
  applications on the GPU need the room.
- **`--ple`.** The model card loads the n-gram table with `--ple`. `deploy/llama-entrypoint.sh`
  uses it when the llama.cpp build has it and otherwise links the table as the model's second
  shard, which needs `./models` to be writable.
- **llama.cpp version.** `LLAMA_CPP_REF` defaults to the commit that added Qwen4 support
  (PR #33626). Model files published after 7 Dec 2026 carry a newer MTP layer; if the server
  rejects the file, build a newer commit.
- **Speed.** Measure tokens per second with `LLM_MTP=0` and `LLM_MTP=1` and keep the faster.

### Operations

```bash
# Rebuild the index after content changes (pulls both repositories first)
curl -X POST -H "X-API-Key: $RAG_ADMIN_API_KEY" localhost:8064/v1/admin/reindex

docker compose -f deploy/docker-compose.yml exec api dwengo-rag eval --out /data/logs/eval.json
```

`data/logs/interactions.jsonl` records each question, what was retrieved and cited, the answer
and the latency; `feedback.jsonl` records thumbs up/down. Neither contains an IP address or any
user identifier.

## Evaluation

`eval/golden.yaml` holds questions with the learning paths that should be found, plus
out-of-scope questions the bot must decline. It is a hand-written seed of 33 items; extend it
with real questions from the interaction log.

```bash
dwengo-rag eval --retrieval-only --mode lexical     # BM25 only
dwengo-rag eval --retrieval-only --mode hybrid      # + dense
dwengo-rag eval --retrieval-only                    # + reranker
dwengo-rag eval --out eval/reports/run.json         # also generates answers and has Qwen4 judge them
dwengo-rag draft-golden -n 50                       # LLM-drafted questions to review and add
```

Targets before going live: recall@6 of at least 0.9 on in-scope questions, every out-of-scope
question declined, and Dutch that a native speaker finds natural on a sample of answers. Neither
Qwen4 model card documents Dutch support, so that last check matters.

## API

`POST /v1/chat`

```json
{"messages": [{"role": "user", "content": "Hoe werkt de sonarsensor?"}], "role": "student", "stream": true}
```

Streams Server-Sent Events, each with a JSON payload:

| Event | Payload |
|---|---|
| `sources` | `interaction_id`, `sources: [{n, kind, title, path_title, language, url}]` |
| `delta` | `text` (Markdown fragment) |
| `done` | `interaction_id`, `cited: [1, 3]`, `language`, `latency_ms` |
| `error` | `message` (safe to show to the user) |

With `"stream": false` the response is one JSON object with `answer`, `sources` and `cited`.
Other routes: `POST /v1/feedback`, `POST /v1/admin/reindex`, `GET /health`, `GET /version`.
