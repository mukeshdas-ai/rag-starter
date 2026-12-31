# rag-starter

A small, provider-agnostic RAG (retrieval-augmented generation) system that answers questions about a public PDF with page citations. It runs fully offline with a local model, and the same code can call an OpenAI-compatible API (tested with Groq) or Amazon Bedrock by changing one setting. It ships with an evaluation harness, and the findings below came from using it.

## Why RAG
An LLM doesn't know your documents and will invent answers. Asked "Explain RAG in two sentences" with no context, a local 3B model confidently described an unrelated "Reduced Alcohol Guidelines" organisation. RAG retrieves relevant passages first and forces the model to answer only from them.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    A[PDF] --> B[Chunk: 250 words, 40 overlap] --> C[Embed: nomic-embed-text] --> D[(Chroma)]
  end
  subgraph Query
    Q[Question] --> E[Embed] --> F[Top-k search] --> G[Grounded prompt] --> H[LLM provider] --> I[Answer + sources]
  end
  D --> F
```

- `ingest.py` extracts text per page, chunks it, embeds it, and stores it with source and page metadata.
- `rag.py` retrieves the top-k chunks and builds a prompt that restricts the model to them.
- `providers.py` is the only file that knows which LLM is used.
- `eval.py` scores retrieval and answers against a fixed question set (`eval_set.json`).

## Quick start
```bash
uv sync
ollama pull llama3.2:3b && ollama pull nomic-embed-text
mkdir -p docs   # add a public PDF, e.g. the AWS Well-Architected Framework
uv run python ingest.py
uv run python ask.py "What is the shared responsibility model?"
```
The PDF and the vector store are git-ignored. Download the document yourself from its publisher.

## Switching models
| `LLM_PROVIDER` | Model used | Settings |
|---|---|---|
| `ollama` (default) | Local model | `OLLAMA_MODEL` |
| `api` | Any OpenAI-compatible API (tested with Groq) | `API_BASE_URL`, `API_MODEL`, `API_KEY` in `.env` |
| `bedrock` | Claude on Amazon Bedrock | `BEDROCK_MODEL_ID`, `AWS_REGION`, IAM role |

```bash
cp .env.example .env    # fill in your own key; .env is git-ignored
LLM_PROVIDER=api uv run --env-file .env python ask.py "What is a lens?"
TOP_K=8 uv run python ask.py "..."      # top-k defaults to 8
```
Embeddings always run locally, so stored vectors stay comparable across providers.

## Evaluation
20 questions: 16 answerable and 4 out of scope. An answerable question passes if the expected keywords appear in the answer. An out-of-scope question passes if the model refuses. "Retrieval hit" means the expected keywords appear somewhere in the retrieved chunks.

**Retrieval only (no LLM)**

| top-k | Retrieval hits (of 16) |
|---|---|
| 4 | 14 |
| 8 | 15 |
| 12 | 15 |
| 20 | 16 |

**End to end**

| Provider / model | top-k | Retrieval hits | Answers correct | Correct refusals |
|---|---|---|---|---|
| Groq / gpt-oss-120b | 8 | 15/16 | 14/16 | 4/4 |
| Groq / gpt-oss-120b | 20 | 16/16 | 16/16 | 4/4 |
| Ollama / llama3.2:3b | 8 | 15/16 | 11/16 | 4/4 |

```bash
uv run python eval.py --retrieval-only        # fast, no LLM
TOP_K=8 LLM_PROVIDER=api uv run --env-file .env python eval.py
```
Saved answers for each run are in `eval_results/`.

## Findings
- **Grounding works.** All four out-of-scope questions (a sports result, a capital city, a recipe, a stock price) were refused with "I don't know based on the documents".
- **Retrieval depth matters.** Raising top-k from 4 to 20 lifted retrieval hits from 14/16 to 16/16. The answer to "what are the pillars?" ranked 18th for that query, behind contents and summary pages that mention "pillars" often but don't explain them. Top-k 20 fixed it, and reranking, hybrid search and dropping contents pages are the next things to try.
- **A weak model can hide retrieval failures.** When the retrieved passages lacked the pillar list, the 3B model still answered from its own memory. The 120B model sometimes refused instead. Keyword scoring cannot tell these apart, so a faithfulness check is needed.
- **PDF ligatures silently break search.** Text extraction kept typographic ligatures such as "ﬃ", so searches for "efficiency" failed. Unicode NFKC normalisation fixes this in the evaluation, and applying it at ingestion is planned.
- **The evaluation set needed validating.** One question had expected keywords that do not occur in the document and was replaced. Several correct answers were first marked wrong, because the model wrote non-breaking hyphens or paraphrased ("minimum permissions" instead of "least privilege"). The scoring was widened after reviewing the answers, which is a form of tuning on the test set, so treat the numbers as indicative.
- **Hosted models are not fully deterministic.** Repeated runs at temperature 0 produced different wording, so a single run is a sample.

- **Model quality shows up in the answers, not in retrieval.** With identical retrieval (top-k 8, 15/16 hits), the 120B hosted model answered 14/16 correctly and the local 3B model 11/16. The local model took roughly 1-3 minutes per question on 2 CPU cores, against roughly 5-20 seconds for the hosted model.

## Limitations
- 20 questions is too few for statistical claims.
- Keyword matching is a coarse proxy for correctness, and "retrieval hit" is lenient: a keyword anywhere in the retrieved text counts.
- Fixed-size chunking per page can split lists and tables.
- Single document, single collection, no reranking.

## Roadmap
Unicode normalisation at ingestion, removing contents pages from the index, a reranker, hybrid keyword + vector search, LLM-as-judge faithfulness scoring, RAGAS metrics, a small web UI, and deployment on AWS.

## Data
Built and tested with a public document only. No private or client data is used or included.
