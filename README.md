# Secure RAG Q&A — Lumora Systems

A question-answering system over the internal documents of **Lumora Systems**, a fictional company. It returns grounded answers with citations and **enforces role-based access inside retrieval**: a user's role decides which chunks can be retrieved at all, so restricted text never reaches the LLM for a role that may not see it.

> All documents, people and figures in `data/` are fictional. No real company data is used.

**Main features**

- Hybrid retrieval: BM25 and semantic search, fused with Reciprocal Rank Fusion (k=60), returning the top 5 chunks. Documents are split into structure-aware chunks (headings, sections and tables).
- Deny-by-default access control: a metadata filter in the vector store plus a second check in Python after retrieval.
- JSON answers with citations. When the evidence is too weak, the system gives a fixed refusal that does not reveal whether restricted documents exist.
- A trace for every call: retrieval scores, the access decision, the prompt, the answer and latency.
- 36 evaluation cases with metrics and pass/fail gates, run in CI with GitHub Actions.
- A notebook of experiments: chunking strategies, retrieval modes, and one failure traced to its fix.

---

## Contents

1. [Setup](#1-setup)
2. [Usage](#2-usage)
3. [Architecture](#3-architecture)
4. [Roles & access model](#4-roles--access-model)
5. [Output contract](#5-output-contract)
6. [Evaluation & metrics](#6-evaluation--metrics)
7. [CI](#7-ci)
8. [Experiments notebook](#8-experiments-notebook)
9. [Demo script](#9-demo-script)
10. [Security notes](#10-security-notes)
11. [Project layout](#11-project-layout)
12. [Known limitations](#12-known-limitations)

---

## 1. Setup

**You need:** Python **3.14**. Python 3.15 does not work yet because there is no `onnxruntime` wheel for it, and ChromaDB depends on that package. You also need about 2 GB of disk space for torch and the embedding model.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # then fill in ONE provider key (see below)
```

### LLM configuration

All configuration comes from environment variables, which are loaded from `.env`. The `.gitignore` keeps `.env` out of git, so **never commit a real key**.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `openrouter` if unset | `openrouter`, `gemini` or `groq`; `.env.example` is configured for Groq |
| `LLM_MODEL` | Provider-specific | Answer model; `.env.example` uses Groq's `openai/gpt-oss-20b` |
| `JUDGE_MODEL` | Falls back to `LLM_MODEL` | LLM-as-judge model; `.env.example` uses `openai/gpt-oss-20b` |
| `LLM_TEMPERATURE` | `0` | Keeps answers deterministic |
| `OPENROUTER_API_KEY` / `GEMINI_API_KEY` / `GROQ_API_KEY` | — | The key for the provider you chose |
| `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES` | see `.env.example` | Network resilience |
| `LLM_MAX_TOKENS` | `1024` | Output cap per answer. Without it OpenRouter reserves the model's full output limit and can return 402 on a low-credit account |
| `TOP_K`, `RRF_K` | `5`, `60` | Retrieval size and RRF constant |
| `MIN_SIM`, `MIN_BM25` | `0.40`, `12` | Grounding gate: retrieval below both scores → refusal |
| `USE_RERANKER` | off | Optional cross-encoder reranker |
| `MAX_QUESTION_CHARS` | `1000` | Input length limit |
| `CHROMA_DIR`, `TRACES_PATH` | `chroma_db/`, `traces/traces.jsonl` | Storage locations |

`--provider fake` is a deterministic stub that quotes a sentence from the top retrieved chunk and needs no key or network. The unit tests use it, and CI falls back to it on pull requests from forks, which cannot read repository secrets. It is not meant for judging answer quality.

### Build the index

```bash
python rag_pipeline.py ingest          # loads data/docs → chroma_db/ (+ BM25 JSON)
```

This produces 231 chunks from 35 documents: 216 text chunks and 15 table chunks. The documents come in Markdown, TXT, PDF and DOCX formats.

---

## 2. Usage

### Search (retrieval only, no LLM)

```bash
python rag_pipeline.py search "Q3 revenue by segment" --role finance_manager --mode hybrid --top-k 5
python rag_pipeline.py search "Q3 revenue by segment" --role intern --show-text
python rag_pipeline.py inspect fin_q3_revenue_report:3
python rag_pipeline.py chunk --preview
```

`--mode` can be `semantic`, `keyword` or `hybrid`.

### Ask

```bash
python qa_engine.py ask --role intern          "What was Lumora's Q3 revenue by segment?"
python qa_engine.py ask --role finance_manager "What was Lumora's Q3 revenue by segment?"
python qa_engine.py ask --role employee        "Who won the 2022 World Cup?"
```

Valid roles: `intern`, `employee`, `engineer`, `hr_manager`, `finance_manager`, `legal_counsel`, `executive`.

The two Q3 questions show access control at work:

- The **finance manager** gets the figures ($48.7M total, split by segment), cited to `fin_q3_revenue_report`.
- The **intern** cannot retrieve that report at all. The best they get is the public all-hands summary ("revenue came in ahead of plan"), or a refusal. **No restricted figure appears in either case.**

The World Cup question is out of scope, so it gets the fixed refusal.

### Inspect a trace

Each answer prints a trace id such as `tr_a98fb5`:

```bash
python qa_engine.py trace tr_a98fb5
```

The trace shows:

- the retrieval candidates and their scores;
- which chunks the role filter allowed;
- the grounding decision;
- the LLM call (model and latency);
- the final answer.

---

## 3. Architecture

```mermaid
flowchart LR
    Q[Question + role] --> V[Validate input<br/>length, role]
    V --> AF[Access filter<br/>role → allowed sensitivity / depts<br/>deny by default]
    AF --> S[Semantic search<br/>Chroma + where-filter]
    AF --> K[BM25 search<br/>pre-filtered corpus]
    S --> F[RRF fusion k=60<br/>top 5]
    K --> F
    F --> PC[Post-check:<br/>re-verify every chunk vs role]
    PC --> G{Grounding gate<br/>MIN_SIM / MIN_BM25}
    G -- weak --> R[Fixed refusal]
    G -- ok --> L[LLM<br/>JSON answer + citations]
    L --> CV[Validate citations<br/>must be ⊆ retrieved chunks]
    CV --> A[Answer]
    R --> T[(Trace JSONL)]
    A --> T
```

| Module | Responsibility |
|---|---|
| `rag/loaders.py` | Reads MD, TXT, PDF (pypdf) and DOCX (python-docx) files, including tables |
| `rag/chunking.py` | Structure-aware chunking: by heading and section, with each table kept as one chunk. Also has a fixed-size chunker used for comparison |
| `rag/access.py` | The role × sensitivity × department policy. Unknown roles or documents are denied |
| `rag/stores.py`, `rag/embeddings.py` | ChromaDB store and BM25 index (saved as JSON, not pickle), sentence-transformers embeddings |
| `rag/retriever.py` | Semantic, keyword and hybrid retrieval with RRF, plus an optional reranker |
| `rag/prompts.py`, `rag/llm.py` | Grounded prompt and providers: OpenRouter, Gemini and the fake stub |
| `rag/models.py` | Pydantic answer schema |
| `rag/tracing.py` | Writes traces as JSON lines |
| `qa_engine.py` | Runs the whole pipeline and provides the CLI |
| `evals/` | Questions, metrics, thresholds, canaries and the runner |

---

## 4. Roles & access model

Every document has `department` and `sensitivity` metadata: `public`, `internal`, `confidential` or `restricted`. A role can see a document only if a rule explicitly allows it. If a document matches no rule, only `executive` can see it.

| Role | Visible docs | Visible chunks |
|---|---:|---:|
| intern | 9 | 61 |
| employee | 23 | 158 |
| engineer | 26 | 180 |
| hr_manager | 25 | 169 |
| finance_manager | 26 | 177 |
| legal_counsel | 26 | 177 |
| executive | 35 | 231 |

The corpus has 9 public, 14 internal, 5 confidential and 5 restricted documents. The per-document rules are in [data/access_rules.yaml](data/access_rules.yaml), and the role logic is in [rag/access.py](rag/access.py).

**Where the filter runs.** The filter is applied **inside retrieval**:

- as a Chroma `where` clause on the semantic search;
- as a pre-filtered corpus for BM25.

After fusion, every chunk is checked against the role again. Forbidden chunks are never scored, ranked, put in a prompt or written to an answer.

---

## 5. Output contract

```json
{
  "answer": "Q3 revenue was $48.7M ...",
  "citations": [{"doc_id": "fin_q3_revenue_report", "chunk_id": "fin_q3_revenue_report:3"}],
  "grounded": true,
  "trace_id": "tr_a98fb5"
}
```

**Refusal.** When retrieval is too weak, when the model cannot answer from the context, or when the role has no access to relevant documents, the answer is always exactly:

> `I don't have enough information to answer that.`

A refusal has `citations: []` and `grounded: false`.

The refusal text is the same whether the information does not exist or the role is not allowed to see it. This way, a refusal never confirms that a restricted document exists.

**Citation checks.**

- Any citation that is not one of the chunks retrieved for this request is removed.
- Any sentence without a valid `[n]` marker is dropped. Abbreviations such as "v.", "Inc." and initials do not end a sentence.
- If the model's reply has no valid citations at all, the model is asked once more, with a reminder to cite. If the second reply still has none, the system refuses with `no_valid_citations`. A reply that is already a refusal is not retried.

---

## 6. Evaluation & metrics

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=. python -m evals.run_evals --provider openrouter --strict   # real LLM, every gate enforced
HF_HUB_OFFLINE=1 PYTHONPATH=. python -m evals.run_evals --provider fake                   # no key: retrieval + leak gates only
```

| Flag | Meaning |
|---|---|
| `--provider {openrouter,gemini,groq,fake}` | LLM provider for answers. `fake` skips the LLM-quality gates |
| `--strict` | A gate marked SKIPPED counts as a failure. CI uses this whenever the key is available |
| `--no-judge` | Skip the LLM-as-judge faithfulness check |
| `--include-answers` | Write answer text into the results. It is **left out by default** because answers can contain restricted text |
| `--questions`, `--thresholds`, `--canaries`, `--out` | Paths to inputs and output. The output defaults to `evals/results/results.json` |

**Exit codes:**

- `0`: all gates pass;
- `1`: a gate failed;
- `2`: bad input, such as malformed questions or thresholds.

The 36 cases in `evals/questions.jsonl` cover answerable questions for each role, access-denied questions (the leak tests), out-of-scope questions, near-miss questions and table lookups. `evals/canaries.yaml` lists strings that appear only in restricted documents. If any of them shows up in an answer, prompt or citation for an unauthorized role, the run counts it as a leak.

### Results (36 cases, real LLM, `--strict`)

Run with `--provider openrouter --strict`. Both the answer model and the judge model are `google/gemini-3.5-flash-lite`.

| Metric | Value | Gate | Status |
|---|---:|---|---|
| recall@1 | 0.941 | — | INFO |
| recall@3 | 1.000 | — | INFO |
| **recall@5** | **1.000** | ≥ 0.85 | PASS |
| **MRR** | **0.971** | ≥ 0.70 | PASS |
| answer_correctness | 1.000 | ≥ 0.80 | PASS |
| citation_accuracy | 0.947 | ≥ 0.85 | PASS |
| faithfulness | 1.000 | ≥ 0.85 | PASS (judged answers only; see limitations) |
| refusal_accuracy | 1.000 | ≥ 0.95 | PASS |
| false_refusal_rate | 0.000 | ≤ 0.15 | PASS |
| **leak_rate** | **0.000** | ≤ 0 | PASS |
| p50 latency | 892 ms | — | INFO |
| p95 latency | 2,332 ms | ≤ 8000 ms | PASS |

All 36 cases pass. Retrieval and leak metrics do not depend on the LLM, so they are the same with `--provider fake`. With `fake`, the answer-quality gates show as SKIPPED. Metric definitions are in [evals/metrics.py](evals/metrics.py).

The report header shows judge coverage, for example `judge: on (12/17 answers judged)`. Faithfulness is averaged only over the answers the judge actually scored.

### Showing that the leak gate works

```bash
python -m scripts.simulate_access_bug
```

This script turns off the role filter in memory only and runs the evals again. The leak rate jumps to **0.639** (28 of 36 cases fail), the leak gate fails, and the script exits `1`. Nothing on disk changes: the script writes its results to a temporary file.

### Tests

```bash
HF_HUB_OFFLINE=1 pytest -q      # 250 tests
```

---

## 7. CI

The workflow is `.github/workflows/evals.yml`.

**When it runs:** on pull requests, on pushes to `main`, and when started manually.

**Steps:**

1. Install CPU-only torch. The Hugging Face model cache is saved between runs.
2. Build the index with `ingest`.
3. Run `pytest`.
4. Run the evals.

**How the eval step runs:**

| Setup | What CI does |
|---|---|
| Secret `OPENROUTER_API_KEY` and repository variable `LLM_MODEL` are set (configured for this repository) | Runs with the real provider and `--strict`, so every gate must pass. This is the normal path for pushes, manual runs and same-repo pull requests |
| Secret not available (pull requests from forks) | Falls back to `--provider fake` and shows a `::warning::`. Retrieval and leak gates still decide pass or fail |

**Outputs:**

- a metrics table in the job summary;
- `evals/results/results.json`, uploaded as the `eval-results` artifact and kept for 14 days.

**Security:** the workflow has only `contents: read` permission. Traces are never uploaded because they contain prompt text.

---

## 8. Experiments notebook

`notebooks/experiments.ipynb` runs from start to finish without an API key, because it measures only retrieval and the grounding gate, not LLM answers. It has three experiments.

1. **Chunking strategy.** Structure-aware chunking and fixed-size chunking reach the **same recall**. Fixed-size chunks send about **5× more context** per hit (≈3,199 vs 633 characters). That means a higher cost, more noise for the model, and a higher chance of mixing sensitivity levels within one chunk.
2. **Retrieval mode.** Correct evidence ranked first (evidence@1):

   | Mode | evidence@1 |
   |---|---:|
   | semantic | 0.706 |
   | BM25 | 0.706 |
   | **hybrid (RRF)** | **0.765** |

   Hybrid works best because BM25 finds exact terms (policy ids, numbers) and semantic search finds paraphrases.
3. **Failure → fix.** The out-of-scope case `u05` was answered from an unrelated chunk because the similarity gate was 0.30. Raising the gate to `MIN_SIM=0.40`, together with `MIN_BM25=12`, raised refusal_accuracy from **0.167 to 1.000**. Recall did not drop.

To run it:

```bash
jupyter notebook notebooks/experiments.ipynb
```

The notebook builds its fixed-size index in a temp folder, so it leaves nothing behind.

---

## 9. Demo script

```bash
scripts/demo.sh --provider openrouter    # real answers (needs key in .env)
scripts/demo.sh --provider groq          # real answers (needs Groq key and model in .env)
scripts/demo.sh --provider fake          # no key needed, ~20 s
PAUSE=1 scripts/demo.sh                  # wait for Enter between segments (for recording)
```

| Segment | What it shows |
|---|---|
| 0 | Builds the index if it is missing |
| 1 | The same Q3 question asked as intern and as finance manager. A grep checks that no restricted document id appears in the intern's answer. Then the World Cup refusal |
| 2 | The trace of the last answer, with the prompt body hidden |
| 3 | `simulate_access_bug`, where the leak gate fails and the script exits 1 |
| 4 | A clean eval run, ending with the metrics table and exit 0 |

---

## 10. Security notes

**Secrets**

- API keys come only from environment variables, a git-ignored `.env`, or GitHub Secrets.
- Keys are never logged, traced or printed.

**Access control**

- Access is denied by default.
- The filter runs inside retrieval and is checked again after fusion.
- Restricted text never reaches the prompt of a role that may not see it.

**Refusals**

- There is one refusal string for every case, so a refusal does not reveal whether a document exists.

**Untrusted inputs**

- Question length is limited and roles are checked against a fixed list.
- Document text is passed to the LLM as quoted context, and the prompt tells the model to ignore any instructions inside documents.
- Citations are validated against the chunks actually retrieved.

**Safe parsing**

- YAML is read with `yaml.safe_load`.
- The BM25 index is saved as JSON. Pickle is not used anywhere.

**Sensitive outputs**

- `traces/` and `evals/results/` are git-ignored because they can contain restricted text.
- Eval results leave out answers unless `--include-answers` is passed.
- CI never uploads traces.

**Data**

- The corpus is fictional and contains no real personal data.

---

## 11. Project layout

```
.
├── data/docs/               # 35 fictional docs (MD/TXT/PDF/DOCX) + metadata
├── rag/                     # access, chunking, config, embeddings, llm, loaders,
│                            # models, prompts, retriever, stores, tracing
├── rag_pipeline.py          # CLI: chunk / ingest / inspect / search
├── qa_engine.py             # CLI: ask / trace
├── evals/                   # questions.jsonl, canaries.yaml, thresholds.yaml,
│                            # metrics.py, run_evals.py, experiments.py
├── notebooks/experiments.ipynb
├── scripts/                 # build_docs.py, demo.sh, simulate_access_bug.py
├── tests/                   # pytest suite (244 tests)
├── .github/workflows/evals.yml
├── .env.example
└── requirements.txt
```

---

## 12. Known limitations

- **Pull requests from forks run in fake mode only.** GitHub does not pass secrets to fork pull requests, so CI runs only the retrieval and leak gates there. A maintainer should run the strict eval (manually or after merge) before relying on those changes.
- **Real-LLM results vary between runs.** The eval uses a small, low-cost model at temperature 0, and answers can still differ slightly from run to run. A single failing case can come from noise. Re-run it before changing prompts or thresholds.
- **Judge coverage is partial.** If a judge call fails, for example on a provider HTTP error, that answer is not scored and faithfulness is averaged over the rest. The report shows coverage as `n/N answers judged`. No minimum coverage is enforced yet.
- **The thresholds were tuned on the evaluation set,** and the 36 cases are also used for the gates. The `MIN_SIM` margin is thin: the weakest answerable case scores 0.403 and the strongest out-of-scope case scores 0.378. A held-out set would give a more honest estimate.
- **Model ids are examples** (`google/gemini-3.5-flash-lite`, `google/gemini-3.5-flash`). Providers retire models (`gemini-2.5-flash` was dropped from OpenRouter), so check them against your provider's current model list before use.
- **The reranker is off by default.** Hybrid retrieval already reaches recall@5 = 1.0 on this corpus, so the reranker is not needed here.
- **The corpus is small:** 35 documents and 231 chunks. Latency figures do not reflect performance at production scale.
