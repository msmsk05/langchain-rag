# Technical Knowledge Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers technical questions about LangChain using the FreshStack October 2024 dataset.

The assistant retrieves relevant documentation and source-code chunks, generates grounded answers using Azure OpenAI GPT-5-mini, and cites supporting document identifiers so responses can be verified.

---

# Overview

This project was built as a take-home assignment to evaluate:

- Retrieval quality
- Grounded answer generation
- Source citation quality
- Evaluation methodology
- Engineering decisions and trade-offs

The system answers technical LangChain questions using only the provided corpus and does not use web search during question answering.

---

# Architecture

```text
FreshStack LangChain Corpus
           │
           ▼
Azure OpenAI
text-embedding-3-small
           │
           ▼
FAISS Vector Index
           │
           ▼
Dense Retrieval
           │
           ▼
GPT-5-mini
           │
           ▼
Answer + Citations
```

---

# Dataset

## Corpus

FreshStack October 2024

```text
freshstack/corpus-oct-2024
config: langchain
```

Corpus size:

```text
49,514 chunks
```

Each chunk contains:

- document identifier
- chunk text
- metadata
- source URL

## Evaluation Dataset

```text
freshstack/queries-oct-2024
config: langchain
```

Evaluation set size:

```text
203 questions
```

Each evaluation record contains:

- Stack Overflow question
- Accepted answer
- Nuggets
- Relevance judgments

---

# Models

## Embedding Model

Azure OpenAI

```text
text-embedding-3-small
```

Characteristics:

```text
Dimension: 1536
Provider: Azure OpenAI
```

Reasons for selection:

- Low cost
- Strong retrieval quality
- Fast embedding generation
- Easy Azure integration

---

## Generation Model

Azure OpenAI

```text
gpt-5-mini
```

Reasons for selection:

- Available in Azure environment
- Good grounding capability
- Low inference cost
- Fast response times

---

# Project Structure

```text
.
├── app
│   ├── config.py
│   ├── dataset_loader.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── bm25_retriever.py
│   ├── generator.py
│   └── rag.py
│
├── evaluation
│   └── retrieval_metrics.py
│
├── scripts
│   ├── generate_embeddings_batched.py
│   ├── merge_batches.py
│   ├── build_faiss_index.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_bm25.py
│   └── evaluate_answers.py
│
├── data
│   └── index
│
├── main.py
├── results.md
├── requirements.txt
└── .env.example
```

---

# Installation

## Create Virtual Environment

### Windows PowerShell

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

---

## Install Dependencies
The project dependencies are listed in requirements.txt.

An exact environment used for experimentation is captured in requirements.lock.txt.

```powershell
pip install -r requirements.txt
```

---

# Configuration

Create:

```text
.env
```

Example:

```env
AZURE_OPENAI_API_KEY=

AZURE_OPENAI_ENDPOINT=

AZURE_OPENAI_API_VERSION=2024-02-15-preview

AZURE_OPENAI_DEPLOYMENT=gpt-5-mini

AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
```

---

# Building the Index

## Generate Embeddings

```powershell
python -m scripts.generate_embeddings_batched
```

This generates embeddings in batches and stores them safely on disk.

Output:

```text
data/index/batches/
```

---

## Merge Embeddings

```powershell
python -m scripts.merge_batches
```

Outputs:

```text
data/index/embeddings.npy
data/index/metadata.pkl
```

---

## Build FAISS Index

```powershell
python -m scripts.build_faiss_index
```

Output:

```text
data/index/index.faiss
```

---

# Running the Assistant

Start the CLI:

```powershell
python main.py
```

Example:

```text
Question:
What is RunnableLambda?
```

Response:

```text
Answer:
...

Sources:
...
```

---

# Retrieval Strategy

The primary retrieval system uses:

```text
Azure OpenAI Embeddings
+
FAISS
```

Retrieval process:

```text
User Question
      │
      ▼
Question Embedding
      │
      ▼
FAISS Search
      │
      ▼
Top K Chunks
      │
      ▼
GPT-5-mini
```

Additional filtering:

- Template-file chunks are removed
- Repository allowlists are not used

The repository-filter experiment showed that restricting retrieval to LangChain and LangChainJS, or to a larger repository allowlist, reduced holdout retrieval quality. The complete LangChain corpus configuration produced the strongest results.

---

# Evaluation

## Retrieval Metrics

Implemented metrics:

- Recall@5
- Recall@10
- Recall@20
- Hit@5
- Hit@10
- Hit@20
- Mean Reciprocal Rank (MRR)

---

## Holdout Methodology

The 203 FreshStack evaluation questions are split deterministically using seed 42:

- Development: 81 questions
- Validation: 41 questions
- Holdout: 81 questions

The holdout partition is stored in `evaluation/splits.json`. Development and validation questions may be used to tune implementation choices. Holdout questions are used only for final reporting.

The repository-filter experiment used 81 holdout questions, a dense candidate pool of 100, a final top-K depth of 20, and template-file removal in every configuration.


## Holdout Answer Evaluation

Evaluation was performed on 81 holdout questions.

| Metric | Result |
|----------|----------|
| Nugget Coverage | 55.58% |
| Nuggets Covered | 195 / 272 |
| Supported Claim Rate | 86.16% |
| Unsupported Claim Rate | 13.84% |
| Citation Precision | 83.11% |
| Citation Recall | 80.38% |

A failure analysis found:

- Retrieval failures: 37
- Generation failures: 4

This indicates retrieval quality is the primary bottleneck of the system.


---

## Final Dense Retrieval Results

The final configuration searches the complete LangChain corpus configuration without repository allowlisting and excludes template-file chunks.

| Metric | Score |
|---|---:|
| Recall@5 | 0.1079 |
| Recall@10 | 0.1340 |
| Recall@20 | 0.1930 |
| Hit@5 | 0.5185 |
| Hit@10 | 0.5432 |
| Hit@20 | 0.6296 |
| MRR | 0.3560 |

---

## Holdout BM25 Baseline

The BM25 baseline uses the same holdout set and template-file exclusion.

| Metric | Score |
|---|---:|
| Recall@5 | 0.0398 |
| Recall@10 | 0.0548 |
| Recall@20 | 0.0747 |
| Hit@5 | 0.2346 |
| Hit@10 | 0.3333 |
| Hit@20 | 0.4444 |
| MRR | 0.1660 |

Dense retrieval outperformed BM25 on the 81-question holdout set.

---

## Confidence Intervals

Per-question retrieval metrics are bootstrap-evaluable using 10,000 resamples and seed 42. The current JSON artifacts should be used for exact per-question results and aggregate means. The repository does not yet contain final bootstrap confidence intervals for the no-filtering repository-filter experiment, so confidence intervals are not reported as measured values to avoid presenting point estimates as intervals.

---

## Repository Filtering Experiment

| Configuration | Recall@5 | Recall@10 | Recall@20 | Hit@5 | Hit@10 | Hit@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| LangChain + LangChainJS | 0.0644 | 0.0889 | 0.1362 | 0.3951 | 0.4321 | 0.5309 | 0.2547 |
| Expanded allowlist | 0.1006 | 0.1282 | 0.1789 | 0.5062 | 0.5432 | 0.6173 | 0.3449 |
| No repository filtering | **0.1079** | **0.1340** | **0.1930** | **0.5185** | **0.5432** | **0.6296** | **0.3560** |

No repository filtering was the strongest configuration. Repository allowlisting removed relevant evidence from repositories including Chroma, Transformers, Azure OpenAI, OpenAI Cookbook, and LlamaIndex.

The 20-question figures previously reported by the project were exploratory and are not final headline results.

---

# Qualitative Evaluation

Manual review was performed on 10 benchmark questions.

## Strong Performance

The system produced strong answers for:

- RunnableLambda
- Chroma similarity scores
- Unstructured document loader issues
- Mac M1 deployment questions

Characteristics:

- Correct retrieval
- Grounded answers
- Relevant citations

---

## Failure Cases

Observed retrieval failures:

### NodeJS OpenAI Configuration

Expected:

```text
modelName
```

Retrieved:

```text
ChatOpenAI examples
```

---

### Dolly Configuration

Expected:

```text
return_full_text=True
```

Retrieved:

```text
Databricks deployment documentation
```

---

### Clarifying Question Agent

Expected:

```text
Human tool example
```

Retrieved:

```text
General agent architecture
```

---

## Answer and Citation Evaluation

## Answer Evaluation

A full answer evaluation was run over all 81 holdout questions using the following methodology:

- Each answer was generated with the retrieved top-10 chunks.
- Nugget coverage was measured by lexical token overlap with a 45% per-nugget threshold.
- Gold retrieval was defined as overlap between retrieved document IDs and nugget relevant-corpus IDs.
- Retrieval failure was recorded when no gold chunk was retrieved.
- Generation failure was recorded when a gold chunk was retrieved but nugget coverage remained below the threshold.
- Abstentions were detected from explicit insufficiency language.

| Metric | Result |
|---|---:|
| Holdout questions | 81 |
| Average nugget coverage | 55.58% |
| Nuggets covered | 195 / 272 |
| Supported claim rate | 86.16% |
| Unsupported claim rate | 13.84% |
| Correct abstention rate | 6.17% |
| Incorrect abstention rate | 2.47% |

Failure classification from the 81-question output:

- Success: 40
- Retrieval failure: 37
- Generation failure: 4

The majority of classified failures were therefore retrieval failures, not generation failures.

## Citation Evaluation

Citation support was evaluated with Azure OpenAI GPT-5-mini for 80 questions. One question fell back to the repository's lexical citation-support implementation after Azure filtering rejected its judge request.

| Metric | Azure judge mean | Gold-corpus overlap mean |
|---|---:|---:|
| Citation precision | 83.11% | 21.27% |
| Citation recall | 80.38% | 10.71% |

The judge-reported values measure the Azure judge's claim-level citation support assessment. The gold-corpus-overlap values are mechanically computed by comparing cited document IDs with FreshStack relevant-corpus IDs. The lower overlap values show that LLM judge support and gold relevance are not identical measures.

Claim counts:

- Supported claims: 548
- Unsupported claims: 88
- Supported claim rate: 86.16%
- Unsupported claim rate: 13.84%

The per-question output is in `evaluation/results/citation_holdout.jsonl`. Aggregate values are in `evaluation/results/citation_summary.json`.

Known limitations:

- Nugget coverage uses lexical token overlap, not semantic equivalence.
- One citation judgment used lexical fallback instead of the Azure judge.
- Azure judge scores are subject to judge bias and should be manually calibrated.
- Citation precision and recall should not be presented as independent semantic correctness measurements.

---

# Reproduce the Evaluation

Create the deterministic split:

```powershell
python -m evaluation.splits --output evaluation/splits.json
```

Run the repository-filter experiment:

```powershell
python -m scripts.run_retrieval_filter_experiment --splits evaluation/splits.json --output evaluation/results/retrieval_filter_experiment.json --markdown evaluation/results/retrieval_filter_experiment.md
```

Run the existing holdout retrieval benchmark:

```powershell
python -m scripts.run_retrieval_benchmark --splits evaluation/splits.json --output evaluation/results/retrieval_holdout.json
```

Run answer and citation evaluation:

```powershell
python -m scripts.evaluate_answers --splits evaluation/splits.json --output evaluation/results/citation_holdout.jsonl --limit 20
```

Adding `--llm-judge` enables the Azure OpenAI LLM citation judge. Hugging Face public-dataset access may not require a token, but the Azure credentials in `.env` are required for answer generation and LLM judging.

---

# Limitations

## Retrieval Coverage

The largest source of error is retrieval quality rather than answer generation quality.

When the correct evidence is retrieved:

```text
GPT-5-mini generally answers correctly.
```

---

## Exact Configuration Questions

Questions requiring exact identifiers are challenging:

Examples:

```text
modelName
return_full_text
```

Potential improvements:

- Hybrid Retrieval
- Query Expansion
- Cross-Encoder Reranking

---

## Corpus Composition

The LangChain configuration contains content from multiple repositories:

- LangChain
- LangChainJS
- LlamaIndex
- Transformers
- Chroma
- Azure OpenAI
- OpenAI Cookbook

Repository-level filtering was tested and rejected because relevant evidence was distributed across repositories. Template-file filtering is retained.

---

# Future Improvements

Potential future work:

1. Hybrid Retrieval
   - Dense + BM25

2. BGE Reranker
   - bge-reranker-base

3. Manual calibration of Azure citation judgments

4. Bootstrap confidence intervals for the final no-filtering configuration

5. Semantic or human-verified nugget coverage scoring

6. Hallucination Detection

---

# Key Takeaways

The prototype successfully:

✅ Loads and indexes the LangChain corpus

✅ Retrieves relevant technical documentation

✅ Generates grounded answers using GPT-5-mini

✅ Provides source citations

✅ Supports interactive CLI usage

✅ Includes quantitative retrieval evaluation

The primary bottleneck is retrieval coverage. Most observed answer failures were caused by retrieval misses rather than generation errors.

## Key Findings

- Dense retrieval outperformed BM25 on the 81-question holdout set.
- No repository filtering produced the strongest dense retrieval result.
- Repository allowlisting removed relevant evidence across the corpus.
- Most observed answer failures are associated with retrieval misses rather than model generation.
- Exact configuration questions such as `modelName` and `return_full_text` remain difficult.