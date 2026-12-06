# Results Report

## Overview

A retrieval-augmented generation (RAG) assistant was built for answering technical LangChain questions using the FreshStack October 2024 LangChain corpus.

The system retrieves corpus chunks with FAISS and Azure OpenAI embeddings, generates answers with GPT-5-mini, and cites supporting document identifiers. It does not use live web search during question answering.

---

## Architecture

```text
FreshStack LangChain Corpus
           |
           v
Text Embedding
           |
           v
FAISS Vector Index
           |
           v
Dense Retrieval
           |
           v
GPT-5-mini
           |
           v
Answer + Citations
```

---

## Models

### Embedding Model

- Azure OpenAI `text-embedding-3-small`
- 1,536 dimensions

### Generation Model

- Azure OpenAI `GPT-5-mini`

---

## Dataset

### Corpus

- Dataset: `freshstack/corpus-oct-2024`
- Configuration: `langchain`
- Size: 49,514 chunks

The corpus contains documentation and source-code chunks from multiple repositories, including LangChain, LangChainJS, Transformers, Chroma, Azure OpenAI, OpenAI Cookbook, and LlamaIndex.

### Evaluation Dataset

- Dataset: `freshstack/queries-oct-2024`
- Configuration: `langchain`
- Split: test
- Size: 203 questions
- Each question includes an accepted answer, nuggets, and relevant-corpus judgments.

The evaluation questions were partitioned deterministically using seed 42:

- Development: 81 questions
- Validation: 41 questions
- Holdout: 81 questions

Only the 81-question holdout set was used for the final retrieval figures reported here.

---

## Retrieval Evaluation

Retrieval quality was measured with:

- Recall@5
- Recall@10
- Recall@20
- Hit@5
- Hit@10
- Hit@20
- Mean Reciprocal Rank (MRR)

### Holdout BM25 Baseline

The BM25 baseline was evaluated against the same 81-question holdout set.

| Metric | Score |
|---|---:|
| Recall@5 | 0.0398 |
| Recall@10 | 0.0548 |
| Recall@20 | 0.0747 |
| Hit@5 | 0.2346 |
| Hit@10 | 0.3333 |
| Hit@20 | 0.4444 |
| MRR | 0.1660 |

These scores are substantially lower than the final dense-retrieval configuration.

### Final Dense Retrieval Holdout Results

The final dense retrieval configuration searches the complete LangChain corpus configuration, excludes template-file chunks, uses a candidate pool of 100, and returns a final top-K depth of 20.

| Metric | Score |
|---|---:|
| Recall@5 | 0.1079 |
| Recall@10 | 0.1340 |
| Recall@20 | 0.1930 |
| Hit@5 | 0.5185 |
| Hit@10 | 0.5432 |
| Hit@20 | 0.6296 |
| MRR | 0.3560 |

Dense retrieval is therefore the stronger final retrieval baseline.

### Earlier Small-Sample Evaluation

An earlier exploratory evaluation used 20 questions. It reported:

| Metric | Dense | BM25 |
|---|---:|---:|
| Recall@5 | 0.0936 | 0.0417 |
| Recall@10 | 0.1222 | 0.0677 |
| Recall@20 | 0.1411 | Not reported |
| Hit@5 | 0.4500 | 0.2000 |
| Hit@10 | 0.5500 | 0.4000 |
| Hit@20 | 0.6000 | Not reported |
| MRR | 0.2744 | 0.1890 |

This small sample was an exploratory baseline, not the final evaluation. It was not used to select repository filtering or to make final conclusions.

---

## Repository Filtering Experiment

The repository-restriction experiment used the deterministic 81-question holdout set.

Experimental setup:

- Seed: 42
- Holdout questions: 81
- Dense retrieval candidate pool: 100
- Final candidate count: 20
- Template-file chunks excluded in every configuration
- The Hugging Face test split was used, with question IDs selected from the holdout manifest

Three configurations were compared:

1. **LangChain + LangChainJS only**
2. **Expanded allowlist:** LangChain, LangChainJS, Chroma, Transformers, Azure OpenAI, and OpenAI Cookbook
3. **No repository filtering**

### Comparison

| Configuration | Recall@5 | Recall@10 | Recall@20 | Hit@5 | Hit@10 | Hit@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| LangChain + LangChainJS | 0.0644 | 0.0889 | 0.1362 | 0.3951 | 0.4321 | 0.5309 | 0.2547 |
| Expanded allowlist | 0.1006 | 0.1282 | 0.1789 | 0.5062 | 0.5432 | 0.6173 | 0.3449 |
| No repository filtering | **0.1079** | **0.1340** | **0.1930** | **0.5185** | **0.5432** | **0.6296** | **0.3560** |

### Result

No repository filtering produced the best result across every reported metric. It improved over LangChain + LangChainJS-only retrieval on:

- Recall@5: 0.0644 to 0.1079
- Recall@10: 0.0889 to 0.1340
- Recall@20: 0.1362 to 0.1930
- Hit@5: 0.3951 to 0.5185
- Hit@20: 0.5309 to 0.6296
- MRR: 0.2547 to 0.3560

The expanded allowlist improved substantially over the LangChain-only filter, but it still underperformed complete corpus retrieval.

This demonstrates that repository filtering is brittle for this corpus. Relevant evidence is distributed outside the LangChain and LangChainJS repositories, including:

- Chroma
- Transformers
- Azure OpenAI
- OpenAI Cookbook
- LlamaIndex

---

## Qualitative Answer Evaluation

Manual inspection was performed on 10 exploratory benchmark questions.

### Strong Examples

The system produced strong answers for questions about:

- `RunnableLambda`
- Chroma similarity scores
- Unstructured document loaders
- Mac M1 deployment issues

These answers were generally concise and grounded in retrieved evidence.

### Failure Cases

Examples requiring exact configuration names were particularly difficult:

1. Node.js OpenAI configuration
   - Expected: `modelName`
   - Retrieved: an unrelated `ChatOpenAI` example

2. Databricks Dolly configuration
   - Expected: `return_full_text=True`
   - Retrieved: endpoint-formatting documentation

3. Clarifying-question agents
   - Expected: a Human tool and `AgentExecutor` example
   - Retrieved: general agent architecture

The manual examples indicate that retrieval misses are a larger source of answer failure than generation hallucination. However, manual review of 10 examples is not a population-level answer-quality estimate.

---

## Citation Evaluation

A full answer and citation evaluation was performed on all 81 holdout questions.

### Methodology

- Answers were generated using the retrieved top-10 chunks.
- Nugget coverage used lexical token overlap with a 45% coverage threshold per nugget.
- Citation precision and recall were measured by the Azure OpenAI GPT-5-mini judge where available.
- Gold-corpus-overlap precision and recall were also computed directly from cited IDs and nugget relevant-corpus IDs.
- Supported and unsupported claims were counted per generated answer.
- Abstentions were detected from explicit insufficiency language.
- Azure judgment was attempted for all 81 questions.
- 80 questions used Azure GPT-5-mini judgment.
- 1 question used lexical fallback after Azure content filtering rejected the judge request.

### Answer Evaluation

| Metric | Result |
|---|---:|
| Holdout questions | 81 |
| Average nugget coverage | 55.58% |
| Nuggets covered | 195 / 272 |
| Supported claim rate | 86.16% |
| Unsupported claim rate | 13.84% |
| Correct abstention rate | 6.17% |
| Incorrect abstention rate | 2.47% |

Failure classification:

| Outcome | Count |
|---|---:|
| Success | 40 |
| Retrieval failure | 37 |
| Generation failure | 4 |

Retrieval misses accounted for 37 of 41 failures, while generation weakness accounted for 4. Answer failures were therefore primarily associated with retrieval rather than generation.

### Citation-Evaluation Results

| Metric | Azure judge mean | Gold-corpus overlap mean |
|---|---:|---:|
| Citation precision | 83.11% | 21.27% |
| Citation recall | 80.38% | 10.71% |

Claim counts:

- Supported claims: 548
- Unsupported claims: 88

The Azure judge reported higher citation precision and recall than direct gold-corpus overlap. This difference is expected: the gold-corpus overlap metric is mechanically strict, while the judge may recognize direct source support that is not in the nugget relevant-ID set.

Known limitations:

- Nugget coverage is lexical and may miss semantically equivalent answers.
- The Azure judge was unavailable for one filtered question.
- The judge can be biased or inconsistent.
- Gold-corpus overlap is a conservative corpus-ID metric, not a human-supported claim measurement.

Per-question results are available in `evaluation/results/citation_holdout.jsonl`; aggregate values are available in `evaluation/results/citation_summary.json`.

---

## Final Retrieval Recommendation

The final dense retrieval configuration should use:

- No repository allowlist
- Template-file filtering only
- The complete corpus candidate pool
- A final retrieval depth of 10 or 20, depending on the latency and context-budget requirement

Repository allowlisting should not remain in the production retriever. The experiment showed that it removed relevant corpus evidence and materially reduced holdout performance.

Template-file filtering should remain because template examples can add noise without providing the most relevant technical documentation.

Hybrid dense-plus-BM25 retrieval remains the most promising next retrieval improvement, but it should be tested on the validation set rather than tuned on the holdout set.

---

## Limitations

### Retrieval Quality

Dense retrieval remains the primary limitation. The no-filter configuration achieved:

- 0.1930 Recall@20
- 0.6296 Hit@20
- 0.3560 MRR

These figures show useful retrieval but leave substantial room for improvement.

### Exact Parameter Names

Dense retrieval struggles with exact identifiers and highly specific flags, including:

- `modelName`
- `return_full_text`

Lexical exact-match support or hybrid retrieval may improve these cases.

### Corpus and Repository Heterogeneity

The LangChain subset includes code and documentation from many repositories. Removing repositories based on assumed relevance is not reliable and can discard gold evidence.

### Evaluation

The repository now defines a deterministic development/validation/holdout partition. The 81-question holdout should remain untouched during tuning.

The final project conclusions should distinguish:

- A holdout result
- An exploratory small-sample result
- Qualitative answer observations
- Citation-support measurements

Only the holdout figures should be used as headline retrieval results.

Per-question retrieval metrics can be bootstrap resampled with 10,000 resamples and seed 42. The repository does not yet report measured confidence intervals for the final no-filtering configuration, so the tables above are reported as point estimates and must not be presented as interval estimates.

---

## Future Improvements

Potential high-value improvements are:

1. Hybrid dense plus BM25 retrieval
2. Exact-phrase and parameter-name boosting
3. Cross-encoder reranking
4. Structured claim-and-citation output
5. Semantic or human-verified nugget coverage evaluation
6. Manual calibration of citation judgments
7. Query-type and repository-level error analysis
8. Latency and Azure API cost measurements

The highest priority is to improve retrieval coverage and then verify that generated claims are supported by their citations.

---

## Conclusion

The system is a working RAG prototype that loads the FreshStack LangChain corpus, builds a searchable FAISS index, generates grounded answers, and provides source identifiers.

The repository-filtering experiment identified a clear final retrieval strategy:

- Search without repository allowlisting
- Keep template-file filtering
- Use the complete relevant candidate pool

This configuration achieved the best holdout retrieval performance:

- Recall@20: 0.1930
- Hit@20: 0.6296
- MRR: 0.3560

Dense retrieval outperformed BM25 on the holdout baseline. The main limitation remains retrieval coverage, especially for exact API parameters and framework-specific options.
