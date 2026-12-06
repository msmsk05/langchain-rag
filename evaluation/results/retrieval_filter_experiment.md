# Repository Filtering Experiment

Holdout-only dense retrieval comparison. Template-file chunks are excluded in all configurations.

| Configuration | Recall@5 | Recall@10 | Recall@20 | Hit@5 | Hit@10 | Hit@20 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| no_filtering | 0.1079 | 0.1340 | 0.1930 | 0.5185 | 0.5432 | 0.6296 | 0.3560 |
| langchain_langchainjs | 0.0644 | 0.0889 | 0.1362 | 0.3951 | 0.4321 | 0.5309 | 0.2547 |
| expanded_filtering | 0.1006 | 0.1282 | 0.1789 | 0.5062 | 0.5432 | 0.6173 | 0.3449 |

## Recommendation

Use **no repository filtering** for this corpus.

It produced the strongest holdout result: Recall@20=0.1930, Hit@20=0.6296, and MRR=0.3560. It outperformed the langchain/langchainjs-only baseline on every reported metric (MRR 0.2547 vs 0.3560). It also beat the expanded allowlist (MRR 0.3449).

The restriction removes relevant FreshStack evidence because gold nuggets belong to repositories outside langchain/langchainjs. The data is already a LangChain subset; repository allowlisting adds a brittle domain assumption without improving ranking in this benchmark. Template-file filtering remains appropriate and should be kept as a corpus-noise control.

