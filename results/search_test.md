215 test queries

| Search | NDCG@10 | Gain over keywords (95% interval) | NDCG@10, rated only | Time |
|---|---|---|---|---|
| keywords only | 0.751 |  | 0.817 | 31 ms |
| embeddings only | 0.753 | +0.002 (-0.023 to +0.027) | 0.813 | 32 ms |
| both mixed | 0.794 | +0.043 (+0.025 to +0.062) | 0.835 | 32 ms |
| both + reranker | 0.801 | +0.050 (+0.031 to +0.070) | 0.849 | 249 ms |
| both + reranker before training | 0.798 | +0.047 (+0.026 to +0.069) | 0.845 | 249 ms |

both + reranker vs both mixed: +0.007 (-0.003 to +0.017), rated only +0.015 (+0.008 to +0.021)
both + reranker vs both + reranker before training: +0.003 (-0.006 to +0.014), rated only +0.004 (-0.001 to +0.010)
