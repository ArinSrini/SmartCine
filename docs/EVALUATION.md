# SmartCine v2 - Offline Evaluation

Dataset: MovieLens-25M (ratings>=4, implicit); 160,740 users, 9,902 movies, 12,251,836 positive interactions.  
Protocol: strong generalisation, temporal 80/20 per held-out user (5,000 test users, 2,000 validation users for hyper-parameter tuning).  
Tuned: EASE λ=1000; fusion weights {'ease': 1, 'svd': 0, 'semantic': 0, 'lexical': 0}.

## Warm-start (top-N ranking over the full 10k catalogue)

| Model | recall@10 ↑ | ndcg@10 ↑ | precision@10 ↑ | f1@10 ↑ | hit@10 ↑ | mrr@20 ↑ | recall@20 ↑ | coverage@10 ↑ | novelty@10 ↑ | ils@10 ↓ | personalization@10 ↑ | gini@10 ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.0019 | 0.0017 | 0.0017 | 0.0018 | 0.0166 | 0.0052 | 0.0023 | 0.9937 | 15.4181 | 0.5638 | 0.9990 | 0.2467 |
| Popularity | 0.0662 | 0.0609 | 0.0475 | 0.0553 | 0.2962 | 0.1326 | 0.0919 | 0.0076 | 7.9846 | 0.5970 | 0.4322 | 0.9983 |
| SmartCine v1 (CountVec+cosine) | 0.0049 | 0.0045 | 0.0027 | 0.0034 | 0.0234 | 0.0103 | 0.0073 | 0.1213 | 16.3395 | 0.5964 | 0.8647 | 0.9850 |
| Content TF-IDF | 0.0368 | 0.0359 | 0.0257 | 0.0302 | 0.2032 | 0.0902 | 0.0454 | 0.2816 | 13.0724 | 0.6181 | 0.9631 | 0.9432 |
| Content semantic (bge-small) | 0.0127 | 0.0120 | 0.0086 | 0.0103 | 0.0808 | 0.0344 | 0.0194 | 0.1511 | 14.1327 | 0.6755 | 0.8568 | 0.9810 |
| ItemKNN (cosine) | 0.1094 | 0.0998 | 0.0750 | 0.0890 | 0.4218 | 0.1970 | 0.1452 | 0.0610 | 8.7298 | 0.5996 | 0.8673 | 0.9911 |
| PureSVD (k=64) | 0.1201 | 0.1106 | 0.0845 | 0.0992 | 0.4918 | 0.2239 | 0.1625 | 0.0752 | 9.4966 | 0.5942 | 0.9594 | 0.9767 |
| EASE^R (lambda=1000) | 0.1386 | 0.1246 | 0.0946 | 0.1125 | 0.5254 | 0.2422 | 0.1905 | 0.1467 | 9.3590 | 0.5931 | 0.9442 | 0.9705 |
| EASE^R top-150 sparsified (shipped) | 0.1359 | 0.1228 | 0.0925 | 0.1101 | 0.5216 | 0.2420 | 0.1888 | 0.1331 | 9.3213 | 0.5930 | 0.9410 | 0.9726 |
| SmartCine v2 Hybrid (RRF, tuned weights) | 0.1359 | 0.1228 | 0.0925 | 0.1101 | 0.5216 | 0.2420 | 0.1888 | 0.1331 | 9.3213 | 0.5930 | 0.9437 | 0.9726 |
| SmartCine v2 Hybrid + DPP (θ=0.9) | 0.1359 | 0.1228 | 0.0926 | 0.1101 | 0.5216 | 0.2426 | 0.1884 | 0.1330 | 9.3190 | 0.5919 | 0.9416 | 0.9726 |
| SmartCine v2 Hybrid + DPP (θ=0.7) | 0.1357 | 0.1219 | 0.0927 | 0.1102 | 0.5242 | 0.2419 | 0.1884 | 0.1329 | 9.3279 | 0.5857 | 0.9417 | 0.9724 |
| SmartCine v2 Hybrid + DPP (θ=0.5) | 0.1317 | 0.1189 | 0.0903 | 0.1071 | 0.5212 | 0.2400 | 0.1867 | 0.1339 | 9.3514 | 0.5771 | 0.9417 | 0.9722 |
| SmartCine v2 Hybrid + MMR (λ=0.7) | 0.1363 | 0.1229 | 0.0929 | 0.1105 | 0.5236 | 0.2427 | 0.1888 | 0.1329 | 9.3190 | 0.5916 | 0.9409 | 0.9726 |

## Cold-start (ranking among 10% of movies never seen by the CF models; 3,052 users)

| Model | recall@10 | ndcg@10 | hit@10 | recall@20 |
|---|---|---|---|---|
| Random | 0.0068 | 0.0048 | 0.0220 | 0.0167 |
| Popularity (TMDB votes) | 0.0951 | 0.0583 | 0.1782 | 0.1863 |
| SmartCine v1 (CountVec+cosine) | 0.0194 | 0.0103 | 0.0419 | 0.0375 |
| Content semantic (bge-small) | 0.0354 | 0.0198 | 0.0754 | 0.0675 |
| CB2CF bridge (ours) | 0.1921 | 0.1061 | 0.3172 | 0.3035 |
| CB2CF + semantic (RRF) | 0.1577 | 0.0892 | 0.2824 | 0.2843 |

Metrics: recall@k = hits / min(k, |targets|); ILS = mean pairwise cosine similarity of item embeddings inside a list (lower = more diverse); novelty = mean self-information −log2 p(item); personalization = 1 − mean list overlap between random user pairs; Gini = exposure inequality across the catalogue.
