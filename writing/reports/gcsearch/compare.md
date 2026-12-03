### Offline (pretraining data only, final checkpoint)

| method | random goals | demo goals (+5 decisions) |
|---|---|---|
| CRL | 1.0 ± 0.8 (n=3) | 18.3 ± 0.8 (n=3) |
| DreamerV3 | 0.0 ± 0.0 (n=3) | 0.0 ± 0.0 (n=3) |
| GCBC | 1.3 ± 0.6 (n=3) | 25.2 ± 2.4 (n=3) |
| Flow GCBC | 3.0 ± 0.4 (n=3) | 24.8 ± 0.8 (n=3) |
| GCIQL | 0.8 ± 0.2 (n=3) | 24.3 ± 1.2 (n=3) |
| gcsearch [search] | 3.2 ± 1.4 (n=3) | 32.3 ± 2.5 (n=3) |
| gcsearch [q_rerank] | 2.5 ± 0.4 (n=3) | 34.8 ± 0.9 (n=3) |
| gcsearch [policy] | 0.7 ± 0.6 (n=3) | 26.7 ± 1.3 (n=3) |
| HIQL | 0.5 ± 0.4 (n=3) | 17.5 ± 0.8 (n=3) |
| SAC+HER | 0.3 ± 0.5 (n=3) | 0.8 ± 0.5 (n=3) |

### Online serial practice: start

| method | random goals | demo goals (+5 decisions) |
|---|---|---|
| DreamerV3 | 0.0 ± 0.0 (n=3) | 0.0 ± 0.0 (n=3) |
| DreamerV3 (UTD 250) | 0.0 ± 0.0 (n=3) | 0.0 ± 0.0 (n=3) |
| GCIQL | 0.5 ± 0.4 (n=3) | 23.5 ± 0.8 (n=3) |
| gcsearch [policy] | 1.5 ± 0.0 (n=3) | 24.0 ± 0.0 (n=3) |
| gcsearch [q_rerank] | 3.3 ± 0.8 (n=3) | 36.3 ± 0.9 (n=3) |
| gcsearch [search] | 3.0 ± 0.4 (n=3) | 32.7 ± 0.6 (n=3) |
| gcsearch_utd250 | 1.5 ± 0.0 (n=3) | 24.0 ± 0.0 (n=3) |
| gcsearch_utd250 [q_rerank] | 3.3 ± 0.8 (n=3) | 36.3 ± 0.9 (n=3) |
| gcsearch_utd250 [search] | 3.0 ± 0.4 (n=3) | 32.7 ± 0.6 (n=3) |
| GCSL | 1.0 ± 0.4 (n=3) | 23.8 ± 1.0 (n=3) |
| SAC+HER | 0.0 ± 0.0 (n=3) | 4.2 ± 0.2 (n=3) |
| SAC+HER (UTD 250) | 0.0 ± 0.0 (n=3) | 4.2 ± 0.2 (n=3) |

### Online serial practice: after practice

| method | random goals | demo goals (+5 decisions) |
|---|---|---|
| DreamerV3 | 0.0 ± 0.0 (n=3) | 0.5 ± 0.4 (n=3) |
| DreamerV3 (UTD 250) | 0.0 ± 0.0 (n=3) | 0.0 ± 0.0 (n=3) |
| GCIQL | 0.3 ± 0.2 (n=3) | 16.7 ± 3.0 (n=3) |
| gcsearch [policy] | 0.7 ± 0.2 (n=3) | 21.8 ± 1.4 (n=3) |
| gcsearch [q_rerank] | 4.2 ± 1.0 (n=3) | 35.0 ± 0.8 (n=3) |
| gcsearch [search] | 3.5 ± 1.5 (n=3) | 32.3 ± 1.2 (n=3) |
| gcsearch_utd250 | 0.2 ± 0.2 (n=3) | 21.0 ± 1.8 (n=3) |
| gcsearch_utd250 [q_rerank] | 3.2 ± 0.9 (n=3) | 33.2 ± 0.6 (n=3) |
| gcsearch_utd250 [search] | 2.2 ± 0.5 (n=3) | 26.3 ± 1.3 (n=3) |
| GCSL | 0.3 ± 0.2 (n=3) | 20.0 ± 1.6 (n=3) |
| SAC+HER | 4.3 ± 1.6 (n=3) | 7.2 ± 3.5 (n=3) |
| SAC+HER (UTD 250) | 40.5 ± 21.8 (n=3) | 24.2 ± 15.9 (n=3) |
