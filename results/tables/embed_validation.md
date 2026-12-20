# GPU vs CPU embeddings

Cosine between the cached GPU vectors and the same inputs recomputed on the CPU in float32 (threshold 0.9999; pages: mean patch cosine per page, its minimum over the pages; float16 page vectors: their own threshold; worst patch: the lowest single-patch cosine, for information).

| check | n | not cached | NaN/inf | min | mean | worst patch | threshold | passed |
|---|---|---|---|---|---|---|---|---|
| text bge-m3 (max_length 1024) | 400 | 0 | - | 1.000000 | 1.000000 | - | 0.9999 | yes |
| text bge-small (max_length 1024) | 200 | 0 | - | 1.000000 | 1.000000 | - | 0.9999 | yes |
| text e5-base (max_length 1024) | 200 | 0 | - | 1.000000 | 1.000000 | - | 0.9999 | yes |
| pages colsmol-256m | 5 | 0 | - | 1.000000 | 1.000000 | - | 0.9999 | yes |
| pages colqwen2.5 | 5 | 0 | 0 | 1.000000 | 1.000000 | 0.999967 | 0.9999 | yes |

Superseded by a later check of the same embedder (kept on record, not counted): pages colqwen2.5 (float16 vs CPU float32), n=5, min 0.989532, threshold 0.995, passed False.
