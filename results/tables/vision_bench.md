# Page embedders on the GPU

24 pages spread over the pipeline B/C documents; the full corpus has 6,447 pages. Time per page after loading and one warm-up page.

| candidate | status | s/page | full corpus | NaN/inf pages | patches/page | GPU peak GiB |
|---|---|---|---|---|---|---|
| colsmol-256m float32 (single) | ok | 1.637 | 2.93 h | 0 | 1139.0 | [3.83, 0.0] |
| colqwen2.5 float32 (auto) | ok | 2.401 | 4.3 h | 0 | 755.0 | [8.15, 7.89] |

Selected for every later GPU use (float32 first, then the fastest working): colsmol-256m: colsmol-256m float32 (single); colqwen2.5: colqwen2.5 float32 (auto).

Superseded by a later benchmark of the same embedder (kept on record, not selected):
- colqwen2.5 float32 (auto): error: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:1 and cuda:0!
- colqwen2.5 float16 (single): ok
