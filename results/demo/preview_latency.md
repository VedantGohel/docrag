### Search preview latency (GET /retrieve; the served corpus and models)

Run `69f1d41182b637c2`; 397 distinct queries from 20 questions, as typed (prefixes of 3+ words).

| timed by | requests | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| client (HTTP, one at a time) | 300 | 373.6 | 471.5 | 911.1 |
| server (`/metrics`, last 1,000) | 303 | 367.2 | 466.4 | - |
