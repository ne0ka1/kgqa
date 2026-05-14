# Baseline evaluation report

## Configuration

| Setting | Value |
|---|---|
| Parser `LLM_BACKEND` | `ollama` |
| Parser `LLM_MODEL` | `llama3.2:3b` |
| Explorer `EXPLORER_LLM_BACKEND` | `openai` |
| Explorer model | `gpt-5.4-mini` |
| Explorer `entity_top_k` | `32` |
| Explorer `relation_top_k` (eval flag) | `12` |
| Explorer `max_triples` | `400` |
| Explorer API base | `https://api.openai.com/v1` |
| Explorer enabled | `True` |

## Summary

| Metric | Value |
|---|---|
| Pipeline mean F1 (entity set) | **0.867** |
| Pipeline execute rate (valid + ran) | **1.000** |
| Explorer mean F1 | **0.960** |

## Per-question results

| ID | Pipeline F1 | Exec OK | Explorer F1 |
|---:|---:|---|---:|
| 1 | 1.00 | yes | 1.00 |
| 2 | 1.00 | yes | 1.00 |
| 3 | 1.00 | yes | 1.00 |
| 4 | 1.00 | yes | 1.00 |
| 5 | 1.00 | yes | 1.00 |
| 6 | 1.00 | yes | 1.00 |
| 7 | 1.00 | yes | 1.00 |
| 8 | 1.00 | yes | 0.94 |
| 9 | 1.00 | yes | 1.00 |
| 10 | 1.00 | yes | 1.00 |
| 11 | 1.00 | yes | 1.00 |
| 12 | 1.00 | yes | 1.00 |
| 13 | 1.00 | yes | 0.84 |
| 14 | 1.00 | yes | 1.00 |
| 15 | 1.00 | yes | 1.00 |
| 16 | 1.00 | yes | 1.00 |
| 17 | 1.00 | yes | 0.63 |
| 18 | 1.00 | yes | 0.97 |
| 19 | 0.00 | yes | 1.00 |
| 20 | 0.00 | yes | 1.00 |
| 21 | 1.00 | yes | 0.50 |
| 22 | 1.00 | yes | 1.00 |
| 23 | 1.00 | yes | 1.00 |
| 24 | 1.00 | yes | 0.92 |
| 25 | 1.00 | yes | 1.00 |
| 26 | 1.00 | yes | 1.00 |
| 27 | 1.00 | yes | 1.00 |
| 28 | 0.00 | yes | 1.00 |
| 29 | 0.00 | yes | 1.00 |
| 30 | 1.00 | yes | 1.00 |

### Notes

- **Pipeline** scores compare executed answer entities (after humanized labels) to gold, using lowercased string equality.
- **Explorer** sees only triples incident to lexically retrieved entity seeds (plus a small expansion when the subgraph is tiny), then answers from that text context.
- NELL-betae questions use dataset entity strings (for example `concept_musicartist_whitesnake`) so lexical retrieval keeps the right seeds; small local models may still struggle with strict JSON.
