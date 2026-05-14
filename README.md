# KG NL-to-Logic Prototype

This prototype gives you two concrete pieces for the `KGReasoning` setting:

1. A constrained natural-language-to-logical-form pipeline that can call an LLM and emit grounded JSON.
2. A symbolic validator/executor that loads `KGReasoning`-style datasets and runs the query exactly over triples.

The interface is designed so you can later swap the symbolic executor for BetaE, GQE, or GNN-QE without changing the logical form.
The KG data can be obtained from [KG_data.zip](http://snap.stanford.edu/betae/KG_data.zip).

## Layout

- `kg_pipeline/`: loader, linker, parser, validator, executor, and CLI
- `examples/toy_kg/`: tiny dataset for local sanity checks
- `examples/queries/`: sample logical forms

## Logical Form Schema

The parser targets a constrained recursive JSON AST with these operators:

- `entity`: singleton set containing one entity
- `hop`: one relation traversal from the source node's result set
- `path`: shorthand for `entity` followed by one or more `hop`s
- `and`: set intersection
- `or`: set union
- `diff`: set difference, used as a practical form of negation

Example:

```json
{
  "query": {
    "op": "and",
    "args": [
      {
        "op": "path",
        "anchor": {"name": "alice"},
        "relations": [{"name": "friend", "direction": "forward"}]
      },
      {
        "op": "path",
        "anchor": {"name": "paris"},
        "relations": [{"name": "lives_in", "direction": "reverse"}]
      }
    ]
  }
}
```

This query means: entities that are friends of `alice` and also live in `paris`.

## Dataset Expectations

Point the CLI at a dataset root containing:

- `train.txt`
- optionally `valid.txt`, `test.txt`
- `ent2id.pkl` or `ent2id.json`
- `id2ent.pkl` or `id2ent.json`
- `rel2id.pkl` or `rel2id.json`
- `id2rel.pkl` or `id2rel.json`

Triple files may contain either integer IDs or raw names. The loader accepts tab-separated or whitespace-separated triples.

## Quick Start

Validate and execute the sample query on the toy dataset:

```bash
python3 -m kg_pipeline.cli validate \
  --kg-root examples/toy_kg \
  --query-file examples/queries/friends_in_paris.json

python3 -m kg_pipeline.cli execute \
  --kg-root examples/toy_kg \
  --query-file examples/queries/friends_in_paris.json
```

Run the parser end to end:

```bash
python3 -m kg_pipeline.cli run \
  --kg-root examples/toy_kg \
  --question "Which people are friends of alice and live in paris?"
```

## LLM Parsing

The parser calls a chat model and expects a JSON object with your logical form.

### Local model via Ollama (default)

By default the parser uses **Ollama** with model **`llama3.2:latest`** when `LLM_BACKEND` is unset. If `LLM_MODEL` is set to a **cloud API** name (for example `gpt-5.4-mini` for OpenAI), it is **not** sent to Ollama; use **`OLLAMA_MODEL`** for the local tag (or leave both unset for `llama3.2:latest`). Install [Ollama](https://ollama.com/) and pull the model, then run:

```bash
# optional: export OLLAMA_MODEL=llama3.2:3b
# optional: export LLM_MODEL=llama3.2:3b   # only if it matches an Ollama library name
# optional: export OLLAMA_HOST=http://127.0.0.1:11434

python3 -m kg_pipeline.cli run \
  --kg-root examples/toy_kg \
  --question "Which people are friends of alice and live in paris?"
```

No API key is used for Ollama. The parser first retrieves candidate entities and relations from the dataset, then asks the LLM to emit JSON using only those candidates. The validator resolves names to IDs and checks whether the result is executable.

### OpenAI-compatible API

Set:

- `LLM_BACKEND=openai`
- `LLM_API_KEY`
- `LLM_MODEL`
- `LLM_API_BASE` if you are not using the default `https://api.openai.com/v1`

Example:

```bash
export LLM_BACKEND=openai
export LLM_API_KEY=...
export LLM_MODEL=...

python3 -m kg_pipeline.cli parse \
  --kg-root /path/to/KGReasoning/data \
  --question "Which countries border Germany and contain Berlin?" \
  --strict-kgreasoning
```

## Baseline comparison and report

This repo includes a second baseline, **explorer**: the same lexical candidates are used to collect incident triples as plain text, and a separate LLM answers directly from that subgraph (no symbolic JSON query). Configure it with `EXPLORER_LLM_*` so you can keep the parser on Ollama while pointing the explorer at a larger remote model:

- `EXPLORER_LLM_BACKEND` — `openai` (default) or `ollama`
- `EXPLORER_LLM_API_KEY`, optional `EXPLORER_LLM_MODEL`, `EXPLORER_LLM_API_BASE` (OpenAI-style; API key falls back to `LLM_API_KEY` if unset). When `EXPLORER_LLM_MODEL` is unset, the explorer uses **`gpt-5.4-mini`** (not `LLM_MODEL`, so local parser tags do not leak into the explorer call).
- Explorer uses **`entity_top_k=32`** by default for retrieval; answers are **fuzzy-matched** back to triple/candidate vocabulary before scoring.
- For Ollama explorer: set backend to `ollama` and set an Ollama tag via `EXPLORER_OLLAMA_MODEL`, `OLLAMA_MODEL`, or `EXPLORER_LLM_MODEL` if it is a local model name (optional `EXPLORER_OLLAMA_HOST`)

The default eval reads **`eval/nell_betae_qa_pairs.json`** (30 questions, gold answers derived from **NELL-betae** `train.txt`) and writes `reports/baseline_eval_last.json` plus `reports/baseline_eval.md`:

```bash
export EXPLORER_LLM_API_KEY=...
# optional: export EXPLORER_LLM_MODEL=gpt-5.4-mini   # default if omitted

python3 scripts/run_baseline_eval.py
```

Pipeline-only (no explorer calls):

```bash
python3 scripts/run_baseline_eval.py --skip-explorer
```

For the small toy KG, use `--kg-root examples/toy_kg --qa-file eval/toy_qa_pairs.json` instead.

## Notes

- `strict-kgreasoning` enforces a subset of query families that map cleanly onto common `KGReasoning` structures such as `1p`, `2p`, `3p`, `2i`, `3i`, `ip`, `pi`, `2u`, `up`, and `2in`.
- `diff` is symbolically executable even when it does not fit a named `KGReasoning` family.
- Parsing uses Ollama by default; set `LLM_BACKEND=openai` to use a remote OpenAI-compatible API instead.
