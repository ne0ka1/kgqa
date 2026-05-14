#!/usr/bin/env python3
"""
Compare two NL→KG baselines on a fixed QA file:

1. **Pipeline** (this repo): lexical candidates → LLM JSON logical form → validate → symbolic execute.
   Parser defaults to local Ollama (`LLM_BACKEND` unset → `ollama`). The Ollama model tag comes from
   `OLLAMA_MODEL`, else `LLM_MODEL` if it does not look like a cloud API id, else `llama3.2:latest`.

2. **Explorer**: lexical candidates → incident triples as text → a separate (typically larger) LLM answers
   directly from that context (EXPLORER_LLM_* env vars).

Writes JSON metrics plus a Markdown report (default: reports/baseline_eval.md).

Progress and per-question metrics print to the console by default; use `--quiet` to suppress them (output file paths still print at the end).

Example (local parser + cloud explorer):

  export EXPLORER_LLM_API_KEY=...
  export EXPLORER_LLM_MODEL=gpt-4o-mini
  python3 scripts/run_baseline_eval.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kg_pipeline.cli import _autoload_env, _naturalize_entity_name  # noqa: E402
from kg_pipeline.executor import execute_query, pretty_results  # noqa: E402
from kg_pipeline.kg_explorer import (  # noqa: E402
    DEFAULT_EXPLORER_OPENAI_MODEL,
    EXPLORER_DEFAULT_ENTITY_TOP_K,
    explore_question,
)

# Subgraph cap passed to explore_question (also printed in explorer config line / JSON meta).
EXPLORER_EVAL_MAX_TRIPLES = 400
from kg_pipeline.kg_loader import KGDataset  # noqa: E402
from kg_pipeline.llm_parser import ollama_chat_model_from_env, parse_question_to_query  # noqa: E402
from kg_pipeline.schema import QueryValidationError, validate_query  # noqa: E402


def _norm_label(name: str) -> str:
    return name.strip().lower()


def _entity_ids_for_norm_set(kg: KGDataset, norms: set[str]) -> set[int]:
    out: set[int] = set()
    for entity_id, raw in kg.id2ent.items():
        if _norm_label(_naturalize_entity_name(str(raw))) in norms:
            out.add(entity_id)
        if _norm_label(str(raw)) in norms:
            out.add(entity_id)
    return out


def _predicted_entity_norms_from_ids(kg: KGDataset, entity_ids: set[int], limit: int) -> set[str]:
    norms: set[str] = set()
    for row in pretty_results(entity_ids, kg, limit=limit):
        raw_name = str(row["name"])
        norms.add(_norm_label(_naturalize_entity_name(raw_name)))
    return norms


def _resolve_explorer_answers_to_norms(kg: KGDataset, names: list[str], answer_limit: int) -> set[str]:
    """
    Map explorer entity_answers into the same norm space as gold / pipeline: one norm per resolved KG
    entity (via pretty_results / naturalized label). Unmatched strings fall back to raw lowercased
    tokens like the gold path when no KG entity matches.
    """
    resolved_ids: set[int] = set()
    orphan_norms: set[str] = set()
    for name in names:
        raw = name.strip()
        if not raw:
            continue
        candidate_norms = {_norm_label(raw), _norm_label(_naturalize_entity_name(raw))}
        candidate_norms.discard("")
        matched = _entity_ids_for_norm_set(kg, candidate_norms)
        if matched:
            resolved_ids.update(matched)
        else:
            orphan_norms.add(_norm_label(raw))
    norms = _predicted_entity_norms_from_ids(kg, resolved_ids, limit=answer_limit)
    norms |= orphan_norms
    return norms


def _prf1(pred: set[str], gold: set[str]) -> dict[str, float]:
    if not gold and not pred:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    inter = len(pred & gold)
    p = inter / len(pred)
    r = inter / len(gold)
    if p + r == 0:
        f1 = 0.0
    else:
        f1 = 2 * p * r / (p + r)
    return {"precision": p, "recall": r, "f1": f1}


def _parse_splits(value: str) -> tuple[str, ...]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("At least one split is required.")
    return tuple(parts)


@dataclass
class PipelineAttempt:
    ok_execute: bool
    validation_error: str | None
    runtime_error: str | None
    predicted_norms: set[str]


def run_pipeline_answer(
    question: str,
    kg: KGDataset,
    entity_top_k: int,
    relation_top_k: int,
    answer_limit: int,
) -> PipelineAttempt:
    predicted_norms: set[str] = set()
    validation_error: str | None = None
    runtime_error: str | None = None
    ok_execute = False
    try:
        parsed, _c, _p = parse_question_to_query(
            question=question,
            kg=kg,
            entity_top_k=entity_top_k,
            relation_top_k=relation_top_k,
        )
        summary = validate_query(parsed, kg, strict_kgreasoning=False)
        entity_ids = execute_query(summary.normalized_query, kg)
        predicted_norms = _predicted_entity_norms_from_ids(kg, entity_ids, limit=answer_limit)
        ok_execute = True
    except QueryValidationError as exc:
        validation_error = str(exc)
    except Exception as exc:  # noqa: BLE001
        runtime_error = f"{type(exc).__name__}: {exc}"
    return PipelineAttempt(
        ok_execute=ok_execute,
        validation_error=validation_error,
        runtime_error=runtime_error,
        predicted_norms=predicted_norms,
    )


def _load_qa_file(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("QA file must be a JSON array.")
    return data


def _explorer_configured() -> bool:
    backend = (os.environ.get("EXPLORER_LLM_BACKEND") or "openai").strip().lower()
    if backend in {"ollama", "local"}:
        model = os.environ.get("EXPLORER_OLLAMA_MODEL") or os.environ.get("OLLAMA_MODEL")
        model = model or os.environ.get("EXPLORER_LLM_MODEL") or os.environ.get("LLM_MODEL")
        return bool(model)
    api_key = os.environ.get("EXPLORER_LLM_API_KEY") or os.environ.get("LLM_API_KEY")
    # OpenAI-path explorer defaults to gpt-5.4-mini when EXPLORER_LLM_MODEL is unset.
    return bool(api_key)


def _clip(text: str, max_len: int = 72) -> str:
    text = text.replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def main() -> int:
    parser = argparse.ArgumentParser(description="Baseline eval: pipeline vs explorer LLM on QA JSON.")
    parser.add_argument("--kg-root", default="KG_data/NELL-betae", help="Dataset root.")
    parser.add_argument("--qa-file", default="eval/nell_betae_qa_pairs.json", help="JSON array of QA objects.")
    parser.add_argument("--splits", type=_parse_splits, default=("train",), help="Comma-separated splits.")
    parser.add_argument("--entity-top-k", type=int, default=8)
    parser.add_argument("--relation-top-k", type=int, default=12)
    parser.add_argument("--answer-limit", type=int, default=32)
    parser.add_argument(
        "--output-json",
        default="reports/baseline_eval_last.json",
        help="Where to write detailed JSON results.",
    )
    parser.add_argument(
        "--output-report",
        default="reports/baseline_eval.md",
        help="Where to write the Markdown report.",
    )
    parser.add_argument(
        "--skip-explorer",
        action="store_true",
        help="Do not call the explorer LLM (pipeline only).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress and per-question debug lines (still prints output paths at the end).",
    )
    args = parser.parse_args()

    def dbg(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    _autoload_env()
    t0 = time.perf_counter()
    kg_root = Path(args.kg_root).expanduser().resolve()
    qa_path = Path(args.qa_file).expanduser().resolve()
    dbg(f"[eval] loading KG: {kg_root} (splits={args.splits!r})")
    t_load = time.perf_counter()
    kg = KGDataset.load(kg_root, splits=args.splits)
    dbg(f"[eval] KG loaded: {len(kg.triples):,} triples, {len(kg.id2ent):,} entities ({time.perf_counter() - t_load:.2f}s)")
    dbg(f"[eval] loading QA: {qa_path}")
    items = _load_qa_file(qa_path)
    dbg(f"[eval] {len(items)} question(s); writing reports when done")

    _lb = (os.environ.get("LLM_BACKEND") or "ollama").strip().lower()
    if _lb in {"ollama", "local"}:
        _parser_model = ollama_chat_model_from_env(for_explorer=False)
    else:
        _parser_model = (os.environ.get("LLM_MODEL") or "").strip()

    _eb = (os.environ.get("EXPLORER_LLM_BACKEND") or "openai").strip().lower()
    if _eb in {"ollama", "local"}:
        _explorer_model_display = ollama_chat_model_from_env(for_explorer=True)
    else:
        _explorer_model_display = os.environ.get("EXPLORER_LLM_MODEL") or DEFAULT_EXPLORER_OPENAI_MODEL

    _explorer_api_base = (
        os.environ.get("EXPLORER_LLM_API_BASE") or os.environ.get("LLM_API_BASE") or "https://api.openai.com/v1"
    ).rstrip("/")
    _explorer_ollama_host = (
        os.environ.get("EXPLORER_OLLAMA_HOST") or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
    ).rstrip("/")

    run_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kg_root": str(kg_root),
        "qa_file": str(qa_path),
        "llm_backend": os.environ.get("LLM_BACKEND") or "ollama",
        "llm_model": _parser_model,
        "llm_model_env": os.environ.get("LLM_MODEL"),
        "ollama_model_env": os.environ.get("OLLAMA_MODEL"),
        "explorer_backend": os.environ.get("EXPLORER_LLM_BACKEND", "openai"),
        "explorer_model": _explorer_model_display,
        "explorer_entity_top_k": EXPLORER_DEFAULT_ENTITY_TOP_K,
        "explorer_relation_top_k": args.relation_top_k,
        "explorer_max_triples": EXPLORER_EVAL_MAX_TRIPLES,
        "explorer_api_base": _explorer_api_base,
        "explorer_ollama_host": _explorer_ollama_host,
    }

    rows: list[dict[str, Any]] = []
    pipe_f1s: list[float] = []
    expl_f1s: list[float] = []
    explorer_enabled = not args.skip_explorer and _explorer_configured()
    dbg(
        f"[eval] parser LLM: backend={run_meta['llm_backend']!r} model={run_meta['llm_model']!r}; "
        f"explorer={'on' if explorer_enabled else 'off'} "
        f"(skip_explorer={args.skip_explorer}, explorer_env_ok={_explorer_configured()})"
    )
    _explorer_transport = (
        f"api_base={run_meta['explorer_api_base']!r}"
        if _eb in {"openai", "api", "remote"}
        else f"ollama_host={run_meta['explorer_ollama_host']!r}"
    )
    dbg(
        "[eval] explorer config: "
        f"backend={run_meta['explorer_backend']!r} model={run_meta['explorer_model']!r} "
        f"entity_top_k={run_meta['explorer_entity_top_k']} "
        f"relation_top_k={run_meta['explorer_relation_top_k']} "
        f"max_triples={run_meta['explorer_max_triples']} "
        f"{_explorer_transport} | will_run={explorer_enabled}"
    )

    total = len(items)
    for idx, item in enumerate(items, start=1):
        qid = item.get("id")
        question = str(item["question"])
        gold_list = item.get("gold_entities") or []
        if not isinstance(gold_list, list):
            raise ValueError(f"gold_entities must be a list for id={qid}")
        gold_norms = {_norm_label(str(x)) for x in gold_list}
        gold_norms |= {_norm_label(_naturalize_entity_name(str(x))) for x in gold_list}
        gold_norms.discard("")
        # Restrict to entities that exist in this KG (handles aliases)
        gold_ids = _entity_ids_for_norm_set(kg, gold_norms)
        gold_norms = _predicted_entity_norms_from_ids(kg, gold_ids, limit=args.answer_limit)
        if not gold_norms and gold_list:
            gold_norms = {_norm_label(str(x)) for x in gold_list if str(x).strip()}

        dbg(f"[eval] --- [{idx}/{total}] id={qid!r} gold_entities={len(gold_norms)} ---")
        dbg(f"       Q: {_clip(question)}")

        t_pipe = time.perf_counter()
        pipe = run_pipeline_answer(
            question=question,
            kg=kg,
            entity_top_k=args.entity_top_k,
            relation_top_k=args.relation_top_k,
            answer_limit=args.answer_limit,
        )
        dt_pipe = time.perf_counter() - t_pipe
        pipe_scores = _prf1(pipe.predicted_norms, gold_norms)
        pipe_f1s.append(pipe_scores["f1"])
        pipe_err = pipe.validation_error or pipe.runtime_error
        dbg(
            f"       pipeline: ok_exec={pipe.ok_execute} f1={pipe_scores['f1']:.3f} "
            f"p={pipe_scores['precision']:.3f} r={pipe_scores['recall']:.3f} "
            f"pred_n={len(pipe.predicted_norms)} ({dt_pipe:.2f}s)"
            + (f" | err: {_clip(pipe_err or '', 120)}" if pipe_err else "")
        )

        expl_row: dict[str, Any] = {"skipped": True}
        if explorer_enabled:
            try:
                t_ex = time.perf_counter()
                explored = explore_question(
                    question=question,
                    kg=kg,
                    entity_top_k=EXPLORER_DEFAULT_ENTITY_TOP_K,
                    relation_top_k=args.relation_top_k,
                    max_triples=EXPLORER_EVAL_MAX_TRIPLES,
                )
                dt_ex = time.perf_counter() - t_ex
                expl_norms = _resolve_explorer_answers_to_norms(
                    kg, explored.get("entity_answers", []), answer_limit=args.answer_limit
                )
                expl_scores = _prf1(expl_norms, gold_norms)
                expl_f1s.append(expl_scores["f1"])
                expl_row = {
                    "skipped": False,
                    "entity_answers": explored.get("entity_answers"),
                    "reasoning": explored.get("reasoning"),
                    "triple_count": explored.get("triple_count"),
                    "scores": expl_scores,
                    "predicted_norms": sorted(expl_norms),
                }
                n_ans = len(expl_row.get("entity_answers") or [])
                dbg(
                    f"       explorer: triples={explored.get('triple_count')} f1={expl_scores['f1']:.3f} "
                    f"answers={n_ans} ({dt_ex:.2f}s)"
                )
            except Exception as exc:  # noqa: BLE001
                expl_f1s.append(0.0)
                expl_row = {"skipped": False, "error": f"{type(exc).__name__}: {exc}"}
                dbg(f"       explorer: ERROR {expl_row['error']}")

        rows.append(
            {
                "id": qid,
                "question": question,
                "gold_norms": sorted(gold_norms),
                "pipeline": {
                    "ok_execute": pipe.ok_execute,
                    "validation_error": pipe.validation_error,
                    "runtime_error": pipe.runtime_error,
                    "predicted_norms": sorted(pipe.predicted_norms),
                    "scores": pipe_scores,
                },
                "explorer": expl_row,
            }
        )

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    summary = {
        "count": len(rows),
        "pipeline_mean_f1": mean(pipe_f1s),
        "pipeline_execute_rate": sum(1 for r in rows if r["pipeline"]["ok_execute"]) / len(rows) if rows else 0.0,
        "explorer_mean_f1": mean(expl_f1s) if explorer_enabled else None,
        "explorer_enabled": explorer_enabled,
    }

    out_json = Path(args.output_json).expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"meta": run_meta, "summary": summary, "rows": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    report_path = Path(args.output_report).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# Baseline evaluation report")
    lines.append("")
    lines.append(f"- Generated (UTC): `{run_meta['timestamp_utc']}`")
    lines.append(f"- KG root: `{run_meta['kg_root']}`")
    lines.append(f"- QA file: `{run_meta['qa_file']}`")
    lines.append(f"- Questions: **{summary['count']}**")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append("| Setting | Value |")
    lines.append("|---|---|")
    lines.append(f"| Parser `LLM_BACKEND` | `{run_meta['llm_backend']}` |")
    lines.append(f"| Parser `LLM_MODEL` | `{run_meta['llm_model']}` |")
    lines.append(f"| Explorer `EXPLORER_LLM_BACKEND` | `{run_meta['explorer_backend']}` |")
    lines.append(f"| Explorer model | `{run_meta['explorer_model']}` |")
    lines.append(f"| Explorer `entity_top_k` | `{run_meta.get('explorer_entity_top_k', '')}` |")
    lines.append(f"| Explorer `relation_top_k` (eval flag) | `{run_meta.get('explorer_relation_top_k', '')}` |")
    lines.append(f"| Explorer `max_triples` | `{run_meta.get('explorer_max_triples', '')}` |")
    if (run_meta["explorer_backend"] or "openai").strip().lower() in {"openai", "api", "remote"}:
        lines.append(f"| Explorer API base | `{run_meta.get('explorer_api_base', '')}` |")
    else:
        lines.append(f"| Explorer Ollama host | `{run_meta.get('explorer_ollama_host', '')}` |")
    lines.append(f"| Explorer enabled | `{explorer_enabled}` |")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Pipeline mean F1 (entity set) | **{summary['pipeline_mean_f1']:.3f}** |")
    lines.append(
        f"| Pipeline execute rate (valid + ran) | **{summary['pipeline_execute_rate']:.3f}** |"
    )
    if summary["explorer_mean_f1"] is None:
        lines.append("| Explorer mean F1 | *skipped* |")
    else:
        lines.append(f"| Explorer mean F1 | **{summary['explorer_mean_f1']:.3f}** |")
    lines.append("")
    lines.append("## Per-question results")
    lines.append("")
    lines.append("| ID | Pipeline F1 | Exec OK | Explorer F1 |")
    lines.append("|---:|---:|---|---:|")
    for r in rows:
        pid = r.get("id", "")
        pf = r["pipeline"]["scores"]["f1"]
        ok = "yes" if r["pipeline"]["ok_execute"] else "no"
        ex = r["explorer"]
        if ex.get("skipped"):
            xf = "—"
        elif "scores" in ex:
            xf = f"{ex['scores']['f1']:.2f}"
        else:
            xf = "err"
        lines.append(f"| {pid} | {pf:.2f} | {ok} | {xf} |")
    lines.append("")
    lines.append("### Notes")
    lines.append("")
    lines.append(
        "- **Pipeline** scores compare executed answer entities (after humanized labels) to gold, using "
        "lowercased string equality."
    )
    lines.append(
        "- **Explorer** sees only triples incident to lexically retrieved entity seeds (plus a small "
        "expansion when the subgraph is tiny), then answers from that text context."
    )
    lines.append(
        "- NELL-betae questions use dataset entity strings (for example `concept_musicartist_whitesnake`) so "
        "lexical retrieval keeps the right seeds; small local models may still struggle with strict JSON."
    )
    lines.append("")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    dbg(
        f"[eval] done in {elapsed:.1f}s | pipeline mean_f1={summary['pipeline_mean_f1']:.3f} "
        f"exec_rate={summary['pipeline_execute_rate']:.3f}"
        + (
            f" | explorer mean_f1={summary['explorer_mean_f1']:.3f}"
            if summary["explorer_mean_f1"] is not None
            else " | explorer skipped"
        )
    )
    print(f"Wrote {out_json}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
