from __future__ import annotations

import heapq
import json
import os
import urllib.error
import urllib.request
from collections import Counter
from difflib import get_close_matches
from typing import Any

from .cli import _naturalize_entity_name
from .kg_loader import KGDataset
from .linking import candidate_payload, score_name
from .llm_parser import _extract_json, _message_content_to_text, ollama_chat_model_from_env

# Explorer-only defaults (parser may still use Ollama / other LLM_MODEL).
DEFAULT_EXPLORER_OPENAI_MODEL = "gpt-5.4-mini"
EXPLORER_DEFAULT_ENTITY_TOP_K = 32


def _explorer_env(name: str, fallback: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is not None and str(value).strip():
        return str(value).strip()
    return fallback


def _call_openai_compatible_explorer(system: str, user: str, timeout_s: float = 120.0) -> dict[str, Any]:
    api_key = _explorer_env("EXPLORER_LLM_API_KEY") or _explorer_env("LLM_API_KEY")
    # Do not fall back to LLM_MODEL here: parser often uses a local tag; explorer defaults to gpt-5.4-mini.
    model = _explorer_env("EXPLORER_LLM_MODEL") or DEFAULT_EXPLORER_OPENAI_MODEL
    api_base = (
        _explorer_env("EXPLORER_LLM_API_BASE") or _explorer_env("LLM_API_BASE") or "https://api.openai.com/v1"
    ).rstrip("/")
    if not api_key or not model:
        raise EnvironmentError(
            "Set EXPLORER_LLM_API_KEY and EXPLORER_LLM_MODEL (or reuse LLM_* for both) for the explorer baseline."
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    request = urllib.request.Request(
        url=f"{api_base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Explorer LLM request failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Explorer LLM request failed: {exc.reason}") from exc

    choices = body.get("choices")
    if not choices:
        raise RuntimeError(f"Unexpected explorer LLM response: {body}")
    message = choices[0].get("message", {})
    text = _message_content_to_text(message.get("content", ""))
    return _extract_json(text)


def _call_ollama_explorer(system: str, user: str, timeout_s: float = 180.0) -> dict[str, Any]:
    model = ollama_chat_model_from_env(for_explorer=True)
    host = (_explorer_env("EXPLORER_OLLAMA_HOST") or _explorer_env("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip(
        "/"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        url=f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Explorer Ollama request failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Explorer Ollama request failed: {exc.reason}") from exc

    message = body.get("message") or {}
    text = _message_content_to_text(message.get("content", ""))
    return _extract_json(text)


def _call_explorer_llm(system: str, user: str) -> dict[str, Any]:
    backend = (_explorer_env("EXPLORER_LLM_BACKEND") or "openai").strip().lower()
    if backend in {"ollama", "local"}:
        return _call_ollama_explorer(system, user)
    if backend in {"openai", "api", "remote"}:
        return _call_openai_compatible_explorer(system, user)
    raise EnvironmentError(
        f"Unknown EXPLORER_LLM_BACKEND={backend!r}. Use 'openai' or 'ollama'."
    )


def _candidate_id_sets(candidates: dict[str, object]) -> tuple[set[int], set[int]]:
    ent: set[int] = set()
    rel: set[int] = set()
    for row in candidates.get("entities", []) or []:
        if isinstance(row, dict) and row.get("id") is not None:
            ent.add(int(row["id"]))
    for row in candidates.get("relations", []) or []:
        if isinstance(row, dict) and row.get("id") is not None:
            rel.add(int(row["id"]))
    return ent, rel


def _score_triple_for_question(
    question: str,
    kg: KGDataset,
    head: int,
    relation: int,
    tail: int,
    preferred_relation_ids: set[int],
    preferred_entity_ids: set[int],
) -> float:
    hn = kg.entity_label(head)
    rn = kg.relation_label(relation)
    tn = kg.entity_label(tail)
    s = score_name(question, hn) + 0.9 * score_name(question, rn) + score_name(question, tn)
    if relation in preferred_relation_ids:
        s += 6.0
    if head in preferred_entity_ids or tail in preferred_entity_ids:
        s += 2.0
    return s


def _streaming_topk_incident(
    kg: KGDataset,
    entity_ids: set[int],
    question: str,
    preferred_relation_ids: set[int],
    preferred_entity_ids: set[int],
    heap_cap: int,
) -> list[tuple[float, tuple[int, int, int]]]:
    """Keep up to heap_cap highest-scoring triples incident to entity_ids (one full triple scan)."""
    heap: list[tuple[float, tuple[int, int, int]]] = []
    for h, r, t in kg.triples:
        if h not in entity_ids and t not in entity_ids:
            continue
        sc = _score_triple_for_question(
            question, kg, h, r, t, preferred_relation_ids, preferred_entity_ids
        )
        row = (h, r, t)
        if len(heap) < heap_cap:
            heapq.heappush(heap, (sc, row))
        elif sc > heap[0][0]:
            heapq.heapreplace(heap, (sc, row))
    return heap


def _neighbor_ids_from_scored_heap(
    heap: list[tuple[float, tuple[int, int, int]]],
    seeds: set[int],
    cap: int,
) -> set[int]:
    ctr: Counter[int] = Counter()
    for _sc, (h, _r, t) in heap:
        for e in (h, t):
            if e not in seeds:
                ctr[e] += 1
    return {e for e, _ in ctr.most_common(cap)}


def collect_ranked_subgraph_triples(
    kg: KGDataset,
    seed_entity_ids: set[int],
    question: str,
    candidates: dict[str, object],
    max_triples: int = 400,
    max_pool: int = 8000,
    expand_if_fewer_than: int = 14,
    neighbor_cap: int = 400,
) -> list[tuple[int, int, int]]:
    """
    Incident subgraph around linker seeds, ranked for the question (lexical match + linker boosts).

    Uses a bounded min-heap over the full triple scan so hub entities do not dominate with arbitrary
    file-order triples when the incident set is larger than max_pool.
    """
    if not seed_entity_ids:
        return []

    pref_ent, pref_rel = _candidate_id_sets(candidates)
    heap_cap = max(max_pool, max_triples)

    heap = _streaming_topk_incident(
        kg, seed_entity_ids, question, pref_rel, pref_ent, heap_cap
    )
    if len(heap) < expand_if_fewer_than:
        extra = _neighbor_ids_from_scored_heap(heap, seed_entity_ids, neighbor_cap)
        if extra:
            heap = _streaming_topk_incident(
                kg, seed_entity_ids | extra, question, pref_rel, pref_ent, heap_cap
            )

    ranked = sorted(heap, key=lambda x: -x[0])
    return [row for _sc, row in ranked[:max_triples]]


def format_triples_for_prompt(kg: KGDataset, triples: list[tuple[int, int, int]]) -> str:
    lines = []
    for head, relation, tail in triples:
        h = kg.entity_label(head)
        r = kg.relation_label(relation)
        t = kg.entity_label(tail)
        # Include numeric ids so the model can anchor answers to exact symbols when names are long.
        lines.append(f"({head}, {h}, {r}, {tail}, {t})")
    return "\n".join(lines)


def _vocabulary_from_triples_and_candidates(
    triples: list[tuple[int, int, int]],
    kg: KGDataset,
    candidates: dict[str, object],
) -> set[str]:
    names: set[str] = set()
    for head, _rel, tail in triples:
        names.add(kg.entity_label(head))
        names.add(kg.entity_label(tail))
    for row in candidates.get("entities", []) or []:
        if isinstance(row, dict) and row.get("name") is not None:
            names.add(str(row["name"]))
    return names


def fuzzy_resolve_entity_answer(raw: str, vocab: set[str], kg: KGDataset) -> str:
    """
    Map a model-produced string to a canonical dataset entity name when possible
    (exact / casefold / naturalized / fuzzy against the triple+candidate vocabulary).
    """
    s = (raw or "").strip()
    if not s:
        return s
    if s in kg.ent2id:
        return kg.entity_label(int(kg.ent2id[s]))
    low = s.lower()
    for key in kg.ent2id:
        if key.lower() == low:
            return kg.entity_label(int(kg.ent2id[key]))
    for v in vocab:
        if v.lower() == low:
            return v
    s_nat = _naturalize_entity_name(s).lower()
    for v in vocab:
        if _naturalize_entity_name(v).lower() == s_nat:
            return v
    pool = [x for x in vocab if x]
    if pool:
        hit = get_close_matches(s, pool, n=1, cutoff=0.82)
        if hit:
            return hit[0]
        hit2 = get_close_matches(low, [p.lower() for p in pool], n=1, cutoff=0.88)
        if hit2:
            low_hit = hit2[0]
            for p in pool:
                if p.lower() == low_hit:
                    return p
    return s


def build_explorer_user_prompt(question: str, triple_block: str) -> str:
    schema = {
        "entity_answers": ["<exact entity name string as it appears in the triple tail or head column>"],
        "reasoning": "<one short sentence citing which triple(s) you used>",
    }
    return json.dumps(
        {
            "instruction": (
                "Answer using ONLY the triples below. Each line is "
                "(head_id, head_name, relation_name, tail_id, tail_name). "
                "The question asks for one or more ENTITIES (usually head or tail symbols). "
                "Put every correct answer entity's **name** (the head_name or tail_name text) in "
                "entity_answers — copy those substrings **verbatim** from the triples (same spelling and case). "
                "Do not paraphrase, translate, or invent entity strings. "
                "If the question implies multiple answers (for example several genres), include **all** "
                "that are supported by distinct triples in the list. "
                "If the text is insufficient, return entity_answers as []. "
                "Do not include relation names or ids inside entity_answers — only entity name strings."
            ),
            "output_schema": schema,
            "question": question,
            "triples_text": triple_block,
        },
        indent=2,
    )


EXPLORER_SYSTEM = (
    "You are a careful knowledge-graph QA assistant. "
    "You read (head_id, head_name, relation, tail_id, tail_name) facts and answer with strict evidence. "
    "Output a single JSON object only, with keys entity_answers (array of strings) and reasoning (string). "
    "entity_answers must list dataset entity **names** copied exactly from the provided triple lines."
)


def explore_question(
    question: str,
    kg: KGDataset,
    entity_top_k: int = EXPLORER_DEFAULT_ENTITY_TOP_K,
    relation_top_k: int = 12,
    max_triples: int = 400,
) -> dict[str, Any]:
    """
    Baseline: retrieve lexical entity/relation candidates, feed incident triples to a capable LLM, return JSON answers.
    """
    candidates = candidate_payload(question, kg, entity_top_k=entity_top_k, relation_top_k=relation_top_k)
    seed_ids = {int(row["id"]) for row in candidates.get("entities", []) if "id" in row}
    triples = collect_ranked_subgraph_triples(
        kg, seed_ids, question, candidates, max_triples=max_triples
    )
    triple_block = format_triples_for_prompt(kg, triples)
    user_prompt = build_explorer_user_prompt(question, triple_block)
    parsed = _call_explorer_llm(EXPLORER_SYSTEM, user_prompt)
    answers = parsed.get("entity_answers")
    if not isinstance(answers, list):
        answers = []
    reasoning = parsed.get("reasoning", "")
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    vocab = _vocabulary_from_triples_and_candidates(triples, kg, candidates)
    resolved = [fuzzy_resolve_entity_answer(str(item), vocab, kg) for item in answers]
    # Dedupe while preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for name in resolved:
        key = name.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(name)
    return {
        "entity_answers": deduped,
        "entity_answers_raw": [str(item) for item in answers],
        "reasoning": reasoning,
        "candidates": candidates,
        "triple_count": len(triples),
        "triples_preview": triple_block[:2000],
    }
