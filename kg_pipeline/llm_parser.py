from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from .kg_loader import KGDataset
from .linking import candidate_payload
from .schema import QueryValidationError, validate_query


_DEFAULT_OLLAMA_CHAT_MODEL = "llama3.2:3b"


def _env_strip(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def model_name_looks_like_remote_api_only(name: str) -> bool:
    """
    True when the tag is almost certainly a cloud API model id, not an Ollama library name.
    Lets LLM_MODEL stay on e.g. gpt-5.4-mini while the default Ollama parser still runs locally.
    """
    n = name.strip().lower()
    if not n:
        return False
    if n.startswith(
        (
            "gpt-",
            "o1",
            "o2",
            "o3",
            "chatgpt-",
            "text-embedding-",
            "ft:",
        )
    ):
        return True
    if "claude" in n or "gemini" in n:
        return True
    return False


def ollama_chat_model_from_env(*, for_explorer: bool = False) -> str:
    """
    Model name to pass to Ollama /api/chat.

    Parser (for_explorer=False): OLLAMA_MODEL, else LLM_MODEL if it does not look API-only, else default.
    Explorer (for_explorer=True): EXPLORER_OLLAMA_MODEL, OLLAMA_MODEL, else EXPLORER_LLM_MODEL / LLM_MODEL
    if not API-only, else default.
    """
    if for_explorer:
        for key in ("EXPLORER_OLLAMA_MODEL", "OLLAMA_MODEL"):
            v = _env_strip(key)
            if v:
                return v
        for key in ("EXPLORER_LLM_MODEL", "LLM_MODEL"):
            v = _env_strip(key)
            if v and not model_name_looks_like_remote_api_only(v):
                return v
        return _DEFAULT_OLLAMA_CHAT_MODEL

    v = _env_strip("OLLAMA_MODEL")
    if v:
        return v
    v = _env_strip("LLM_MODEL")
    if v and not model_name_looks_like_remote_api_only(v):
        return v
    return _DEFAULT_OLLAMA_CHAT_MODEL


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def build_prompt(question: str, candidates: dict[str, object]) -> str:
    schema_description = {
        "operators": {
            "entity": {"op": "entity", "entity": {"id": 0, "name": "example_entity"}},
            "path": {
                "op": "path",
                "anchor": {"id": 0, "name": "example_entity"},
                "relations": [{"id": 0, "name": "example_relation", "direction": "forward"}],
            },
            "hop": {
                "op": "hop",
                "source": {"op": "entity", "entity": {"id": 0, "name": "example_entity"}},
                "relation": {"id": 0, "name": "example_relation", "direction": "forward"},
            },
            "and": {"op": "and", "args": ["<node>", "<node>"]},
            "or": {"op": "or", "args": ["<node>", "<node>"]},
            "diff": {"op": "diff", "left": "<node>", "right": "<node>"},
        },
        "notes": [
            "Use only entities and relations from the candidate lists.",
            "Use direction='reverse' when the natural-language question needs the inverse traversal.",
            "Prefer 'path' for simple anchored paths.",
            "CRITICAL: every query subtree (including each element of args, and source/left/right children) "
            'must be a JSON object with an explicit string field \"op\" equal to one of: '
            "entity, path, hop, and, or, diff. Never omit op.",
            "Example output shape: "
            '{"question": "<same as input>", "query": {"op": "path", "anchor": {"id": 0, "name": "..."}, '
            '"relations": [{"id": 0, "name": "...", "direction": "forward"}]}}',
            "Output JSON only, with top-level keys 'question' and 'query'.",
        ],
    }
    return json.dumps(
        {
            "instruction": (
                "Convert the natural-language question into the constrained logical-form JSON schema. "
                "Do not invent entities or relations outside the candidate lists."
            ),
            "question": question,
            "schema": schema_description,
            "candidates": candidates,
        },
        indent=2,
    )


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    fenced = JSON_BLOCK_RE.search(stripped)
    if fenced:
        return json.loads(fenced.group(1))
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        return json.loads(stripped[start : end + 1])
    raise ValueError("Could not extract a JSON object from the LLM response.")


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
            elif isinstance(item, str):
                chunks.append(item)
        return "\n".join(chunks)
    return str(content)


def _relation_is_explicit_reverse(name: object) -> bool:
    if not isinstance(name, str):
        return False
    return name.endswith("_reverse") or name.startswith("-")


def _fix_double_reverse_in_query_node(node: Any) -> Any:
    if not isinstance(node, dict):
        return node

    op = node.get("op")

    if op == "hop":
        relation = node.get("relation")
        source = _fix_double_reverse_in_query_node(node.get("source"))
        if isinstance(relation, dict):
            fixed_relation = dict(relation)
            relation_name = fixed_relation.get("name")
            direction = fixed_relation.get("direction", "forward")
            # Prevent double inversion: reverse relation label + reverse direction.
            if direction == "reverse" and _relation_is_explicit_reverse(relation_name):
                fixed_relation["direction"] = "forward"
            return {"op": "hop", "source": source, "relation": fixed_relation}
        return {"op": "hop", "source": source, "relation": relation}

    if op == "path":
        fixed = dict(node)
        relations = fixed.get("relations")
        if isinstance(relations, list):
            fixed_steps: list[Any] = []
            for relation in relations:
                if not isinstance(relation, dict):
                    fixed_steps.append(relation)
                    continue
                fixed_relation = dict(relation)
                relation_name = fixed_relation.get("name")
                direction = fixed_relation.get("direction", "forward")
                if direction == "reverse" and _relation_is_explicit_reverse(relation_name):
                    fixed_relation["direction"] = "forward"
                fixed_steps.append(fixed_relation)
            fixed["relations"] = fixed_steps
        return fixed

    if op in {"and", "or"}:
        fixed = dict(node)
        args = fixed.get("args")
        if isinstance(args, list):
            fixed["args"] = [_fix_double_reverse_in_query_node(arg) for arg in args]
        return fixed

    if op == "diff":
        fixed = dict(node)
        fixed["left"] = _fix_double_reverse_in_query_node(fixed.get("left"))
        fixed["right"] = _fix_double_reverse_in_query_node(fixed.get("right"))
        return fixed

    return dict(node)


def _fix_double_reverse(parsed: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return parsed
    fixed = dict(parsed)
    query = fixed.get("query")
    if isinstance(query, dict):
        fixed["query"] = _fix_double_reverse_in_query_node(query)
    return fixed


_KNOWN_QUERY_OPS = frozenset({"entity", "path", "hop", "and", "or", "diff"})

# Natural-language / sloppy op labels → canonical AST op
_OP_ALIASES: dict[str, str] = {
    "union": "or",
    "intersection": "and",
    "conj": "and",
    "conjunction": "and",
    "disj": "or",
    "disjunction": "or",
    "merge": "or",
    "difference": "diff",
    "subtract": "diff",
    "minus": "diff",
}


def _normalize_op_token(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    t = raw.strip().lower()
    t = _OP_ALIASES.get(t, t)
    return t if t in _KNOWN_QUERY_OPS else None


def _unwrap_list_singleton(x: Any) -> Any:
    while isinstance(x, list) and len(x) == 1:
        x = x[0]
    return x


def _lift_wrapped_subquery(node: dict[str, Any]) -> dict[str, Any]:
    """Lift {\"path\": {anchor, relations}} / {\"hop\": {...}} style wrappers."""
    for key in ("path", "Path", "query_path", "hop", "Hop"):
        if key in node and isinstance(node[key], dict):
            inner = dict(node[key])
            outer = {k: v for k, v in node.items() if k != key}
            return {**outer, **inner}
    return node


_ENTITY_NOISE_KEYS = frozenset(
    {"score", "confidence", "type", "label", "text", "rank", "similarity", "uri", "url", "source"}
)


def _maybe_bare_entity_dict(node: dict[str, Any]) -> dict[str, Any] | None:
    """{id, name} (+ optional noise keys) — wrap as entity node."""
    if not isinstance(node, dict):
        return None
    keys = set(node.keys()) - _ENTITY_NOISE_KEYS
    if not keys <= {"id", "name"}:
        return None
    if "id" not in node and "name" not in node:
        return None
    ent = {k: node[k] for k in ("id", "name") if k in node}
    return {"op": "entity", "entity": ent}


def _coerce_entity_ref(ref: Any) -> Any:
    """Path anchor / entity payload: normalizer expects ``{id?, name?}``, not a nested query node."""
    if not isinstance(ref, dict):
        return ref
    if ref.get("op") == "entity" and isinstance(ref.get("entity"), dict):
        return _coerce_entity_ref(ref["entity"])
    bare = _maybe_bare_entity_dict(ref)
    if bare is not None:
        return bare["entity"]
    out: dict[str, Any] = {}
    for key in ("id", "name"):
        if key in ref:
            out[key] = ref[key]
    return out if out else ref


def _infer_query_node(node: Any) -> Any:
    """Fill in missing ``op`` (and bare entity wrappers) for small-model JSON drift."""
    node = _unwrap_list_singleton(node)
    if not isinstance(node, dict):
        return node

    node = _lift_wrapped_subquery(dict(node))

    resolved = (
        _normalize_op_token(node.get("op"))
        or _normalize_op_token(node.get("type"))
        or _normalize_op_token(node.get("operator"))
        or _normalize_op_token(node.get("kind"))
    )
    if resolved:
        node = {**node, "op": resolved}
    op = resolved

    anchor_f = (
        node.get("anchor")
        or node.get("from")
        or node.get("start")
        or node.get("subject")
    )
    rel_f = node.get("relations") or node.get("edges") or node.get("steps")

    if op in _KNOWN_QUERY_OPS:
        if op == "entity":
            ent = node.get("entity")
            if isinstance(ent, dict):
                return {"op": "entity", "entity": _coerce_entity_ref(ent)}
            return node
        if op == "path":
            if not isinstance(anchor_f, dict):
                return node
            rels_out: list[Any] = []
            if isinstance(rel_f, list):
                rels_out = rel_f
            elif isinstance(rel_f, dict):
                rels_out = [rel_f]
            elif isinstance(node.get("relation"), dict):
                rels_out = [node["relation"]]
            if not rels_out:
                return node
            return {
                "op": "path",
                "anchor": _coerce_entity_ref(anchor_f),
                "relations": rels_out,
            }
        if op == "hop":
            return {
                "op": "hop",
                "source": _infer_query_node(node.get("source")),
                "relation": node.get("relation"),
            }
        if op in {"and", "or"}:
            args = node.get("args")
            if not isinstance(args, list):
                return node
            return {
                "op": op,
                "args": [_infer_query_node(_unwrap_list_singleton(a)) for a in args],
            }
        if op == "diff":
            return {
                "op": "diff",
                "left": _infer_query_node(_unwrap_list_singleton(node.get("left"))),
                "right": _infer_query_node(_unwrap_list_singleton(node.get("right"))),
            }

    bare = _maybe_bare_entity_dict(node)
    if bare is not None:
        return bare

    if isinstance(anchor_f, dict) and rel_f is not None:
        if isinstance(rel_f, list):
            rels = rel_f
        elif isinstance(rel_f, dict):
            rels = [rel_f]
        else:
            rels = []
        if rels:
            return {
                "op": "path",
                "anchor": _coerce_entity_ref(anchor_f),
                "relations": rels,
            }
    if isinstance(anchor_f, dict) and isinstance(node.get("relation"), dict):
        return {
            "op": "path",
            "anchor": _coerce_entity_ref(anchor_f),
            "relations": [node["relation"]],
        }

    if node.get("source") is not None and isinstance(node.get("relation"), dict):
        return {
            "op": "hop",
            "source": _infer_query_node(_unwrap_list_singleton(node.get("source"))),
            "relation": node["relation"],
        }

    if isinstance(node.get("entity"), dict) and "source" not in node and "args" not in node:
        return {"op": "entity", "entity": _coerce_entity_ref(node["entity"])}

    if isinstance(node.get("queries"), list) and len(node["queries"]) >= 1:
        qs = [_infer_query_node(_unwrap_list_singleton(x)) for x in node["queries"] if isinstance(x, dict)]
        if len(qs) >= 2:
            return {"op": "or", "args": qs}
        if len(qs) == 1:
            return qs[0]

    if isinstance(node.get("args"), list) and len(node["args"]) >= 2:
        join_raw = node.get("boolean_op") or node.get("conjunction_op") or node.get("join") or "and"
        join_s = str(join_raw).strip().lower() if join_raw is not None else "and"
        join_s = _OP_ALIASES.get(join_s, join_s)
        join_op: str = "or" if join_s == "or" else "and"
        return {
            "op": join_op,
            "args": [_infer_query_node(_unwrap_list_singleton(a)) for a in node["args"]],
        }

    if node.get("left") is not None and node.get("right") is not None:
        return {
            "op": "diff",
            "left": _infer_query_node(_unwrap_list_singleton(node.get("left"))),
            "right": _infer_query_node(_unwrap_list_singleton(node.get("right"))),
        }

    return node


def _infer_query_node_until_stable(node: Any, max_rounds: int = 16) -> Any:
    """Small models often nest fragments; re-infer until the tree stops changing."""
    cur: Any = node
    for _ in range(max_rounds):
        nxt = _infer_query_node(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _deep_coerce_query_tree(node: Any) -> Any:
    """Recurse into args/source/left/right and list branches, then re-infer ops bottom-up."""
    node = _unwrap_list_singleton(node)
    if isinstance(node, list):
        parts: list[Any] = []
        for x in node:
            if isinstance(x, (dict, list)):
                parts.append(_deep_coerce_query_tree(x))
            else:
                parts.append(x)
        dict_parts = [p for p in parts if isinstance(p, dict)]
        if len(dict_parts) >= 2 and len(dict_parts) == len(parts):
            return _infer_query_node_until_stable({"op": "or", "args": dict_parts})
        if len(parts) == 1:
            return parts[0]
        return parts
    if not isinstance(node, dict):
        return node
    work = dict(node)
    if isinstance(work.get("anchor"), dict):
        work["anchor"] = _coerce_entity_ref(work["anchor"])
    for key in ("args", "queries"):
        if key in work and isinstance(work[key], list):
            work[key] = [_deep_coerce_query_tree(_unwrap_list_singleton(x)) for x in work[key]]
    for key in ("left", "right", "source"):
        if key in work:
            val = work[key]
            if isinstance(val, (dict, list)):
                work[key] = _deep_coerce_query_tree(val)
    return _infer_query_node_until_stable(work)


def coerce_llm_parser_output(parsed: Any) -> dict[str, Any]:
    """
    Repair common small-LLM mistakes before ``validate_query`` (missing ``op``, alternate keys).

    Idempotent on well-formed parser output.
    """
    if not isinstance(parsed, dict):
        return {}
    out = dict(parsed)
    for alt in ("logical_form", "logicalForm", "ast", "output", "parsed_query", "data"):
        if "query" not in out and alt in out and isinstance(out[alt], dict):
            out["query"] = out.pop(alt)
            break

    if "query" not in out and "queries" in out and isinstance(out["queries"], list):
        dict_items = [x for x in out["queries"] if isinstance(x, dict)]
        out.pop("queries", None)
        if len(dict_items) >= 2:
            out["query"] = {"op": "or", "args": dict_items}
        elif len(dict_items) == 1:
            out["query"] = dict_items[0]

    q = out.get("query")
    if isinstance(q, str):
        try:
            q = json.loads(q)
            out["query"] = q
        except json.JSONDecodeError:
            q = None

    if isinstance(q, list):
        dict_items = [x for x in q if isinstance(x, dict)]
        if len(dict_items) >= 2:
            out["query"] = {"op": "or", "args": dict_items}
        elif len(dict_items) == 1:
            out["query"] = dict_items[0]
        else:
            return out
        q = out["query"]

    fragment_keys = frozenset(
        {"anchor", "relations", "source", "relation", "entity", "args", "left", "right", "queries"}
    )
    if not isinstance(q, dict):
        if any(k in out for k in fragment_keys):
            inner = {k: v for k, v in out.items() if k not in {"question"}}
            out["query"] = inner
        else:
            return out
    elif isinstance(q, dict) and not q.get("op") and not (set(q.keys()) & fragment_keys):
        if any(k in out for k in fragment_keys):
            inner = {k: v for k, v in out.items() if k not in {"question"}}
            out["query"] = inner

    if isinstance(out.get("query"), dict):
        out["query"] = _deep_coerce_query_tree(out["query"])
    return out


def _try_lexical_path_fallback(
    question: str,
    candidates: dict[str, object],
    kg: KGDataset,
) -> dict[str, Any]:
    """Last resort: ranked entity × relation × direction from the lexical linker."""
    ents = [x for x in (candidates.get("entities") or []) if isinstance(x, dict)]
    rels = [x for x in (candidates.get("relations") or []) if isinstance(x, dict)]
    if not ents or not rels:
        raise QueryValidationError(
            "Lexical path fallback skipped: no entity and relation candidates from the linker."
        )
    last_exc: QueryValidationError | None = None
    for ent in ents[:4]:
        anchor = {"id": int(ent["id"]), "name": str(ent["name"])}
        for rel in rels[:8]:
            rel_base = {"id": int(rel["id"]), "name": str(rel["name"])}
            for direction in ("forward", "reverse"):
                payload: dict[str, Any] = {
                    "question": question,
                    "query": {
                        "op": "path",
                        "anchor": anchor,
                        "relations": [{**rel_base, "direction": direction}],
                    },
                }
                payload = _fix_double_reverse(payload)
                try:
                    validate_query(payload, kg, strict_kgreasoning=False)
                    return payload
                except QueryValidationError as exc:
                    last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise QueryValidationError("Lexical path fallback produced no candidates.")


def _coerce_validate_or_lexical_fallback(
    parsed: dict[str, Any],
    question: str,
    candidates: dict[str, object],
    kg: KGDataset,
) -> dict[str, Any]:
    work = coerce_llm_parser_output(dict(parsed) if isinstance(parsed, dict) else {})
    work = _fix_double_reverse(work)
    try:
        validate_query(work, kg, strict_kgreasoning=False)
        return work
    except QueryValidationError as exc:
        # Prefer returning *some* valid 1-hop path from lexical candidates over failing the whole
        # pipeline on small-model JSON drift (user-tunable: always try before giving up).
        try:
            return _try_lexical_path_fallback(question, candidates, kg)
        except QueryValidationError:
            raise exc from None


def _parser_system_message() -> str:
    return (
        "You are a semantic parser for knowledge-graph reasoning. "
        "Return only valid JSON that follows the provided schema. "
        "Every nested query object must include the field op (entity|path|hop|and|or|diff)."
    )


def _call_openai_compatible_json(prompt: str, timeout_s: float = 90.0) -> dict[str, Any]:
    api_key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL")
    api_base = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1").rstrip("/")
    if not api_key or not model:
        raise EnvironmentError("Set LLM_API_KEY and LLM_MODEL before running the parser.")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _parser_system_message()},
            {"role": "user", "content": prompt},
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
        raise RuntimeError(f"LLM request failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM request failed: {exc.reason}") from exc

    choices = body.get("choices")
    if not choices:
        raise RuntimeError(f"Unexpected LLM response: {body}")
    message = choices[0].get("message", {})
    text = _message_content_to_text(message.get("content", ""))
    return _extract_json(text)


def _call_ollama_json(prompt: str, timeout_s: float = 120.0) -> dict[str, Any]:
    """Local Ollama chat API (see https://github.com/ollama/ollama/blob/main/docs/api.md)."""
    model = ollama_chat_model_from_env(for_explorer=False)
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _parser_system_message()},
            {"role": "user", "content": prompt},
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
        raise RuntimeError(f"Ollama request failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama request failed: {exc.reason}") from exc

    message = body.get("message") or {}
    text = _message_content_to_text(message.get("content", ""))
    return _extract_json(text)


def _call_llm_for_parser(prompt: str) -> dict[str, Any]:
    backend = (os.environ.get("LLM_BACKEND") or "ollama").strip().lower()
    if backend in {"ollama", "local"}:
        return _call_ollama_json(prompt)
    if backend in {"openai", "api", "remote"}:
        return _call_openai_compatible_json(prompt)
    raise EnvironmentError(
        f"Unknown LLM_BACKEND={backend!r}. Use 'openai' or 'ollama' (or unset for ollama)."
    )


def parse_question_to_query(
    question: str,
    kg: KGDataset,
    entity_top_k: int = 8,
    relation_top_k: int = 12,
) -> tuple[dict[str, Any], dict[str, object], str]:
    candidates = candidate_payload(question, kg, entity_top_k=entity_top_k, relation_top_k=relation_top_k)
    prompt = build_prompt(question, candidates)
    parsed = _call_llm_for_parser(prompt)
    parsed = _coerce_validate_or_lexical_fallback(parsed, question, candidates, kg)
    return parsed, candidates, prompt
