from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .kg_loader import KGDataset


class QueryValidationError(ValueError):
    pass


@dataclass
class ValidationSummary:
    normalized_query: dict[str, Any]
    fol: str
    inferred_family: str | None


def _normalize_entity_ref(entity: dict[str, Any], kg: KGDataset) -> dict[str, Any]:
    if not isinstance(entity, dict):
        raise QueryValidationError("Entity reference must be a JSON object.")
    entity_id = entity.get("id")
    entity_name = entity.get("name")
    if entity_id is None and entity_name is None:
        raise QueryValidationError("Entity reference must include either 'id' or 'name'.")
    if entity_id is None:
        try:
            entity_id = kg.resolve_entity_name(str(entity_name))
        except KeyError as exc:
            raise QueryValidationError(str(exc)) from exc
    if entity_name is None:
        entity_name = kg.entity_label(int(entity_id))
    if int(entity_id) not in kg.universe:
        raise QueryValidationError(f"Unknown entity id: {entity_id}")
    return {"id": int(entity_id), "name": str(entity_name)}


def _normalize_relation_ref(relation: dict[str, Any], kg: KGDataset) -> dict[str, Any]:
    if not isinstance(relation, dict):
        raise QueryValidationError("Relation reference must be a JSON object.")
    relation_id = relation.get("id")
    relation_name = relation.get("name")
    direction = relation.get("direction", "forward")
    if direction not in {"forward", "reverse"}:
        raise QueryValidationError("Relation direction must be 'forward' or 'reverse'.")
    if relation_id is None and relation_name is None:
        raise QueryValidationError("Relation reference must include either 'id' or 'name'.")
    if relation_id is None:
        try:
            relation_id = kg.resolve_relation_name(str(relation_name))
        except KeyError as exc:
            raise QueryValidationError(str(exc)) from exc
    if relation_name is None:
        relation_name = kg.relation_label(int(relation_id))
    if int(relation_id) not in kg.id2rel:
        raise QueryValidationError(f"Unknown relation id: {relation_id}")
    return {"id": int(relation_id), "name": str(relation_name), "direction": direction}


def _path_to_hops(anchor: dict[str, Any], relations: list[dict[str, Any]]) -> dict[str, Any]:
    current: dict[str, Any] = {"op": "entity", "entity": anchor}
    for relation in relations:
        current = {"op": "hop", "source": current, "relation": relation}
    return current


def normalize_query(query: dict[str, Any], kg: KGDataset) -> dict[str, Any]:
    if "query" in query and isinstance(query["query"], dict):
        query = query["query"]
    if not isinstance(query, dict):
        raise QueryValidationError("Top-level query must be a JSON object.")
    op = query.get("op")
    if not op:
        raise QueryValidationError("Each node must have an 'op' field.")

    if op == "entity":
        return {"op": "entity", "entity": _normalize_entity_ref(query.get("entity"), kg)}

    if op == "path":
        relations = query.get("relations")
        if not isinstance(relations, list) or not relations:
            raise QueryValidationError("A 'path' node must contain a non-empty 'relations' list.")
        anchor = _normalize_entity_ref(query.get("anchor"), kg)
        normalized_relations = [_normalize_relation_ref(step, kg) for step in relations]
        return _path_to_hops(anchor, normalized_relations)

    if op == "hop":
        source = normalize_query(query.get("source"), kg)
        relation = _normalize_relation_ref(query.get("relation"), kg)
        return {"op": "hop", "source": source, "relation": relation}

    if op in {"and", "or"}:
        args = query.get("args")
        if not isinstance(args, list) or len(args) < 2:
            raise QueryValidationError(f"An '{op}' node must contain at least two arguments.")
        return {"op": op, "args": [normalize_query(arg, kg) for arg in args]}

    if op == "diff":
        left = query.get("left")
        right = query.get("right")
        if left is None or right is None:
            raise QueryValidationError("A 'diff' node must contain 'left' and 'right'.")
        return {"op": "diff", "left": normalize_query(left, kg), "right": normalize_query(right, kg)}

    raise QueryValidationError(f"Unsupported operator: {op}")


def _decompose_path(node: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    relations: list[dict[str, Any]] = []
    current = node
    while isinstance(current, dict) and current.get("op") == "hop":
        relations.append(current["relation"])
        current = current["source"]
    if isinstance(current, dict) and current.get("op") == "entity":
        relations.reverse()
        return current["entity"], relations
    return None


def infer_kgreasoning_family(query: dict[str, Any]) -> str | None:
    path = _decompose_path(query)
    if path is not None:
        _, relations = path
        if 1 <= len(relations) <= 3:
            return f"{len(relations)}p"
        return None

    if query["op"] == "and":
        child_paths = [_decompose_path(arg) for arg in query["args"]]
        if all(path is not None and len(path[1]) == 1 for path in child_paths):
            if len(child_paths) in {2, 3}:
                return f"{len(child_paths)}i"
        if len(query["args"]) == 2 and set(len(path[1]) for path in child_paths if path is not None) == {1, 2}:
            return "pi"
        return None

    if query["op"] == "or":
        child_paths = [_decompose_path(arg) for arg in query["args"]]
        if len(child_paths) == 2 and all(path is not None and len(path[1]) == 1 for path in child_paths):
            return "2u"
        return None

    if query["op"] == "diff":
        left_path = _decompose_path(query["left"])
        right_path = _decompose_path(query["right"])
        if left_path is not None and right_path is not None:
            if len(left_path[1]) == 1 and len(right_path[1]) == 1:
                return "2in"
        return None

    if query["op"] == "hop":
        source_family = infer_kgreasoning_family(query["source"])
        if source_family == "2i":
            return "ip"
        if source_family == "2u":
            return "up"
        return None

    return None


def _require_supported_kgreasoning(query: dict[str, Any]) -> None:
    family = infer_kgreasoning_family(query)
    if family is None:
        raise QueryValidationError(
            "Query is executable symbolically but does not fit the strict KGReasoning subset supported by this prototype."
        )


def _fol_quote(token: str) -> str:
    escaped = token.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


class _VarGenerator:
    def __init__(self) -> None:
        self.counter = 0

    def next(self) -> str:
        self.counter += 1
        return f"z{self.counter}"


def _render_relation_atom(relation: dict[str, Any], source_var: str, target_var: str) -> str:
    name = relation["name"]
    if relation["direction"] == "forward":
        return f"{name}({source_var}, {target_var})"
    return f"{name}({target_var}, {source_var})"


def _render_fol(query: dict[str, Any], out_var: str, generator: _VarGenerator) -> str:
    op = query["op"]
    if op == "entity":
        return f"{out_var} = {_fol_quote(query['entity']['name'])}"
    if op == "hop":
        inner_var = generator.next()
        source_formula = _render_fol(query["source"], inner_var, generator)
        relation_formula = _render_relation_atom(query["relation"], inner_var, out_var)
        return f"(exists {inner_var}. ({source_formula} & {relation_formula}))"
    if op == "and":
        return "(" + " & ".join(_render_fol(arg, out_var, generator) for arg in query["args"]) + ")"
    if op == "or":
        return "(" + " | ".join(_render_fol(arg, out_var, generator) for arg in query["args"]) + ")"
    if op == "diff":
        left = _render_fol(query["left"], out_var, generator)
        right = _render_fol(query["right"], out_var, generator)
        return f"({left} & ~{right})"
    raise QueryValidationError(f"Cannot render unknown operator: {op}")


def query_to_fol(query: dict[str, Any], answer_var: str = "x") -> str:
    generator = _VarGenerator()
    body = _render_fol(query, answer_var, generator)
    return f"Answer({answer_var}) := {body}"


def validate_query(
    query: dict[str, Any],
    kg: KGDataset,
    strict_kgreasoning: bool = False,
) -> ValidationSummary:
    normalized = normalize_query(query, kg)
    if strict_kgreasoning:
        _require_supported_kgreasoning(normalized)
    return ValidationSummary(
        normalized_query=normalized,
        fol=query_to_fol(normalized),
        inferred_family=infer_kgreasoning_family(normalized),
    )
