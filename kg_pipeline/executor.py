from __future__ import annotations

from typing import Any

from .kg_loader import KGDataset


def execute_query(query: dict[str, Any], kg: KGDataset) -> set[int]:
    op = query["op"]
    if op == "entity":
        return {query["entity"]["id"]}
    if op == "hop":
        source_entities = execute_query(query["source"], kg)
        relation = query["relation"]
        return kg.relation_neighbors(source_entities, relation["id"], relation["direction"])
    if op == "and":
        results = [execute_query(arg, kg) for arg in query["args"]]
        intersection = set(results[0])
        for result in results[1:]:
            intersection.intersection_update(result)
        return intersection
    if op == "or":
        union: set[int] = set()
        for arg in query["args"]:
            union.update(execute_query(arg, kg))
        return union
    if op == "diff":
        left = execute_query(query["left"], kg)
        right = execute_query(query["right"], kg)
        return left - right
    raise ValueError(f"Unsupported operator: {op}")


def pretty_results(entity_ids: set[int], kg: KGDataset, limit: int | None = None) -> list[dict[str, Any]]:
    sorted_ids = sorted(entity_ids)
    if limit is not None:
        sorted_ids = sorted_ids[:limit]
    return [{"id": entity_id, "name": kg.entity_label(entity_id)} for entity_id in sorted_ids]
