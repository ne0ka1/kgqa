from __future__ import annotations

import json
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Iterable


def _coerce_int(value: object) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _load_map_file(path: Path) -> dict[object, object]:
    if path.suffix in {".pkl", ".pickle"}:
        with path.open("rb") as handle:
            loaded = pickle.load(handle)
    elif path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    else:
        loaded = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split("\t")
                if len(parts) == 1:
                    parts = stripped.split()
                if len(parts) != 2:
                    raise ValueError(f"Could not parse mapping line in {path}: {line.rstrip()}")
                left, right = parts
                left_int = _coerce_int(left)
                right_int = _coerce_int(right)
                if left_int is not None and right_int is None:
                    loaded[left_int] = right
                elif right_int is not None and left_int is None:
                    loaded[left] = right_int
                else:
                    loaded[left] = right
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a dict in {path}, got {type(loaded).__name__}")
    return loaded


def _load_id_map(root: Path, stem: str) -> dict[object, object]:
    for suffix in (".pkl", ".pickle", ".json", ".txt"):
        candidate = root / f"{stem}{suffix}"
        if candidate.exists():
            return _load_map_file(candidate)
    return {}


def _normalize_key_string_map(raw: dict[object, object]) -> dict[str, int]:
    normalized: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(key, str):
            maybe_id = _coerce_int(value)
            if maybe_id is not None:
                normalized[key] = maybe_id
        else:
            maybe_id = _coerce_int(key)
            if maybe_id is not None:
                normalized[str(value)] = maybe_id
    return normalized


def _normalize_id_string_map(raw: dict[object, object]) -> dict[int, str]:
    normalized: dict[int, str] = {}
    for key, value in raw.items():
        maybe_id = _coerce_int(key)
        if maybe_id is not None:
            normalized[maybe_id] = str(value)
        else:
            maybe_id = _coerce_int(value)
            if maybe_id is not None:
                normalized[maybe_id] = str(key)
    return normalized


def _parse_triple_line(
    line: str,
    ent2id: dict[str, int],
    rel2id: dict[str, int],
    dynamic_ent2id: dict[str, int],
    dynamic_rel2id: dict[str, int],
) -> tuple[int, int, int] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split("\t")
    if len(parts) == 1:
        parts = stripped.split()
    if len(parts) != 3:
        raise ValueError(f"Could not parse triple line: {line.rstrip()}")
    head_raw, rel_raw, tail_raw = parts

    def resolve_entity(token: str) -> int:
        maybe_id = _coerce_int(token)
        if maybe_id is not None:
            return maybe_id
        if token in ent2id:
            return ent2id[token]
        if token not in dynamic_ent2id:
            next_id = max(dynamic_ent2id.values(), default=-1) + 1
            dynamic_ent2id[token] = next_id
        return dynamic_ent2id[token]

    def resolve_relation(token: str) -> int:
        maybe_id = _coerce_int(token)
        if maybe_id is not None:
            return maybe_id
        if token in rel2id:
            return rel2id[token]
        if token not in dynamic_rel2id:
            next_id = max(dynamic_rel2id.values(), default=-1) + 1
            dynamic_rel2id[token] = next_id
        return dynamic_rel2id[token]

    head = resolve_entity(head_raw)
    relation = resolve_relation(rel_raw)
    tail = resolve_entity(tail_raw)
    return head, relation, tail


@dataclass
class KGDataset:
    root: Path
    ent2id: dict[str, int]
    id2ent: dict[int, str]
    rel2id: dict[str, int]
    id2rel: dict[int, str]
    triples: list[tuple[int, int, int]]
    splits_loaded: tuple[str, ...]
    adjacency_forward: dict[int, dict[int, set[int]]]
    adjacency_reverse: dict[int, dict[int, set[int]]]

    @classmethod
    def load(cls, root: str | Path, splits: Iterable[str] = ("train",)) -> "KGDataset":
        root_path = Path(root).expanduser().resolve()
        raw_ent2id = _load_id_map(root_path, "ent2id")
        raw_id2ent = _load_id_map(root_path, "id2ent")
        raw_rel2id = _load_id_map(root_path, "rel2id")
        raw_id2rel = _load_id_map(root_path, "id2rel")

        ent2id = _normalize_key_string_map(raw_ent2id)
        id2ent = _normalize_id_string_map(raw_id2ent)
        rel2id = _normalize_key_string_map(raw_rel2id)
        id2rel = _normalize_id_string_map(raw_id2rel)

        dynamic_ent2id = dict(ent2id)
        dynamic_rel2id = dict(rel2id)
        triples: list[tuple[int, int, int]] = []
        splits_tuple = tuple(splits)

        for split in splits_tuple:
            triple_path = root_path / f"{split}.txt"
            if not triple_path.exists():
                continue
            with triple_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    parsed = _parse_triple_line(
                        line=line,
                        ent2id=ent2id,
                        rel2id=rel2id,
                        dynamic_ent2id=dynamic_ent2id,
                        dynamic_rel2id=dynamic_rel2id,
                    )
                    if parsed is not None:
                        triples.append(parsed)

        if not triples:
            raise FileNotFoundError(
                f"No triples found under {root_path}. Expected at least one of train.txt/valid.txt/test.txt."
            )

        ent2id = dynamic_ent2id
        rel2id = dynamic_rel2id

        if not id2ent:
            id2ent = {entity_id: name for name, entity_id in ent2id.items()}
        else:
            id2ent = {**{entity_id: name for name, entity_id in ent2id.items()}, **id2ent}

        if not id2rel:
            id2rel = {relation_id: name for name, relation_id in rel2id.items()}
        else:
            id2rel = {**{relation_id: name for name, relation_id in rel2id.items()}, **id2rel}

        forward: DefaultDict[int, DefaultDict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        reverse: DefaultDict[int, DefaultDict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        for head, relation, tail in triples:
            forward[relation][head].add(tail)
            reverse[relation][tail].add(head)

        return cls(
            root=root_path,
            ent2id=ent2id,
            id2ent=id2ent,
            rel2id=rel2id,
            id2rel=id2rel,
            triples=triples,
            splits_loaded=splits_tuple,
            adjacency_forward={rel: dict(nodes) for rel, nodes in forward.items()},
            adjacency_reverse={rel: dict(nodes) for rel, nodes in reverse.items()},
        )

    @property
    def universe(self) -> set[int]:
        return set(self.id2ent.keys())

    def entity_label(self, entity_id: int) -> str:
        return self.id2ent.get(entity_id, str(entity_id))

    def relation_label(self, relation_id: int) -> str:
        return self.id2rel.get(relation_id, str(relation_id))

    def resolve_entity_name(self, name: str) -> int:
        if name not in self.ent2id:
            raise KeyError(f"Unknown entity name: {name}")
        return self.ent2id[name]

    def resolve_relation_name(self, name: str) -> int:
        if name not in self.rel2id:
            raise KeyError(f"Unknown relation name: {name}")
        return self.rel2id[name]

    def relation_neighbors(self, entities: Iterable[int], relation_id: int, direction: str) -> set[int]:
        adjacency = self.adjacency_forward if direction == "forward" else self.adjacency_reverse
        by_relation = adjacency.get(relation_id, {})
        result: set[int] = set()
        for entity_id in entities:
            result.update(by_relation.get(entity_id, set()))
        return result
