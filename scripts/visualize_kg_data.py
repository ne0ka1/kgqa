#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kg_pipeline.kg_loader import KGDataset


def _parse_splits(value: str) -> tuple[str, ...]:
    parts = tuple(part.strip() for part in value.split(",") if part.strip())
    if not parts:
        raise argparse.ArgumentTypeError("Provide at least one split.")
    return parts


def _humanize_nell_label(label: str) -> str:
    text = label
    if text.startswith("concept_"):
        text = text[len("concept_") :]
    if text.endswith("_reverse"):
        text = text[: -len("_reverse")] + " (reverse)"
    text = text.replace("concept:", "")
    text = text.replace("_", " ")
    return " ".join(text.split())


def _display_label(label: str) -> str:
    if label.startswith("concept_") or label.startswith("concept:"):
        return _humanize_nell_label(label)
    return label


def _print_header(kg: KGDataset) -> None:
    print("=== KG Summary ===")
    print(f"root: {kg.root}")
    print(f"splits loaded: {', '.join(kg.splits_loaded)}")
    print(f"entities: {len(kg.id2ent)}")
    print(f"relations: {len(kg.id2rel)}")
    print(f"triples: {len(kg.triples)}")
    print()


def _print_samples(kg: KGDataset, sample_size: int) -> None:
    print("=== Sample Entities ===")
    for entity_id in sorted(kg.id2ent)[:sample_size]:
        raw = kg.id2ent[entity_id]
        print(f"- {entity_id}: {_display_label(raw)} [{raw}]")
    print()

    print("=== Sample Relations ===")
    for relation_id in sorted(kg.id2rel)[:sample_size]:
        raw = kg.id2rel[relation_id]
        print(f"- {relation_id}: {_display_label(raw)} [{raw}]")
    print()


def _print_top_relations(kg: KGDataset, top_k: int, facts_per_relation: int) -> None:
    counts = Counter(relation for _h, relation, _t in kg.triples)
    print(f"=== Top {top_k} Relations by Triple Count ===")
    for relation_id, count in counts.most_common(top_k):
        raw = kg.id2rel[relation_id]
        print(f"- {relation_id}: {_display_label(raw)} [{raw}] -> {count} triples")
        shown = 0
        for head, relation, tail in kg.triples:
            if relation != relation_id:
                continue
            print(
                "    "
                + f"{_display_label(kg.id2ent[head])} --{_display_label(raw)}--> {_display_label(kg.id2ent[tail])}"
            )
            shown += 1
            if shown >= facts_per_relation:
                break
    print()


def _print_entity_neighborhood(kg: KGDataset, entity_query: str, max_edges: int) -> None:
    lowered = entity_query.lower()
    matches = [
        (entity_id, name)
        for entity_id, name in kg.id2ent.items()
        if lowered in name.lower() or lowered in _display_label(name).lower()
    ]
    if not matches:
        print(f"No entity match for '{entity_query}'.")
        return

    print(f"=== Neighborhood for '{entity_query}' ===")
    for entity_id, raw_name in matches[:3]:
        print(f"- entity {entity_id}: {_display_label(raw_name)} [{raw_name}]")
        shown = 0
        for head, relation, tail in kg.triples:
            if head != entity_id:
                continue
            rel_raw = kg.id2rel[relation]
            print(
                "    "
                + f"OUT  --{_display_label(rel_raw)}--> {_display_label(kg.id2ent[tail])} [{kg.id2ent[tail]}]"
            )
            shown += 1
            if shown >= max_edges:
                break
        shown = 0
        for head, relation, tail in kg.triples:
            if tail != entity_id:
                continue
            rel_raw = kg.id2rel[relation]
            print(
                "    "
                + f"IN   {_display_label(kg.id2ent[head])} [{kg.id2ent[head]}] --{_display_label(rel_raw)}-->"
            )
            shown += 1
            if shown >= max_edges:
                break
    print()


def _print_question_templates() -> None:
    print("=== Question Templates ===")
    print("- What <relation phrase> does <entity> have?")
    print("- Which entities <relation phrase> <entity>?")
    print("- Which entities both <relation phrase A> <entity A> and <relation phrase B> <entity B>?")
    print("- Which entities are in <entity set A> but not in <entity set B>?")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Human-readable KG explorer (great for drafting questions).")
    parser.add_argument("--kg-root", default="KG_data/NELL-betae", help="Dataset root path.")
    parser.add_argument("--splits", type=_parse_splits, default=("train",), help="Comma-separated splits.")
    parser.add_argument("--sample-size", type=int, default=12, help="How many sample entities/relations to print.")
    parser.add_argument("--top-relations", type=int, default=8, help="How many frequent relations to show.")
    parser.add_argument("--facts-per-relation", type=int, default=3, help="Sample facts under each top relation.")
    parser.add_argument("--entity", help="Optional entity search term to print local neighborhood.")
    parser.add_argument("--max-edges", type=int, default=8, help="Max inbound/outbound edges for entity view.")
    args = parser.parse_args()

    kg = KGDataset.load(Path(args.kg_root), splits=args.splits)
    _print_header(kg)
    _print_samples(kg, args.sample_size)
    _print_top_relations(kg, args.top_relations, args.facts_per_relation)
    if args.entity:
        _print_entity_neighborhood(kg, args.entity, args.max_edges)
    _print_question_templates()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

