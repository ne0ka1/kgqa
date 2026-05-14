from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable

from .kg_loader import KGDataset


TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+")
QUOTED_RE = re.compile(r"['\"]([^'\"]+)['\"]")


def normalize_surface(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def tokenize(text: str) -> list[str]:
    return normalize_surface(text).split()


def extract_surface_forms(question: str) -> list[str]:
    forms = [question]
    forms.extend(match.group(1) for match in QUOTED_RE.finditer(question))
    tokens = tokenize(question)
    for width in (1, 2, 3, 4):
        for index in range(len(tokens) - width + 1):
            forms.append(" ".join(tokens[index : index + width]))
    deduped: list[str] = []
    seen: set[str] = set()
    for form in forms:
        normalized = normalize_surface(form)
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(form)
    return deduped


def score_name(question: str, name: str) -> float:
    normalized_name = normalize_surface(name)
    if not normalized_name:
        return 0.0
    normalized_question = normalize_surface(question)
    name_tokens = set(normalized_name.split())
    question_tokens = set(normalized_question.split())
    overlap = len(name_tokens & question_tokens)
    subset_bonus = 2.0 if name_tokens and name_tokens <= question_tokens else 0.0
    substring_bonus = 3.0 if normalized_name and normalized_name in normalized_question else 0.0
    partial_bonus = 0.0
    for surface in extract_surface_forms(question):
        normalized_surface = normalize_surface(surface)
        if not normalized_surface:
            continue
        if normalized_name == normalized_surface:
            partial_bonus = max(partial_bonus, 4.0)
        elif normalized_name in normalized_surface or normalized_surface in normalized_name:
            partial_bonus = max(partial_bonus, 2.0)
    similarity = SequenceMatcher(None, normalized_name, normalized_question).ratio()
    return overlap + subset_bonus + substring_bonus + partial_bonus + similarity


def rank_candidates(
    question: str,
    items: Iterable[tuple[int, str]],
    top_k: int,
) -> list[dict[str, object]]:
    scored: list[tuple[float, int, str]] = []
    for item_id, name in items:
        score = score_name(question, name)
        if score > 0:
            scored.append((score, item_id, name))
    scored.sort(key=lambda row: (-row[0], row[2]))
    return [
        {"id": item_id, "name": name, "score": round(score, 4)}
        for score, item_id, name in scored[:top_k]
    ]


def candidate_payload(question: str, kg: KGDataset, entity_top_k: int, relation_top_k: int) -> dict[str, object]:
    return {
        "entities": rank_candidates(question, kg.id2ent.items(), entity_top_k),
        "relations": rank_candidates(question, kg.id2rel.items(), relation_top_k),
    }
